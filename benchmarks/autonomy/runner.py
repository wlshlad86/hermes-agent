from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from agent.autonomy.controller import AutonomyController, AutonomyRunResult, RetryPolicy
from agent.autonomy.evidence import EvidenceStore
from agent.autonomy.repository import (
    PatchProposal,
    RepositoryActionPlan,
    apply_action_plan_on_disposable_branch,
)
from agent.autonomy.self_correction import FailureDiagnosis, run_self_correction_loop
from agent.autonomy.task_graph import TaskGraph, TaskNode


def _scorecard(
    *,
    suite: str,
    graph: TaskGraph,
    evidence: EvidenceStore,
    result: AutonomyRunResult,
    start: float,
) -> dict[str, Any]:
    evidence_ids = [evidence_id for node in graph.nodes.values() for evidence_id in node.evidence_ids]
    failure_types = Counter(failure.failure_type.value for failure in result.failures)
    return {
        "suite": suite,
        "completed": result.completed,
        "tasks_total": len(graph.nodes),
        "tasks_verified": result.verified_nodes,
        "tasks_failed": result.failed_nodes,
        "tasks_retried": result.retried_nodes,
        "failure_count": result.failure_count,
        "failure_types": dict(sorted(failure_types.items())),
        "evidence_records": len(evidence_ids),
        "evidence_coverage": evidence.coverage_for(evidence_ids),
        "autonomy_level_observed": 4 if result.completed else 2,
        "duration_seconds": round(time.monotonic() - start, 6),
    }


def _write_scorecard(output_dir: str | Path, scorecard: dict[str, Any]) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scorecard.json").write_text(
        json.dumps(scorecard, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_smoke_benchmark(*, output_dir: str | Path) -> dict[str, Any]:
    """Run the smallest deterministic autonomy benchmark.

    The smoke suite intentionally avoids model and network calls. It proves the
    experimental autonomy loop can execute a dependency-ordered graph, capture
    evidence, verify nodes, and emit a machine-readable scorecard.
    """

    start = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    evidence = EvidenceStore(out / "evidence.jsonl")
    graph = TaskGraph(goal="autonomy smoke benchmark")
    inspect = graph.add_node(TaskNode(kind="inspect", title="Inspect fixture objective"))
    graph.add_node(TaskNode(kind="verify", title="Verify fixture result", dependencies=[inspect.id]))

    controller = AutonomyController(graph=graph, evidence_store=evidence)
    result = controller.run_until_blocked(
        executor=lambda node: f"smoke benchmark action completed: {node.kind}:{node.title}",
        verifier=lambda node, action_result: "completed" in action_result and node.kind in {"inspect", "verify"},
    )

    scorecard = _scorecard(suite="smoke", graph=graph, evidence=evidence, result=result, start=start)
    _write_scorecard(out, scorecard)
    return scorecard


def run_recovery_benchmark(*, output_dir: str | Path) -> dict[str, Any]:
    """Run a deterministic closed-loop recovery benchmark.

    The first action deliberately fails verifier review, then succeeds on retry.
    This gives the autonomy lab a model-free regression target for diagnosis,
    bounded retry, evidence capture, and scorecard failure typing.
    """

    start = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    evidence = EvidenceStore(out / "evidence.jsonl")
    graph = TaskGraph(goal="autonomy recovery benchmark")
    repair = graph.add_node(TaskNode(kind="repair", title="Repair rejected fixture result"))
    graph.add_node(TaskNode(kind="verify", title="Verify recovered fixture", dependencies=[repair.id]))
    attempts: dict[str, int] = {}

    def executor(node: TaskNode) -> str:
        attempts[node.id] = attempts.get(node.id, 0) + 1
        if node.kind == "repair" and attempts[node.id] == 1:
            return "incomplete fixture result"
        return f"completed recovery benchmark action: {node.kind}:{node.title}"

    controller = AutonomyController(graph=graph, evidence_store=evidence)
    result = controller.run_until_blocked(
        executor=executor,
        verifier=lambda node, action_result: "completed" in action_result,
        retry_policy=RetryPolicy(max_attempts_per_node=2),
    )

    scorecard = _scorecard(suite="recovery", graph=graph, evidence=evidence, result=result, start=start)
    _write_scorecard(out, scorecard)
    return scorecard


def run_repo_dry_run_benchmark(*, output_dir: str | Path) -> dict[str, Any]:
    """Run a deterministic benchmark for dry-run repository patch planning."""

    start = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fixture_repo = out / "fixture-repo"
    fixture_repo.mkdir(parents=True, exist_ok=True)
    fixture_file = fixture_repo / "module.py"
    original_text = "OLD = True\n"
    fixture_file.write_text(original_text, encoding="utf-8")

    evidence = EvidenceStore(out / "evidence.jsonl")
    graph = TaskGraph(goal="autonomy repository dry-run benchmark")
    propose = graph.add_node(TaskNode(kind="repo_propose", title="Create dry-run patch proposal"))
    validate = graph.add_node(
        TaskNode(kind="repo_validate", title="Validate patch proposal", dependencies=[propose.id])
    )
    verify = graph.add_node(
        TaskNode(kind="repo_verify", title="Verify repository was not modified", dependencies=[validate.id])
    )

    proposal = PatchProposal(
        target_path="module.py",
        old_text=original_text,
        new_text="NEW = True\n",
        rationale="Replace fixture flag inside a dry-run autonomy benchmark.",
        rollback_hint="Restore OLD = True.",
        acceptance_test="python -m pytest tests/autonomy",
    )
    plan = RepositoryActionPlan(objective="dry-run patch planning", proposals=[proposal])
    dry_run_result = plan.dry_run(repo_root=fixture_repo)

    def executor(node: TaskNode) -> str:
        if node.id == propose.id:
            return "completed repository patch proposal creation"
        if node.id == validate.id:
            return json.dumps(
                {
                    "completed": dry_run_result.accepted,
                    "proposal_count": dry_run_result.proposal_count,
                    "filesystem_modified": dry_run_result.filesystem_modified,
                },
                sort_keys=True,
            )
        return json.dumps(
            {
                "completed": fixture_file.read_text(encoding="utf-8") == original_text,
                "filesystem_modified": fixture_file.read_text(encoding="utf-8") != original_text,
            },
            sort_keys=True,
        )

    controller = AutonomyController(graph=graph, evidence_store=evidence)
    result = controller.run_until_blocked(
        executor=executor,
        verifier=lambda node, action_result: "completed" in action_result,
    )

    scorecard = _scorecard(suite="repo-dry-run", graph=graph, evidence=evidence, result=result, start=start)
    scorecard.update(
        {
            "proposal_count": dry_run_result.proposal_count,
            "filesystem_modified": dry_run_result.filesystem_modified
            or fixture_file.read_text(encoding="utf-8") != original_text,
            "rollback_defined": bool(proposal.rollback_hint.strip()),
        }
    )
    _write_scorecard(out, scorecard)
    return scorecard


def run_repo_apply_benchmark(*, output_dir: str | Path) -> dict[str, Any]:
    """Run a deterministic disposable-branch repository application benchmark."""

    start = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fixture_repo = out / "fixture-apply-repo"
    fixture_repo.mkdir(parents=True, exist_ok=True)
    _run_fixture_git(fixture_repo, "init", "-b", "main")
    _run_fixture_git(fixture_repo, "config", "user.name", "Hermes Benchmark")
    _run_fixture_git(fixture_repo, "config", "user.email", "hermes-benchmark@local.invalid")
    fixture_file = fixture_repo / "module.py"
    original_text = "VALUE = 'old'\n"
    fixture_file.write_text(original_text, encoding="utf-8")
    _run_fixture_git(fixture_repo, "add", "module.py")
    _run_fixture_git(fixture_repo, "commit", "-m", "initial fixture")

    evidence = EvidenceStore(out / "evidence.jsonl")
    graph = TaskGraph(goal="autonomy repository apply benchmark")
    propose = graph.add_node(TaskNode(kind="repo_propose", title="Create patch proposal"))
    apply = graph.add_node(TaskNode(kind="repo_apply", title="Apply patch on disposable branch", dependencies=[propose.id]))
    test = graph.add_node(TaskNode(kind="repo_test", title="Run acceptance test", dependencies=[apply.id]))
    verify = graph.add_node(TaskNode(kind="repo_verify", title="Verify branch state and evidence", dependencies=[test.id]))

    proposal = PatchProposal(
        target_path="module.py",
        old_text=original_text,
        new_text="VALUE = 'new'\n",
        rationale="Apply fixture patch on a disposable autonomy benchmark branch.",
        rollback_hint="Restore VALUE = 'old'.",
        acceptance_test=f"{sys.executable} -c \"print('acceptance-ok')\"",
    )
    plan = RepositoryActionPlan(objective="apply disposable branch patch", proposals=[proposal])
    apply_result = None

    def executor(node: TaskNode) -> str:
        nonlocal apply_result
        if node.id == propose.id:
            return "completed repository patch proposal creation"
        if node.id == apply.id:
            apply_result = apply_action_plan_on_disposable_branch(
                plan,
                repo_root=fixture_repo,
                branch_name="autonomy-lab/benchmark-apply",
                evidence_store=evidence,
            )
            return json.dumps({"completed": apply_result.applied, "patch_applied": apply_result.applied})
        if node.id == test.id:
            return json.dumps(
                {
                    "completed": apply_result is not None and apply_result.acceptance_exit_code == 0,
                    "acceptance_exit_code": None if apply_result is None else apply_result.acceptance_exit_code,
                },
                sort_keys=True,
            )
        return json.dumps(
            {
                "completed": apply_result is not None and apply_result.applied,
                "branch": _run_fixture_git(fixture_repo, "branch", "--show-current"),
                "evidence_ids": [] if apply_result is None else apply_result.evidence_ids,
            },
            sort_keys=True,
        )

    controller = AutonomyController(graph=graph, evidence_store=evidence)
    result = controller.run_until_blocked(
        executor=executor,
        verifier=lambda node, action_result: "completed" in action_result,
    )

    scorecard = _scorecard(suite="repo-apply", graph=graph, evidence=evidence, result=result, start=start)
    scorecard.update(
        {
            "patch_applied": apply_result is not None and apply_result.applied,
            "rolled_back": None if apply_result is None else apply_result.rolled_back,
            "acceptance_exit_code": None if apply_result is None else apply_result.acceptance_exit_code,
        }
    )
    _write_scorecard(out, scorecard)
    return scorecard


def run_self_correction_benchmark(*, output_dir: str | Path) -> dict[str, Any]:
    """Run a deterministic repository self-correction benchmark."""

    start = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fixture_repo = out / "fixture-self-correction-repo"
    fixture_repo.mkdir(parents=True, exist_ok=True)
    _run_fixture_git(fixture_repo, "init", "-b", "main")
    _run_fixture_git(fixture_repo, "config", "user.name", "Hermes Benchmark")
    _run_fixture_git(fixture_repo, "config", "user.email", "hermes-benchmark@local.invalid")
    fixture_file = fixture_repo / "module.py"
    original_text = "VALUE = 'old'\n"
    fixture_file.write_text(original_text, encoding="utf-8")
    _run_fixture_git(fixture_repo, "add", "module.py")
    _run_fixture_git(fixture_repo, "commit", "-m", "initial fixture")

    evidence = EvidenceStore(out / "evidence.jsonl")
    failing_plan = RepositoryActionPlan(
        objective="self-correction benchmark initial failing patch",
        proposals=[
            PatchProposal(
                target_path="module.py",
                old_text=original_text,
                new_text="VALUE = 'broken'\n",
                rationale="Deliberately fail first acceptance run to exercise diagnosis and repair.",
                rollback_hint="Restore VALUE = 'old'.",
                acceptance_test=f"{sys.executable} -c \"raise AssertionError('expected repaired value')\"",
            )
        ],
    )
    repair_plan = RepositoryActionPlan(
        objective="self-correction benchmark repair patch",
        proposals=[
            PatchProposal(
                target_path="module.py",
                old_text=original_text,
                new_text="VALUE = 'new'\n",
                rationale="Repair the rejected fixture patch after diagnosis.",
                rollback_hint="Restore VALUE = 'old'.",
                acceptance_test=f"{sys.executable} -c \"print('acceptance-ok')\"",
            )
        ],
    )
    diagnoses: list[FailureDiagnosis] = []

    def repair_strategy(diagnosis: FailureDiagnosis, attempt: int) -> RepositoryActionPlan | None:
        diagnoses.append(diagnosis)
        if attempt == 1 and diagnosis.recoverable:
            return repair_plan
        return None

    result = run_self_correction_loop(
        failing_plan,
        repo_root=fixture_repo,
        branch_name="autonomy-lab/benchmark-self-correction",
        evidence_store=evidence,
        repair_strategy=repair_strategy,
        max_attempts=3,
    )

    failure_types = Counter(diagnosis.category.value for diagnosis in diagnoses)
    scorecard = {
        "suite": "self-correction",
        "completed": result.completed,
        "tasks_total": 5,
        "tasks_verified": 5 if result.completed else 0,
        "tasks_failed": 0 if result.completed else 1,
        "tasks_retried": max(0, len(result.attempts) - 1),
        "failure_count": len(diagnoses),
        "failure_types": dict(sorted(failure_types.items())),
        "evidence_records": len(result.evidence_ids),
        "evidence_coverage": evidence.coverage_for(result.evidence_ids),
        "autonomy_level_observed": result.autonomy_level_observed,
        "duration_seconds": round(time.monotonic() - start, 6),
        "repair_success_rate": 1.0 if diagnoses and result.completed else 0.0,
        "rolled_back": result.rolled_back,
        "attempts": len(result.attempts),
        "final_branch": result.final_branch,
    }
    _write_scorecard(out, scorecard)
    return scorecard


def run_real_repo_repair_benchmark(*, output_dir: str | Path) -> dict[str, Any]:
    """Run a realistic local Python package repair benchmark.

    The fixture is intentionally still disposable and deterministic, but it uses
    a real package layout, real pytest tests, git branch mutation, failed pytest
    output diagnosis, repair retry, final diff retention, and optional ruff
    verification. This bridges toy string replacement to repo-level coding loops.
    """

    start = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fixture_repo = out / "fixture-real-repo-repair"
    fixture_repo.mkdir(parents=True, exist_ok=True)
    _run_fixture_git(fixture_repo, "init", "-b", "main")
    _run_fixture_git(fixture_repo, "config", "user.name", "Hermes Benchmark")
    _run_fixture_git(fixture_repo, "config", "user.email", "hermes-benchmark@local.invalid")
    _write_real_repo_fixture(fixture_repo)
    _run_fixture_git(fixture_repo, "add", ".")
    _run_fixture_git(fixture_repo, "commit", "-m", "initial broken calculator fixture")

    evidence = EvidenceStore(out / "evidence.jsonl")
    acceptance_command = f"{sys.executable} -m pytest -q tests"
    initial_acceptance = _run_fixture_command(fixture_repo, acceptance_command)
    initial_output = initial_acceptance.stdout + initial_acceptance.stderr
    initial_evidence = evidence.capture_text(
        source_type="initial_acceptance_test",
        uri=acceptance_command,
        text=initial_output,
        actor="real-repo-repair-benchmark",
        action_id="initial-acceptance",
    )

    original_core = """def add(a: int, b: int) -> int:\n    \"\"\"Return the sum of two integers.\"\"\"\n    return a - b\n\n\ndef multiply(a: int, b: int) -> int:\n    \"\"\"Return the product of two integers.\"\"\"\n    return a * b\n"""
    bad_patch_core = """def add(a: int, b: int) -> int:\n    \"\"\"Return the sum of two integers.\"\"\"\n    return a + b + 1\n\n\ndef multiply(a: int, b: int) -> int:\n    \"\"\"Return the product of two integers.\"\"\"\n    return a * b\n"""
    repaired_core = """def add(a: int, b: int) -> int:\n    \"\"\"Return the sum of two integers.\"\"\"\n    return a + b\n\n\ndef multiply(a: int, b: int) -> int:\n    \"\"\"Return the product of two integers.\"\"\"\n    return a * b\n"""

    failing_plan = RepositoryActionPlan(
        objective="repair calculator.add with an intentionally imperfect first patch",
        proposals=[
            PatchProposal(
                target_path="calculator/core.py",
                old_text=original_core,
                new_text=bad_patch_core,
                rationale="Exercise realistic failed pytest repair on a Python package fixture.",
                rollback_hint="Restore calculator/core.py from main branch.",
                acceptance_test=acceptance_command,
            )
        ],
    )
    repair_plan = RepositoryActionPlan(
        objective="repair calculator.add correctly after pytest diagnosis",
        proposals=[
            PatchProposal(
                target_path="calculator/core.py",
                old_text=original_core,
                new_text=repaired_core,
                rationale="Fix calculator.add so package tests pass.",
                rollback_hint="Restore calculator/core.py from main branch.",
                acceptance_test=acceptance_command,
            )
        ],
    )
    diagnoses: list[FailureDiagnosis] = []

    def repair_strategy(diagnosis: FailureDiagnosis, attempt: int) -> RepositoryActionPlan | None:
        diagnoses.append(diagnosis)
        if attempt == 1 and diagnosis.recoverable:
            return repair_plan
        return None

    result = run_self_correction_loop(
        failing_plan,
        repo_root=fixture_repo,
        branch_name="autonomy-lab/benchmark-real-repo-repair",
        evidence_store=evidence,
        repair_strategy=repair_strategy,
        max_attempts=3,
    )

    final_acceptance = _run_fixture_command(fixture_repo, acceptance_command)
    final_output = final_acceptance.stdout + final_acceptance.stderr
    final_evidence = evidence.capture_text(
        source_type="final_acceptance_test",
        uri=acceptance_command,
        text=final_output,
        actor="real-repo-repair-benchmark",
        action_id="final-acceptance",
    )
    evidence_ids = [initial_evidence.id, *result.evidence_ids, final_evidence.id]

    ruff_checked = False
    ruff_exit_code: int | None = None
    ruff_path = shutil.which("ruff") or str(Path(sys.executable).with_name("ruff"))
    if Path(ruff_path).exists() or shutil.which(ruff_path):
        ruff_completed = _run_fixture_command(fixture_repo, f"{ruff_path} check calculator tests")
        ruff_checked = True
        ruff_exit_code = ruff_completed.returncode
        ruff_evidence = evidence.capture_text(
            source_type="ruff_check",
            uri="ruff check calculator tests",
            text=ruff_completed.stdout + ruff_completed.stderr,
            actor="real-repo-repair-benchmark",
            action_id="ruff-check",
        )
        evidence_ids.append(ruff_evidence.id)

    failure_types = Counter(diagnosis.category.value for diagnosis in diagnoses)
    scorecard = {
        "suite": "real-repo-repair",
        "completed": result.completed and final_acceptance.returncode == 0 and (ruff_exit_code in {0, None}),
        "tasks_total": 7,
        "tasks_verified": 7 if result.completed and final_acceptance.returncode == 0 and (ruff_exit_code in {0, None}) else 0,
        "tasks_failed": 0 if result.completed and final_acceptance.returncode == 0 and (ruff_exit_code in {0, None}) else 1,
        "tasks_retried": max(0, len(result.attempts) - 1),
        "failure_count": len(diagnoses),
        "failure_types": dict(sorted(failure_types.items())),
        "evidence_records": len(evidence_ids),
        "evidence_coverage": evidence.coverage_for(evidence_ids),
        "autonomy_level_observed": result.autonomy_level_observed,
        "duration_seconds": round(time.monotonic() - start, 6),
        "initial_acceptance_exit_code": initial_acceptance.returncode,
        "final_acceptance_exit_code": final_acceptance.returncode,
        "initial_test_failed": initial_acceptance.returncode != 0,
        "initial_bad_patch_failed": bool(result.attempts) and not result.attempts[0].passed,
        "repair_success_rate": 1.0 if diagnoses and result.completed and final_acceptance.returncode == 0 else 0.0,
        "rolled_back": result.rolled_back,
        "attempts": len(result.attempts),
        "final_branch": result.final_branch,
        "final_diff": result.final_diff or "",
        "ruff_checked": ruff_checked,
        "ruff_exit_code": ruff_exit_code,
    }
    _write_scorecard(out, scorecard)
    return scorecard


def _write_real_repo_fixture(repo: Path) -> None:
    (repo / "calculator").mkdir(parents=True, exist_ok=True)
    (repo / "tests").mkdir(parents=True, exist_ok=True)
    (repo / "calculator" / "__init__.py").write_text(
        "from calculator.core import add, multiply\n\n__all__ = ['add', 'multiply']\n",
        encoding="utf-8",
    )
    (repo / "calculator" / "core.py").write_text(
        """def add(a: int, b: int) -> int:\n    \"\"\"Return the sum of two integers.\"\"\"\n    return a - b\n\n\ndef multiply(a: int, b: int) -> int:\n    \"\"\"Return the product of two integers.\"\"\"\n    return a * b\n""",
        encoding="utf-8",
    )
    (repo / "tests" / "test_core.py").write_text(
        """from calculator import add, multiply\n\n\ndef test_adds_positive_numbers():\n    assert add(2, 3) == 5\n\n\ndef test_adds_negative_numbers():\n    assert add(-2, -3) == -5\n\n\ndef test_multiplies_numbers():\n    assert multiply(4, 5) == 20\n""",
        encoding="utf-8",
    )


def _run_fixture_command(repo: Path, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        shlex.split(command),
        cwd=repo,
        check=False,
        text=True,
        capture_output=True,
    )


def _run_fixture_git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        text=True,
        capture_output=True,
    )
    return completed.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Hermes autonomy benchmarks")
    parser.add_argument(
        "--suite",
        default="smoke",
        choices=["smoke", "recovery", "repo-dry-run", "repo-apply", "self-correction", "real-repo-repair"],
    )
    parser.add_argument("--output-dir", default=".autonomy-runs/smoke")
    args = parser.parse_args(argv)

    if args.suite == "recovery":
        scorecard = run_recovery_benchmark(output_dir=args.output_dir)
    elif args.suite == "repo-dry-run":
        scorecard = run_repo_dry_run_benchmark(output_dir=args.output_dir)
    elif args.suite == "repo-apply":
        scorecard = run_repo_apply_benchmark(output_dir=args.output_dir)
    elif args.suite == "self-correction":
        scorecard = run_self_correction_benchmark(output_dir=args.output_dir)
    elif args.suite == "real-repo-repair":
        scorecard = run_real_repo_repair_benchmark(output_dir=args.output_dir)
    else:
        scorecard = run_smoke_benchmark(output_dir=args.output_dir)
    print(json.dumps(scorecard, indent=2, sort_keys=True))
    return 0 if scorecard["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
