from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from agent.autonomy.evidence import EvidenceStore
from agent.autonomy.repository import PatchProposal, RepositoryActionPlan
from agent.autonomy.self_correction import (
    FailureCategory,
    FailureDiagnosis,
    run_self_correction_loop,
)


def _run_git(repo, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        text=True,
        capture_output=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def git_repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is required for self-correction repository tests")
    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git(repo, "init", "-b", "main")
    _run_git(repo, "config", "user.name", "Hermes Test")
    _run_git(repo, "config", "user.email", "hermes-test@local.invalid")
    (repo / "module.py").write_text("VALUE = 'old'\n", encoding="utf-8")
    _run_git(repo, "add", "module.py")
    _run_git(repo, "commit", "-m", "initial fixture")
    return repo


def _plan(new_text: str, acceptance_test: str) -> RepositoryActionPlan:
    return RepositoryActionPlan(
        objective="self-correct fixture patch",
        proposals=[
            PatchProposal(
                target_path="module.py",
                old_text="VALUE = 'old'\n",
                new_text=new_text,
                rationale="exercise self-correction patch loop",
                rollback_hint="restore VALUE = 'old'",
                acceptance_test=acceptance_test,
            )
        ],
    )


def test_self_correction_loop_passes_on_first_attempt(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    result = run_self_correction_loop(
        _plan("VALUE = 'new'\n", f"{sys.executable} -c \"print('acceptance-ok')\""),
        repo_root=git_repo,
        branch_name="autonomy-lab/self-correct-success",
        evidence_store=evidence,
        repair_strategy=lambda diagnosis, attempt: None,
        max_attempts=3,
    )

    assert result.completed is True
    assert result.autonomy_level_observed == 4
    assert result.final_branch == "autonomy-lab/self-correct-success"
    assert result.rolled_back is False
    assert len(result.attempts) == 1
    assert result.attempts[0].passed is True
    assert result.attempts[0].diagnosis.category == FailureCategory.NONE
    assert "VALUE = 'new'" in (git_repo / "module.py").read_text(encoding="utf-8")
    assert evidence.coverage_for(result.evidence_ids) == 1.0


def test_self_correction_loop_repairs_assertion_failure_on_second_attempt(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    failing = _plan("VALUE = 'broken'\n", f"{sys.executable} -c \"raise AssertionError('expected new value')\"")
    repair = _plan("VALUE = 'new'\n", f"{sys.executable} -c \"print('acceptance-ok')\"")
    seen: list[FailureDiagnosis] = []

    def repair_strategy(diagnosis: FailureDiagnosis, attempt: int) -> RepositoryActionPlan | None:
        seen.append(diagnosis)
        assert attempt == 1
        assert diagnosis.category == FailureCategory.ASSERTION_FAILURE
        return repair

    result = run_self_correction_loop(
        failing,
        repo_root=git_repo,
        branch_name="autonomy-lab/self-correct-repair",
        evidence_store=evidence,
        repair_strategy=repair_strategy,
        max_attempts=3,
    )

    assert result.completed is True
    assert len(result.attempts) == 2
    assert result.attempts[0].passed is False
    assert result.attempts[0].rolled_back is True
    assert result.attempts[1].passed is True
    assert seen[0].recoverable is True
    assert "VALUE = 'new'" in (git_repo / "module.py").read_text(encoding="utf-8")
    assert _run_git(git_repo, "branch", "--show-current") == "autonomy-lab/self-correct-repair-attempt-2"
    assert evidence.coverage_for(result.evidence_ids) == 1.0


def test_self_correction_loop_classifies_syntax_error_and_repairs(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    failing = _plan("VALUE = 'broken'\n", f"{sys.executable} -c \"raise SyntaxError('bad syntax')\"")
    repair = _plan("VALUE = 'new'\n", f"{sys.executable} -c \"print('acceptance-ok')\"")

    result = run_self_correction_loop(
        failing,
        repo_root=git_repo,
        branch_name="autonomy-lab/self-correct-syntax",
        evidence_store=evidence,
        repair_strategy=lambda diagnosis, attempt: repair,
        max_attempts=2,
    )

    assert result.completed is True
    assert result.attempts[0].diagnosis.category == FailureCategory.SYNTAX_ERROR
    assert result.attempts[1].passed is True


def test_self_correction_loop_exhausts_retry_budget_and_rolls_back(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    result = run_self_correction_loop(
        _plan("VALUE = 'broken'\n", f"{sys.executable} -c \"raise AssertionError('still broken')\""),
        repo_root=git_repo,
        branch_name="autonomy-lab/self-correct-exhaust",
        evidence_store=evidence,
        repair_strategy=lambda diagnosis, attempt: _plan(
            "VALUE = 'broken'\n", f"{sys.executable} -c \"raise AssertionError('still broken')\""
        ),
        max_attempts=2,
    )

    assert result.completed is False
    assert result.rolled_back is True
    assert result.failure_reason == "retry budget exhausted"
    assert len(result.attempts) == 2
    assert (git_repo / "module.py").read_text(encoding="utf-8") == "VALUE = 'old'\n"
    assert _run_git(git_repo, "branch", "--show-current") == "main"
    assert "autonomy-lab/self-correct-exhaust" not in _run_git(git_repo, "branch", "--list")


def test_self_correction_loop_stops_on_non_recoverable_dirty_repository(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    (git_repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    result = run_self_correction_loop(
        _plan("VALUE = 'new'\n", f"{sys.executable} -c \"print('unused')\""),
        repo_root=git_repo,
        branch_name="autonomy-lab/self-correct-dirty",
        evidence_store=evidence,
        repair_strategy=lambda diagnosis, attempt: pytest.fail("dirty repositories must not invoke repair"),
        max_attempts=3,
    )

    assert result.completed is False
    assert result.attempts[0].diagnosis.category == FailureCategory.DIRTY_REPOSITORY
    assert result.attempts[0].diagnosis.recoverable is False
    assert result.failure_reason == "non-recoverable failure"
    assert _run_git(git_repo, "branch", "--show-current") == "main"


def test_self_correction_loop_stops_when_repair_strategy_returns_no_plan(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    result = run_self_correction_loop(
        _plan("VALUE = 'broken'\n", f"{sys.executable} -c \"raise AssertionError('needs human')\""),
        repo_root=git_repo,
        branch_name="autonomy-lab/self-correct-no-plan",
        evidence_store=evidence,
        repair_strategy=lambda diagnosis, attempt: None,
        max_attempts=3,
    )

    assert result.completed is False
    assert result.failure_reason == "repair strategy returned no plan"
    assert len(result.attempts) == 1
    assert result.rolled_back is True
