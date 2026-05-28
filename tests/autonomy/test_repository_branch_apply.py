from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from agent.autonomy.evidence import EvidenceStore
from agent.autonomy.repository import (
    PatchProposal,
    RepositoryActionPlan,
    apply_action_plan_on_disposable_branch,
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
        pytest.skip("git is required for disposable branch repository tests")
    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git(repo, "init", "-b", "main")
    _run_git(repo, "config", "user.name", "Hermes Test")
    _run_git(repo, "config", "user.email", "hermes-test@local.invalid")
    (repo / "module.py").write_text("VALUE = 'old'\n", encoding="utf-8")
    _run_git(repo, "add", "module.py")
    _run_git(repo, "commit", "-m", "initial fixture")
    return repo


def test_apply_action_plan_creates_disposable_branch_runs_tests_and_keeps_success(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    plan = RepositoryActionPlan(
        objective="apply safe fixture patch",
        proposals=[
            PatchProposal(
                target_path="module.py",
                old_text="VALUE = 'old'\n",
                new_text="VALUE = 'new'\n",
                rationale="exercise successful disposable branch mutation",
                rollback_hint="restore VALUE = 'old'",
                acceptance_test=f"{sys.executable} -c \"print('acceptance-ok')\"",
            )
        ],
    )

    result = apply_action_plan_on_disposable_branch(
        plan,
        repo_root=git_repo,
        branch_name="autonomy-lab/test-success",
        evidence_store=evidence,
    )

    assert result.applied is True
    assert result.branch_name == "autonomy-lab/test-success"
    assert result.original_branch == "main"
    assert result.rolled_back is False
    assert result.acceptance_exit_code == 0
    assert "VALUE = 'new'" in (git_repo / "module.py").read_text(encoding="utf-8")
    assert _run_git(git_repo, "branch", "--show-current") == "autonomy-lab/test-success"
    assert "module.py" in result.diff
    assert len(result.evidence_ids) == 2
    assert evidence.coverage_for(result.evidence_ids) == 1.0


def test_apply_action_plan_rolls_back_and_deletes_branch_on_acceptance_failure(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    plan = RepositoryActionPlan(
        objective="reject failing fixture patch",
        proposals=[
            PatchProposal(
                target_path="module.py",
                old_text="VALUE = 'old'\n",
                new_text="VALUE = 'broken'\n",
                rationale="exercise rollback on failed acceptance test",
                rollback_hint="restore VALUE = 'old'",
                acceptance_test=f"{sys.executable} -c \"raise SystemExit(7)\"",
            )
        ],
    )

    result = apply_action_plan_on_disposable_branch(
        plan,
        repo_root=git_repo,
        branch_name="autonomy-lab/test-failure",
        evidence_store=evidence,
    )

    assert result.applied is False
    assert result.rolled_back is True
    assert result.acceptance_exit_code == 7
    assert result.rollback_reason == "acceptance test failed"
    assert (git_repo / "module.py").read_text(encoding="utf-8") == "VALUE = 'old'\n"
    assert _run_git(git_repo, "branch", "--show-current") == "main"
    assert "autonomy-lab/test-failure" not in _run_git(git_repo, "branch", "--list")
    assert len(result.evidence_ids) == 2
    assert evidence.coverage_for(result.evidence_ids) == 1.0


def test_apply_action_plan_rejects_dirty_repository_before_branch_creation(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    (git_repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    plan = RepositoryActionPlan(
        objective="reject dirty repo",
        proposals=[
            PatchProposal(
                target_path="module.py",
                old_text="VALUE = 'old'\n",
                new_text="VALUE = 'new'\n",
                rationale="dirty repo rejection",
                rollback_hint="restore VALUE = 'old'",
                acceptance_test=f"{sys.executable} -c \"print('unused')\"",
            )
        ],
    )

    result = apply_action_plan_on_disposable_branch(
        plan,
        repo_root=git_repo,
        branch_name="autonomy-lab/test-dirty",
        evidence_store=evidence,
    )

    assert result.applied is False
    assert result.rolled_back is False
    assert result.rollback_reason == "repository is not clean"
    assert _run_git(git_repo, "branch", "--show-current") == "main"
    assert "autonomy-lab/test-dirty" not in _run_git(git_repo, "branch", "--list")


def test_apply_action_plan_rejects_invalid_plan_without_modifying_repo(git_repo, tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    plan = RepositoryActionPlan(
        objective="reject invalid plan",
        proposals=[
            PatchProposal(
                target_path="module.py",
                old_text="missing anchor",
                new_text="VALUE = 'new'\n",
                rationale="invalid anchor rejection",
                rollback_hint="restore old value",
                acceptance_test=f"{sys.executable} -c \"print('unused')\"",
            )
        ],
    )

    result = apply_action_plan_on_disposable_branch(
        plan,
        repo_root=git_repo,
        branch_name="autonomy-lab/test-invalid",
        evidence_store=evidence,
    )

    assert result.applied is False
    assert result.rolled_back is False
    assert result.rollback_reason == "dry-run validation failed"
    assert (git_repo / "module.py").read_text(encoding="utf-8") == "VALUE = 'old'\n"
    assert _run_git(git_repo, "branch", "--show-current") == "main"
