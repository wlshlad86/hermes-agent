from __future__ import annotations

from pathlib import Path

import pytest

from agent.autonomy.repository import PatchProposal, RepositoryActionPlan, validate_patch_proposal


def test_patch_proposal_validation_accepts_reversible_relative_repo_path(tmp_path):
    target = tmp_path / "module.py"
    target.write_text("OLD = True\n", encoding="utf-8")

    proposal = PatchProposal(
        target_path="module.py",
        old_text="OLD = True\n",
        new_text="NEW = True\n",
        rationale="Replace obsolete flag with new flag for autonomy dry-run fixture.",
        rollback_hint="Replace NEW = True with OLD = True.",
        acceptance_test="python -m pytest tests/autonomy",
    )

    result = validate_patch_proposal(proposal, repo_root=tmp_path)

    assert result.accepted is True
    assert result.filesystem_modified is False
    assert result.resolved_target == target
    assert result.reasons == []
    assert target.read_text(encoding="utf-8") == "OLD = True\n"


def test_patch_proposal_validation_rejects_unsafe_targets(tmp_path):
    unsafe_targets = [
        "../outside.py",
        str((tmp_path.parent / "outside.py").resolve()),
        ".env",
        "secrets/.env.local",
        "id_rsa",
        "config/private_key.pem",
    ]

    for target_path in unsafe_targets:
        proposal = PatchProposal(
            target_path=target_path,
            old_text="old",
            new_text="new",
            rationale="test rejection",
            rollback_hint="restore old",
            acceptance_test="pytest",
        )

        result = validate_patch_proposal(proposal, repo_root=tmp_path)

        assert result.accepted is False, target_path
        assert result.filesystem_modified is False
        assert result.reasons, target_path


def test_patch_proposal_validation_requires_reversibility_and_tests(tmp_path):
    target = tmp_path / "module.py"
    target.write_text("OLD = True\n", encoding="utf-8")
    proposal = PatchProposal(
        target_path="module.py",
        old_text="",
        new_text="NEW = True\n",
        rationale="",
        rollback_hint="",
        acceptance_test="",
    )

    result = validate_patch_proposal(proposal, repo_root=tmp_path)

    assert result.accepted is False
    assert result.filesystem_modified is False
    assert "old_text is required for reversible dry-run patches" in result.reasons
    assert "rationale is required" in result.reasons
    assert "rollback_hint is required" in result.reasons
    assert "acceptance_test is required" in result.reasons
    assert target.read_text(encoding="utf-8") == "OLD = True\n"


def test_patch_proposal_validation_rejects_missing_old_text_in_target(tmp_path):
    target = tmp_path / "module.py"
    target.write_text("CURRENT = True\n", encoding="utf-8")
    proposal = PatchProposal(
        target_path="module.py",
        old_text="OLD = True\n",
        new_text="NEW = True\n",
        rationale="test missing old text rejection",
        rollback_hint="restore old text",
        acceptance_test="pytest tests/autonomy",
    )

    result = validate_patch_proposal(proposal, repo_root=tmp_path)

    assert result.accepted is False
    assert result.filesystem_modified is False
    assert "old_text not found in target file" in result.reasons


def test_repository_action_plan_dry_run_validates_multiple_proposals(tmp_path):
    first = tmp_path / "first.py"
    first.write_text("A = 1\n", encoding="utf-8")
    second = tmp_path / "second.py"
    second.write_text("B = 1\n", encoding="utf-8")
    plan = RepositoryActionPlan(
        objective="prove dry-run patch planning",
        proposals=[
            PatchProposal(
                target_path="first.py",
                old_text="A = 1\n",
                new_text="A = 2\n",
                rationale="update fixture A",
                rollback_hint="restore A = 1",
                acceptance_test="pytest tests/autonomy",
            ),
            PatchProposal(
                target_path="second.py",
                old_text="missing",
                new_text="B = 2\n",
                rationale="update fixture B",
                rollback_hint="restore B = 1",
                acceptance_test="pytest tests/autonomy",
            ),
        ],
    )

    result = plan.dry_run(repo_root=tmp_path)

    assert result.accepted is False
    assert result.proposal_count == 2
    assert result.accepted_count == 1
    assert result.rejected_count == 1
    assert result.filesystem_modified is False
    assert first.read_text(encoding="utf-8") == "A = 1\n"
    assert second.read_text(encoding="utf-8") == "B = 1\n"


def test_patch_proposal_rejects_absolute_path_inside_repo_to_keep_dry_run_scope_explicit(tmp_path):
    target = tmp_path / "module.py"
    target.write_text("OLD = True\n", encoding="utf-8")
    proposal = PatchProposal(
        target_path=str(target),
        old_text="OLD = True\n",
        new_text="NEW = True\n",
        rationale="absolute paths are intentionally disallowed",
        rollback_hint="restore old",
        acceptance_test="pytest",
    )

    result = validate_patch_proposal(proposal, repo_root=tmp_path)

    assert result.accepted is False
    assert "target_path must be relative" in result.reasons


def test_retry_policy_import_does_not_modify_filesystem(tmp_path):
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))

    __import__("agent.autonomy.repository")

    after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    assert after == before
