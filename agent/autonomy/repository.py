from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from agent.autonomy.evidence import EvidenceStore


_SECRET_FILENAMES = {
    ".env",
    ".env.local",
    ".envrc",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
}
_SECRET_SUFFIXES = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
}


@dataclass(frozen=True, slots=True)
class PatchProposal:
    """Structured dry-run proposal for a reversible repository patch."""

    target_path: str
    old_text: str
    new_text: str
    rationale: str
    rollback_hint: str
    acceptance_test: str


@dataclass(frozen=True, slots=True)
class PatchValidationResult:
    """Validation result for a patch proposal that must not mutate files."""

    proposal: PatchProposal
    accepted: bool
    reasons: list[str]
    resolved_target: Path | None
    filesystem_modified: bool = False


@dataclass(frozen=True, slots=True)
class RepositoryDryRunResult:
    """Aggregate result for a dry-run repository action plan."""

    accepted: bool
    proposal_count: int
    accepted_count: int
    rejected_count: int
    validations: tuple[PatchValidationResult, ...]
    filesystem_modified: bool = False


@dataclass(frozen=True, slots=True)
class RepositoryApplyResult:
    """Result from applying a validated plan on a disposable git branch."""

    applied: bool
    branch_name: str
    original_branch: str | None
    rolled_back: bool
    rollback_reason: str | None
    acceptance_exit_code: int | None
    diff: str
    acceptance_output: str = ""
    evidence_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RepositoryActionPlan:
    """A group of repository actions that can be validated before mutation."""

    objective: str
    proposals: list[PatchProposal] = field(default_factory=list)

    def dry_run(self, *, repo_root: str | Path) -> RepositoryDryRunResult:
        validations = tuple(validate_patch_proposal(proposal, repo_root=repo_root) for proposal in self.proposals)
        accepted_count = sum(1 for validation in validations if validation.accepted)
        rejected_count = len(validations) - accepted_count
        return RepositoryDryRunResult(
            accepted=bool(validations) and rejected_count == 0,
            proposal_count=len(validations),
            accepted_count=accepted_count,
            rejected_count=rejected_count,
            validations=validations,
            filesystem_modified=any(validation.filesystem_modified for validation in validations),
        )


def apply_action_plan_on_disposable_branch(
    plan: RepositoryActionPlan,
    *,
    repo_root: str | Path,
    branch_name: str,
    evidence_store: EvidenceStore | None = None,
) -> RepositoryApplyResult:
    """Apply a validated patch plan on a disposable git branch.

    Preconditions are intentionally strict: the repository must be clean, the
    plan must pass dry-run validation, and acceptance tests must pass before the
    branch is kept. On acceptance failure, the function resets changes, returns
    to the original branch, and deletes the disposable branch.
    """

    root = Path(repo_root).resolve()
    original_branch = _git(root, "branch", "--show-current").stdout.strip() or None
    if _git(root, "status", "--porcelain").stdout.strip():
        return RepositoryApplyResult(
            applied=False,
            branch_name=branch_name,
            original_branch=original_branch,
            rolled_back=False,
            rollback_reason="repository is not clean",
            acceptance_exit_code=None,
            diff="",
        )

    dry_run = plan.dry_run(repo_root=root)
    if not dry_run.accepted:
        return RepositoryApplyResult(
            applied=False,
            branch_name=branch_name,
            original_branch=original_branch,
            rolled_back=False,
            rollback_reason="dry-run validation failed",
            acceptance_exit_code=None,
            diff="",
        )

    _git(root, "checkout", "-b", branch_name)
    try:
        for validation in dry_run.validations:
            target = validation.resolved_target
            if target is None:
                raise RuntimeError("accepted patch validation is missing resolved target")
            proposal = validation.proposal
            current = target.read_text(encoding="utf-8")
            target.write_text(current.replace(proposal.old_text, proposal.new_text, 1), encoding="utf-8")

        diff = _git(root, "diff", "--", ".").stdout
        evidence_ids: list[str] = []
        if evidence_store is not None:
            evidence_ids.append(
                evidence_store.capture_text(
                    source_type="git_diff",
                    uri=f"git:{branch_name}:diff",
                    text=diff,
                    actor="repository-action-applier",
                    action_id=branch_name,
                ).id
            )

        acceptance = _run_acceptance(root, dry_run.validations[0].proposal.acceptance_test)
        acceptance_output = acceptance.stdout + acceptance.stderr
        if evidence_store is not None:
            evidence_ids.append(
                evidence_store.capture_text(
                    source_type="acceptance_test",
                    uri=dry_run.validations[0].proposal.acceptance_test,
                    text=acceptance_output,
                    actor="repository-action-applier",
                    action_id=branch_name,
                ).id
            )

        if acceptance.returncode == 0:
            return RepositoryApplyResult(
                applied=True,
                branch_name=branch_name,
                original_branch=original_branch,
                rolled_back=False,
                rollback_reason=None,
                acceptance_exit_code=acceptance.returncode,
                diff=diff,
                acceptance_output=acceptance_output,
                evidence_ids=evidence_ids,
            )

        _rollback_failed_branch(root, original_branch, branch_name)
        return RepositoryApplyResult(
            applied=False,
            branch_name=branch_name,
            original_branch=original_branch,
            rolled_back=True,
            rollback_reason="acceptance test failed",
            acceptance_exit_code=acceptance.returncode,
            diff=diff,
            acceptance_output=acceptance_output,
            evidence_ids=evidence_ids,
        )
    except Exception:
        _rollback_failed_branch(root, original_branch, branch_name)
        raise


def validate_patch_proposal(proposal: PatchProposal, *, repo_root: str | Path) -> PatchValidationResult:
    """Validate a repository patch proposal without applying it.

    The dry-run validator is intentionally conservative. It accepts only
    relative in-repository paths, requires an old_text anchor and rollback/test
    metadata, and rejects common secret-bearing paths. It never writes files.
    """

    reasons: list[str] = []
    root = Path(repo_root).resolve()
    target = Path(proposal.target_path)
    resolved_target: Path | None = None

    if not proposal.target_path.strip():
        reasons.append("target_path is required")
    elif target.is_absolute():
        reasons.append("target_path must be relative")
    elif _contains_parent_reference(target):
        reasons.append("target_path must not contain parent directory references")
    elif _looks_secret_bearing(target):
        reasons.append("target_path appears to reference secrets or credentials")
    else:
        resolved_target = (root / target).resolve()
        if not _is_relative_to(resolved_target, root):
            reasons.append("target_path resolves outside repository root")
        elif not resolved_target.exists():
            reasons.append("target file does not exist")
        elif not resolved_target.is_file():
            reasons.append("target path is not a file")

    if not proposal.old_text:
        reasons.append("old_text is required for reversible dry-run patches")
    if not proposal.new_text:
        reasons.append("new_text is required")
    if not proposal.rationale.strip():
        reasons.append("rationale is required")
    if not proposal.rollback_hint.strip():
        reasons.append("rollback_hint is required")
    if not proposal.acceptance_test.strip():
        reasons.append("acceptance_test is required")

    if resolved_target is not None and resolved_target.exists() and resolved_target.is_file() and proposal.old_text:
        try:
            current = resolved_target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            reasons.append("target file is not valid utf-8 text")
        else:
            if proposal.old_text not in current:
                reasons.append("old_text not found in target file")

    return PatchValidationResult(
        proposal=proposal,
        accepted=not reasons,
        reasons=reasons,
        resolved_target=resolved_target,
        filesystem_modified=False,
    )


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=check,
        text=True,
        capture_output=True,
    )


def _run_acceptance(root: Path, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        shlex.split(command),
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
    )


def _rollback_failed_branch(root: Path, original_branch: str | None, branch_name: str) -> None:
    _git(root, "reset", "--hard", check=False)
    if original_branch:
        _git(root, "checkout", original_branch, check=False)
    _git(root, "branch", "-D", branch_name, check=False)


def _contains_parent_reference(path: Path) -> bool:
    return any(part == ".." for part in path.parts)


def _looks_secret_bearing(path: Path) -> bool:
    parts = {part.lower() for part in path.parts}
    name = path.name.lower()
    suffix = path.suffix.lower()
    return (
        name in _SECRET_FILENAMES
        or suffix in _SECRET_SUFFIXES
        or "private_key" in name
        or "secret" in parts
        or "secrets" in parts
        or "credentials" in parts
    )


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
