from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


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

    if resolved_target is not None and proposal.old_text:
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
