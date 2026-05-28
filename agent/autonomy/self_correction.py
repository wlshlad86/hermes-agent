from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from agent.autonomy.evidence import EvidenceStore
from agent.autonomy.repository import (
    PatchProposal,
    RepositoryActionPlan,
    RepositoryApplyResult,
    apply_action_plan_on_disposable_branch,
)


class FailureCategory(str, Enum):
    """Failure categories for repository self-correction attempts."""

    NONE = "none"
    ASSERTION_FAILURE = "assertion_failure"
    SYNTAX_ERROR = "syntax_error"
    IMPORT_ERROR = "import_error"
    LINT_FAILURE = "lint_failure"
    TIMEOUT = "timeout"
    TOOL_RUNTIME_FAILURE = "tool_runtime_failure"
    PATCH_CONFLICT = "patch_conflict"
    DIRTY_REPOSITORY = "dirty_repository"
    DRY_RUN_VALIDATION_FAILED = "dry_run_validation_failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class FailureDiagnosis:
    """Machine-readable diagnosis for a failed self-correction attempt."""

    category: FailureCategory
    summary: str
    evidence_refs: list[str] = field(default_factory=list)
    recoverable: bool = True
    suggested_next_action: str | None = None


@dataclass(frozen=True, slots=True)
class RepairAttempt:
    """One bounded attempt to apply and verify a repository repair."""

    attempt: int
    branch_name: str
    diagnosis: FailureDiagnosis
    patch_proposal: PatchProposal | None
    acceptance_exit_code: int | None
    passed: bool
    rolled_back: bool
    evidence_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SelfCorrectionResult:
    """Aggregate result from a bounded repository self-correction loop."""

    completed: bool
    attempts: list[RepairAttempt]
    final_branch: str | None
    final_diff: str | None
    rolled_back: bool
    failure_reason: str | None
    autonomy_level_observed: int
    evidence_ids: list[str] = field(default_factory=list)


RepairStrategy = Callable[[FailureDiagnosis, int], RepositoryActionPlan | None]


def run_self_correction_loop(
    initial_plan: RepositoryActionPlan,
    *,
    repo_root: str | Path,
    branch_name: str,
    evidence_store: EvidenceStore | None = None,
    repair_strategy: RepairStrategy,
    max_attempts: int = 3,
) -> SelfCorrectionResult:
    """Run a bounded repository self-correction loop on disposable branches.

    Each failed attempt is applied through the repository branch applier, which
    performs dry-run validation, creates a disposable branch, captures evidence,
    and rolls back on acceptance failure. The self-correction loop diagnoses the
    failed attempt, asks the injected repair strategy for a replacement plan, and
    retries until a plan passes or a stop condition is reached.
    """

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    attempts: list[RepairAttempt] = []
    evidence_ids: list[str] = []
    current_plan: RepositoryActionPlan | None = initial_plan

    for attempt_number in range(1, max_attempts + 1):
        if current_plan is None:
            return SelfCorrectionResult(
                completed=False,
                attempts=attempts,
                final_branch=None,
                final_diff=None,
                rolled_back=any(attempt.rolled_back for attempt in attempts),
                failure_reason="repair strategy returned no plan",
                autonomy_level_observed=4 if attempts else 2,
                evidence_ids=evidence_ids,
            )

        attempt_branch = branch_name if attempt_number == 1 else f"{branch_name}-attempt-{attempt_number}"
        apply_result = apply_action_plan_on_disposable_branch(
            current_plan,
            repo_root=repo_root,
            branch_name=attempt_branch,
            evidence_store=evidence_store,
        )
        evidence_ids.extend(apply_result.evidence_ids)
        diagnosis = _diagnose_apply_result(apply_result)
        proposal = current_plan.proposals[0] if current_plan.proposals else None
        attempt = RepairAttempt(
            attempt=attempt_number,
            branch_name=attempt_branch,
            diagnosis=diagnosis,
            patch_proposal=proposal,
            acceptance_exit_code=apply_result.acceptance_exit_code,
            passed=apply_result.applied,
            rolled_back=apply_result.rolled_back,
            evidence_ids=list(apply_result.evidence_ids),
        )
        attempts.append(attempt)

        if apply_result.applied:
            return SelfCorrectionResult(
                completed=True,
                attempts=attempts,
                final_branch=attempt_branch,
                final_diff=apply_result.diff,
                rolled_back=False,
                failure_reason=None,
                autonomy_level_observed=4,
                evidence_ids=evidence_ids,
            )

        if not diagnosis.recoverable:
            return SelfCorrectionResult(
                completed=False,
                attempts=attempts,
                final_branch=None,
                final_diff=None,
                rolled_back=apply_result.rolled_back,
                failure_reason="non-recoverable failure",
                autonomy_level_observed=4,
                evidence_ids=evidence_ids,
            )

        if attempt_number == max_attempts:
            return SelfCorrectionResult(
                completed=False,
                attempts=attempts,
                final_branch=None,
                final_diff=None,
                rolled_back=True,
                failure_reason="retry budget exhausted",
                autonomy_level_observed=4,
                evidence_ids=evidence_ids,
            )

        current_plan = repair_strategy(diagnosis, attempt_number)

    raise AssertionError("unreachable self-correction loop exit")


def _diagnose_apply_result(result: RepositoryApplyResult) -> FailureDiagnosis:
    if result.applied:
        return FailureDiagnosis(
            category=FailureCategory.NONE,
            summary="acceptance test passed",
            evidence_refs=list(result.evidence_ids),
            recoverable=False,
            suggested_next_action=None,
        )

    reason = result.rollback_reason or "repository action failed"
    output = result.acceptance_output.lower()
    category = FailureCategory.UNKNOWN
    recoverable = True
    suggested_next_action = "generate a targeted repair patch and rerun acceptance tests"

    if reason == "repository is not clean":
        category = FailureCategory.DIRTY_REPOSITORY
        recoverable = False
        suggested_next_action = "restore repository cleanliness before retrying"
    elif reason == "dry-run validation failed":
        category = FailureCategory.DRY_RUN_VALIDATION_FAILED
        recoverable = False
        suggested_next_action = "produce a valid dry-run patch proposal before mutation"
    elif "syntaxerror" in output or "syntax error" in output:
        category = FailureCategory.SYNTAX_ERROR
    elif "assertionerror" in output or "assertion failed" in output:
        category = FailureCategory.ASSERTION_FAILURE
    elif "modulenotfounderror" in output or "importerror" in output:
        category = FailureCategory.IMPORT_ERROR
    elif "ruff" in output or "flake8" in output or "lint" in output:
        category = FailureCategory.LINT_FAILURE
    elif "timeout" in output or "timed out" in output:
        category = FailureCategory.TIMEOUT
    elif "no such file or directory" in output or "command not found" in output:
        category = FailureCategory.TOOL_RUNTIME_FAILURE
    elif "patch" in output and ("failed" in output or "conflict" in output):
        category = FailureCategory.PATCH_CONFLICT

    return FailureDiagnosis(
        category=category,
        summary=reason if not result.acceptance_output else result.acceptance_output[:500],
        evidence_refs=list(result.evidence_ids),
        recoverable=recoverable,
        suggested_next_action=suggested_next_action,
    )
