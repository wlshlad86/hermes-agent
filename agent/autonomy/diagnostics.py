from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class FailureType(str, Enum):
    """Structured failure classes emitted by the autonomy controller."""

    EXECUTOR_EXCEPTION = "executor_exception"
    VERIFIER_REJECTION = "verifier_rejection"


@dataclass(frozen=True, slots=True)
class FailureRecord:
    """Machine-readable diagnosis for one failed autonomy attempt."""

    node_id: str
    failure_type: FailureType
    message: str
    attempt: int
    retryable: bool
