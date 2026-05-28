from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from agent.autonomy.diagnostics import FailureRecord, FailureType
from agent.autonomy.evidence import EvidenceStore
from agent.autonomy.task_graph import NodeStatus, TaskGraph, TaskNode


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded retry budget for one controller run."""

    max_attempts_per_node: int = 1

    def __post_init__(self) -> None:
        if self.max_attempts_per_node < 1:
            raise ValueError("max_attempts_per_node must be >= 1")


@dataclass(frozen=True, slots=True)
class AutonomyRunResult:
    """Summary returned by a bounded autonomy-controller run."""

    completed: bool
    verified_nodes: int
    failed_nodes: int
    blocked: bool
    retried_nodes: int = 0
    failure_count: int = 0
    failures: tuple[FailureRecord, ...] = field(default_factory=tuple)


class AutonomyController:
    """Minimal planner/executor/verifier loop over an existing task graph.

    This scaffold deliberately accepts executor/verifier callables so tests and
    benchmarks can drive deterministic local autonomy before wiring in LLM/tool
    execution. Production integrations should pass policy-checked executors.
    """

    def __init__(self, *, graph: TaskGraph, evidence_store: EvidenceStore, actor: str = "autonomy-controller"):
        self.graph = graph
        self.evidence_store = evidence_store
        self.actor = actor
        self.failures: list[FailureRecord] = []

    def run_until_blocked(
        self,
        *,
        executor: Callable[[TaskNode], str],
        verifier: Callable[[TaskNode, str], bool],
        max_steps: int | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> AutonomyRunResult:
        policy = retry_policy or RetryPolicy()
        steps = 0
        while True:
            if max_steps is not None and steps >= max_steps:
                break
            ready = self.graph.ready_nodes()
            if not ready:
                break
            node = ready[0]
            steps += 1
            self.graph.mark_running(node.id)
            try:
                action_result = executor(node)
                evidence = self.evidence_store.capture_text(
                    source_type="autonomy_action",
                    uri=f"task_graph:{node.id}",
                    text=action_result,
                    actor=self.actor,
                    action_id=node.id,
                )
                if verifier(node, action_result):
                    self.graph.mark_verified(node.id, [evidence.id], result=action_result)
                    continue
                self._handle_failure(
                    node,
                    FailureType.VERIFIER_REJECTION,
                    "verifier rejected action result",
                    policy,
                )
            except Exception as exc:  # noqa: BLE001 - controller records arbitrary executor failure.
                self._handle_failure(node, FailureType.EXECUTOR_EXCEPTION, str(exc), policy)

        verified = sum(1 for node in self.graph.nodes.values() if node.status is NodeStatus.VERIFIED)
        failed = sum(1 for node in self.graph.nodes.values() if node.status is NodeStatus.FAILED)
        retried = sum(1 for node in self.graph.nodes.values() if node.attempts > 1)
        return AutonomyRunResult(
            completed=self.graph.completed(),
            verified_nodes=verified,
            failed_nodes=failed,
            blocked=not self.graph.completed() and failed == 0,
            retried_nodes=retried,
            failure_count=len(self.failures),
            failures=tuple(self.failures),
        )

    def _handle_failure(
        self,
        node: TaskNode,
        failure_type: FailureType,
        message: str,
        policy: RetryPolicy,
    ) -> None:
        retryable = node.attempts < policy.max_attempts_per_node
        failure = FailureRecord(
            node_id=node.id,
            failure_type=failure_type,
            message=message,
            attempt=node.attempts,
            retryable=retryable,
        )
        self.failures.append(failure)
        if retryable:
            self.graph.mark_pending_for_retry(node.id, failure)
            return
        self.graph.mark_failed(node.id, message, failure)
        self.graph.block_dependents_of(node.id)
