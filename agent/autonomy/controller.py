from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from agent.autonomy.evidence import EvidenceStore
from agent.autonomy.task_graph import NodeStatus, TaskGraph, TaskNode


@dataclass(frozen=True, slots=True)
class AutonomyRunResult:
    """Summary returned by a bounded autonomy-controller run."""

    completed: bool
    verified_nodes: int
    failed_nodes: int
    blocked: bool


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

    def run_until_blocked(
        self,
        *,
        executor: Callable[[TaskNode], str],
        verifier: Callable[[TaskNode, str], bool],
        max_steps: int | None = None,
    ) -> AutonomyRunResult:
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
                else:
                    self.graph.mark_failed(node.id, "verifier rejected action result")
            except Exception as exc:  # noqa: BLE001 - controller records arbitrary executor failure.
                self.graph.mark_failed(node.id, str(exc))
                break

        verified = sum(1 for node in self.graph.nodes.values() if node.status is NodeStatus.VERIFIED)
        failed = sum(1 for node in self.graph.nodes.values() if node.status is NodeStatus.FAILED)
        return AutonomyRunResult(
            completed=self.graph.completed(),
            verified_nodes=verified,
            failed_nodes=failed,
            blocked=not self.graph.completed() and failed == 0,
        )
