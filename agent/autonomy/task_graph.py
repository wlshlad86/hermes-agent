from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

from agent.autonomy.diagnostics import FailureRecord


class NodeStatus(str, Enum):
    """Lifecycle state for a bounded-autonomy task node."""

    PENDING = "pending"
    RUNNING = "running"
    VERIFIED = "verified"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


@dataclass(slots=True)
class TaskNode:
    """A small, reversible, verifiable unit of autonomous work."""

    kind: str
    title: str
    id: str = ""
    dependencies: list[str] = field(default_factory=list)
    status: NodeStatus = NodeStatus.PENDING
    evidence_ids: list[str] = field(default_factory=list)
    result: str | None = None
    error: str | None = None
    attempts: int = 0
    last_failure: FailureRecord | None = None


@dataclass(slots=True)
class TaskGraph:
    """Typed task graph used by the experimental autonomy controller."""

    goal: str
    nodes: dict[str, TaskNode] = field(default_factory=dict)
    _next_id: int = 1

    def add_node(self, node: TaskNode) -> TaskNode:
        if not node.kind.strip():
            raise ValueError("task node kind is required")
        if not node.title.strip():
            raise ValueError("task node title is required")
        if not node.id:
            node.id = f"node_{self._next_id:04d}"
            self._next_id += 1
        if node.id in self.nodes:
            raise ValueError(f"duplicate task node id: {node.id}")
        missing = [dep for dep in node.dependencies if dep not in self.nodes]
        if missing:
            raise ValueError(f"unknown dependencies for {node.id}: {missing}")
        self.nodes[node.id] = node
        return node

    def get(self, node_id: str) -> TaskNode:
        try:
            return self.nodes[node_id]
        except KeyError as exc:
            raise KeyError(f"unknown task node: {node_id}") from exc

    def ready_nodes(self) -> list[TaskNode]:
        return [
            node
            for node in self.nodes.values()
            if node.status is NodeStatus.PENDING and self._dependencies_verified(node)
        ]

    def mark_running(self, node_id: str) -> TaskNode:
        node = self.get(node_id)
        if node.status is not NodeStatus.PENDING:
            raise ValueError(f"node {node_id} cannot run from status {node.status.value}")
        if not self._dependencies_verified(node):
            raise ValueError(f"node {node_id} has unverified dependencies")
        node.attempts += 1
        node.status = NodeStatus.RUNNING
        return node

    def mark_verified(self, node_id: str, evidence_ids: Iterable[str], result: str | None = None) -> TaskNode:
        node = self.get(node_id)
        evidence = [evidence_id for evidence_id in evidence_ids if evidence_id]
        if not evidence:
            raise ValueError("verified task nodes require at least one evidence id")
        if node.status is not NodeStatus.RUNNING:
            raise ValueError(f"node {node_id} cannot verify from status {node.status.value}")
        node.evidence_ids = evidence
        node.result = result
        node.status = NodeStatus.VERIFIED
        node.error = None
        return node

    def mark_failed(self, node_id: str, error: str, failure: FailureRecord | None = None) -> TaskNode:
        node = self.get(node_id)
        node.status = NodeStatus.FAILED
        node.error = error
        node.last_failure = failure
        return node

    def mark_pending_for_retry(self, node_id: str, failure: FailureRecord) -> TaskNode:
        node = self.get(node_id)
        if node.status is not NodeStatus.RUNNING:
            raise ValueError(f"node {node_id} cannot retry from status {node.status.value}")
        node.status = NodeStatus.PENDING
        node.error = failure.message
        node.last_failure = failure
        return node

    def block_dependents_of(self, node_id: str) -> list[TaskNode]:
        blocked: list[TaskNode] = []
        for node in self.nodes.values():
            if node.status is NodeStatus.PENDING and node_id in node.dependencies:
                node.status = NodeStatus.BLOCKED
                node.error = f"dependency failed: {node_id}"
                blocked.append(node)
        return blocked

    def completed(self) -> bool:
        return bool(self.nodes) and all(
            node.status in {NodeStatus.VERIFIED, NodeStatus.SKIPPED}
            for node in self.nodes.values()
        )

    def _dependencies_verified(self, node: TaskNode) -> bool:
        return all(self.get(dep).status is NodeStatus.VERIFIED for dep in node.dependencies)
