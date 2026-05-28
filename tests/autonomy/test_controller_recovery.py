from __future__ import annotations

from agent.autonomy.controller import AutonomyController, RetryPolicy
from agent.autonomy.diagnostics import FailureType
from agent.autonomy.evidence import EvidenceStore
from agent.autonomy.task_graph import NodeStatus, TaskGraph, TaskNode


def test_controller_retries_verifier_rejection_and_records_structured_failure(tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    graph = TaskGraph(goal="recover from a bad first action")
    node = graph.add_node(TaskNode(kind="repair", title="Patch failing behavior"))
    attempts: list[str] = []

    def executor(task_node: TaskNode) -> str:
        attempts.append(task_node.id)
        return "bad output" if len(attempts) == 1 else "fixed output"

    controller = AutonomyController(graph=graph, evidence_store=evidence)
    result = controller.run_until_blocked(
        executor=executor,
        verifier=lambda task_node, action_result: action_result == "fixed output",
        retry_policy=RetryPolicy(max_attempts_per_node=2),
    )

    assert result.completed is True
    assert result.retried_nodes == 1
    assert result.failure_count == 1
    assert len(attempts) == 2
    assert graph.get(node.id).status is NodeStatus.VERIFIED
    assert graph.get(node.id).attempts == 2
    assert graph.get(node.id).last_failure is not None
    assert graph.get(node.id).last_failure.failure_type is FailureType.VERIFIER_REJECTION
    assert graph.get(node.id).last_failure.retryable is True
    assert graph.get(node.id).last_failure.attempt == 1


def test_controller_stops_after_retry_budget_and_marks_terminal_failure(tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    graph = TaskGraph(goal="classify persistent executor failure")
    node = graph.add_node(TaskNode(kind="execute", title="Run unstable action"))

    controller = AutonomyController(graph=graph, evidence_store=evidence)
    result = controller.run_until_blocked(
        executor=lambda task_node: (_ for _ in ()).throw(RuntimeError("boom")),
        verifier=lambda task_node, action_result: True,
        retry_policy=RetryPolicy(max_attempts_per_node=2),
    )

    failed = graph.get(node.id)
    assert result.completed is False
    assert result.failed_nodes == 1
    assert result.failure_count == 2
    assert failed.status is NodeStatus.FAILED
    assert failed.attempts == 2
    assert failed.last_failure is not None
    assert failed.last_failure.failure_type is FailureType.EXECUTOR_EXCEPTION
    assert failed.last_failure.retryable is False
    assert "boom" in failed.last_failure.message


def test_terminal_failure_blocks_dependent_nodes(tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    graph = TaskGraph(goal="do not continue after failed prerequisite")
    first = graph.add_node(TaskNode(kind="execute", title="Prerequisite"))
    second = graph.add_node(TaskNode(kind="verify", title="Dependent", dependencies=[first.id]))

    controller = AutonomyController(graph=graph, evidence_store=evidence)
    result = controller.run_until_blocked(
        executor=lambda task_node: "never accepted",
        verifier=lambda task_node, action_result: False,
        retry_policy=RetryPolicy(max_attempts_per_node=1),
    )

    assert result.completed is False
    assert graph.get(first.id).status is NodeStatus.FAILED
    assert graph.get(second.id).status is NodeStatus.BLOCKED
    assert graph.get(second.id).error == f"dependency failed: {first.id}"
