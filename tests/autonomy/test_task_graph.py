from __future__ import annotations

import pytest

from agent.autonomy.controller import AutonomyController
from agent.autonomy.evidence import EvidenceStore
from agent.autonomy.task_graph import NodeStatus, TaskGraph, TaskNode


def test_task_graph_marks_dependencies_ready_only_after_verification():
    graph = TaskGraph(goal="ship bounded autonomy scaffold")
    inspect = graph.add_node(TaskNode(kind="inspect", title="Inspect repository"))
    implement = graph.add_node(
        TaskNode(kind="implement", title="Implement scaffold", dependencies=[inspect.id])
    )

    assert [node.id for node in graph.ready_nodes()] == [inspect.id]

    graph.mark_running(inspect.id)
    graph.mark_verified(inspect.id, evidence_ids=["ev-inspect"])

    assert graph.get(inspect.id).status is NodeStatus.VERIFIED
    assert [node.id for node in graph.ready_nodes()] == [implement.id]


def test_task_graph_rejects_verified_node_without_evidence():
    graph = TaskGraph(goal="prove claims")
    node = graph.add_node(TaskNode(kind="verify", title="Verify result"))

    graph.mark_running(node.id)

    with pytest.raises(ValueError, match="evidence"):
        graph.mark_verified(node.id, evidence_ids=[])


def test_evidence_store_hashes_and_retrieves_records(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.jsonl")

    record = store.capture_text(
        source_type="command",
        uri="pytest tests/autonomy",
        text="1 passed",
        actor="autonomy-controller",
        action_id="act-1",
    )

    assert record.id.startswith("ev_")
    assert record.content_hash
    assert store.get(record.id) == record
    assert store.coverage_for([record.id]) == 1.0


def test_autonomy_controller_executes_mock_plan_and_requires_evidence(tmp_path):
    evidence = EvidenceStore(tmp_path / "evidence.jsonl")
    graph = TaskGraph(goal="complete two reversible actions")
    first = graph.add_node(TaskNode(kind="inspect", title="Inspect"))
    second = graph.add_node(TaskNode(kind="verify", title="Verify", dependencies=[first.id]))

    controller = AutonomyController(graph=graph, evidence_store=evidence)
    result = controller.run_until_blocked(
        executor=lambda node: f"completed {node.title}",
        verifier=lambda node, action_result: True,
    )

    assert result.completed is True
    assert result.verified_nodes == 2
    assert graph.get(first.id).status is NodeStatus.VERIFIED
    assert graph.get(second.id).status is NodeStatus.VERIFIED
    assert evidence.coverage_for(graph.get(second.id).evidence_ids) == 1.0
