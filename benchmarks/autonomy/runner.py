from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from agent.autonomy.controller import AutonomyController
from agent.autonomy.evidence import EvidenceStore
from agent.autonomy.task_graph import TaskGraph, TaskNode


def run_smoke_benchmark(*, output_dir: str | Path) -> dict[str, Any]:
    """Run the smallest deterministic autonomy benchmark.

    The smoke suite intentionally avoids model and network calls. It proves the
    experimental autonomy loop can execute a dependency-ordered graph, capture
    evidence, verify nodes, and emit a machine-readable scorecard.
    """

    start = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    evidence = EvidenceStore(out / "evidence.jsonl")
    graph = TaskGraph(goal="autonomy smoke benchmark")
    inspect = graph.add_node(TaskNode(kind="inspect", title="Inspect fixture objective"))
    graph.add_node(TaskNode(kind="verify", title="Verify fixture result", dependencies=[inspect.id]))

    controller = AutonomyController(graph=graph, evidence_store=evidence)
    result = controller.run_until_blocked(
        executor=lambda node: f"smoke benchmark action completed: {node.kind}:{node.title}",
        verifier=lambda node, action_result: "completed" in action_result and node.kind in {"inspect", "verify"},
    )

    evidence_ids = [evidence_id for node in graph.nodes.values() for evidence_id in node.evidence_ids]
    scorecard: dict[str, Any] = {
        "suite": "smoke",
        "completed": result.completed,
        "tasks_total": len(graph.nodes),
        "tasks_verified": result.verified_nodes,
        "tasks_failed": result.failed_nodes,
        "evidence_records": len(evidence_ids),
        "evidence_coverage": evidence.coverage_for(evidence_ids),
        "autonomy_level_observed": 4 if result.completed else 2,
        "duration_seconds": round(time.monotonic() - start, 6),
    }
    (out / "scorecard.json").write_text(
        json.dumps(scorecard, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return scorecard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Hermes autonomy benchmarks")
    parser.add_argument("--suite", default="smoke", choices=["smoke"])
    parser.add_argument("--output-dir", default=".autonomy-runs/smoke")
    args = parser.parse_args(argv)

    scorecard = run_smoke_benchmark(output_dir=args.output_dir)
    print(json.dumps(scorecard, indent=2, sort_keys=True))
    return 0 if scorecard["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
