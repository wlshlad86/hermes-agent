from __future__ import annotations

import json

from benchmarks.autonomy.runner import run_smoke_benchmark


def test_smoke_benchmark_returns_scorecard_with_evidence(tmp_path):
    scorecard = run_smoke_benchmark(output_dir=tmp_path)

    assert scorecard["suite"] == "smoke"
    assert scorecard["tasks_total"] == 2
    assert scorecard["tasks_verified"] == 2
    assert scorecard["completed"] is True
    assert scorecard["evidence_coverage"] == 1.0
    assert scorecard["autonomy_level_observed"] >= 4

    scorecard_path = tmp_path / "scorecard.json"
    assert scorecard_path.exists()
    assert json.loads(scorecard_path.read_text(encoding="utf-8")) == scorecard
