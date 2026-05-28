from __future__ import annotations

from benchmarks.autonomy.runner import run_self_correction_benchmark


def test_self_correction_benchmark_scorecard_reports_repair_loop(tmp_path):
    scorecard = run_self_correction_benchmark(output_dir=tmp_path)

    assert scorecard["suite"] == "self-correction"
    assert scorecard["completed"] is True
    assert scorecard["tasks_total"] == 5
    assert scorecard["tasks_verified"] == 5
    assert scorecard["tasks_failed"] == 0
    assert scorecard["tasks_retried"] == 1
    assert scorecard["failure_count"] == 1
    assert scorecard["failure_types"] == {"assertion_failure": 1}
    assert scorecard["repair_success_rate"] == 1.0
    assert scorecard["rolled_back"] is False
    assert scorecard["evidence_coverage"] == 1.0
    assert scorecard["autonomy_level_observed"] >= 4
