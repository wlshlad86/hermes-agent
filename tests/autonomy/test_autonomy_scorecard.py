from __future__ import annotations

from benchmarks.autonomy.runner import run_recovery_benchmark


def test_recovery_benchmark_scorecard_reports_retries_and_failure_types(tmp_path):
    scorecard = run_recovery_benchmark(output_dir=tmp_path)

    assert scorecard["suite"] == "recovery"
    assert scorecard["completed"] is True
    assert scorecard["tasks_total"] == 2
    assert scorecard["tasks_verified"] == 2
    assert scorecard["tasks_failed"] == 0
    assert scorecard["tasks_retried"] == 1
    assert scorecard["failure_count"] == 1
    assert scorecard["failure_types"] == {"verifier_rejection": 1}
    assert scorecard["evidence_coverage"] == 1.0
    assert scorecard["autonomy_level_observed"] >= 4
