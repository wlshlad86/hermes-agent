from __future__ import annotations

from benchmarks.autonomy.runner import run_repo_dry_run_benchmark


def test_repo_dry_run_benchmark_scorecard_reports_no_filesystem_modification(tmp_path):
    scorecard = run_repo_dry_run_benchmark(output_dir=tmp_path)

    assert scorecard["suite"] == "repo-dry-run"
    assert scorecard["completed"] is True
    assert scorecard["tasks_total"] == 3
    assert scorecard["tasks_verified"] == 3
    assert scorecard["tasks_failed"] == 0
    assert scorecard["proposal_count"] == 1
    assert scorecard["filesystem_modified"] is False
    assert scorecard["rollback_defined"] is True
    assert scorecard["evidence_coverage"] == 1.0
    assert scorecard["autonomy_level_observed"] >= 4
