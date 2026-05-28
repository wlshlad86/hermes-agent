from __future__ import annotations

from benchmarks.autonomy.runner import run_repo_apply_benchmark


def test_repo_apply_benchmark_scorecard_reports_branch_application(tmp_path):
    scorecard = run_repo_apply_benchmark(output_dir=tmp_path)

    assert scorecard["suite"] == "repo-apply"
    assert scorecard["completed"] is True
    assert scorecard["tasks_total"] == 4
    assert scorecard["tasks_verified"] == 4
    assert scorecard["tasks_failed"] == 0
    assert scorecard["patch_applied"] is True
    assert scorecard["rolled_back"] is False
    assert scorecard["acceptance_exit_code"] == 0
    assert scorecard["evidence_coverage"] == 1.0
    assert scorecard["autonomy_level_observed"] >= 4
