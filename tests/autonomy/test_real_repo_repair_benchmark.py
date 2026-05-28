from __future__ import annotations

import json
import subprocess

from benchmarks.autonomy.runner import run_real_repo_repair_benchmark


def test_real_repo_repair_benchmark_uses_pytest_fixture_and_reports_repair(tmp_path):
    scorecard = run_real_repo_repair_benchmark(output_dir=tmp_path)

    assert scorecard["suite"] == "real-repo-repair"
    assert scorecard["completed"] is True
    assert scorecard["autonomy_level_observed"] >= 4
    assert scorecard["tasks_total"] == 7
    assert scorecard["tasks_verified"] == 7
    assert scorecard["tasks_failed"] == 0
    assert scorecard["tasks_retried"] == 1
    assert scorecard["failure_count"] == 1
    assert scorecard["failure_types"] == {"assertion_failure": 1}
    assert scorecard["initial_acceptance_exit_code"] != 0
    assert scorecard["final_acceptance_exit_code"] == 0
    assert scorecard["initial_test_failed"] is True
    assert scorecard["initial_bad_patch_failed"] is True
    assert scorecard["bad_patch_acceptance_exit_code"] != 0
    assert scorecard["bad_patch_rolled_back"] is True
    assert scorecard["diagnosis_category"] == "assertion_failure"
    assert scorecard["diagnosis_from_pytest_output"] is True
    assert scorecard["rollback_verified"] is True
    assert scorecard["repair_success_rate"] == 1.0
    assert scorecard["evidence_coverage"] == 1.0
    assert scorecard["final_branch"] == "autonomy-lab/benchmark-real-repo-repair-attempt-2"
    assert "calculator/core.py" in scorecard["final_diff"]
    assert scorecard["final_diff_retained"] is True
    assert scorecard["final_diff_path"] is not None
    assert scorecard["ruff_checked"] in {True, False}
    assert scorecard["ruff_acceptance_checked"] == scorecard["ruff_checked"]

    fixture_repo = tmp_path / "fixture-real-repo-repair"
    assert (fixture_repo / "calculator" / "core.py").exists()
    assert (fixture_repo / "tests" / "test_core.py").exists()
    assert scorecard["final_diff_path"] is not None
    assert "return a + b" in scorecard["final_diff"]
    assert subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=fixture_repo,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip() == "autonomy-lab/benchmark-real-repo-repair-attempt-2"

    persisted = json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))
    assert persisted == scorecard
