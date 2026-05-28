from __future__ import annotations

import json
import subprocess

from agent.autonomy.llm_patch_adapter import PatchProposalRequest
from benchmarks.autonomy.runner import main, run_llm_patch_adapter_benchmark


def test_llm_patch_adapter_benchmark_dry_runs_fake_model_then_repairs_on_disposable_branch(tmp_path):
    scorecard = run_llm_patch_adapter_benchmark(output_dir=tmp_path)

    assert scorecard["suite"] == "llm-patch-adapter"
    assert scorecard["completed"] is True
    assert scorecard["dry_run_accepted"] is True
    assert scorecard["proposal_count"] == 1
    assert scorecard["adapter_filesystem_modified"] is False
    assert scorecard["model_authored_repair_passed"] is True
    assert scorecard["adapter_prompt_template_version"]
    assert scorecard["adapter_prompt_hash"]
    assert scorecard["adapter_response_hash"]
    assert scorecard["adapter_request_hash"]
    assert scorecard["adapter_snippet_paths"] == ["calculator/core.py"]
    assert scorecard["adapter_snippet_hashes"]["calculator/core.py"]
    assert scorecard["adapter_pytest_output_hash"]
    assert scorecard["adapter_redaction_count"] == 0
    assert scorecard["adapter_omitted_paths"] == []
    assert scorecard["adapter_attempt_count"] == 1
    assert scorecard["adapter_schema_repair_attempts"] == 0
    assert scorecard["live_enabled"] is False
    assert scorecard["live_provider_invoked"] is False
    assert scorecard["live_provider_configured"] is False
    assert scorecard["live_provider_name"] == ""
    assert scorecard["live_provider_refused_reason"] == "live_gate_disabled"
    assert scorecard["credential_accessed"] is False
    assert scorecard["provider_timeout_seconds"] == 0
    assert scorecard["provider_retry_budget"] == 0
    assert scorecard["provider_retry_count"] == 0
    assert scorecard["provider_latency_ms"] == 0
    assert scorecard["provider_model"] == ""
    assert scorecard["provider_prompt_tokens"] == 0
    assert scorecard["provider_completion_tokens"] == 0
    assert scorecard["provider_total_tokens"] == 0
    assert scorecard["provider_estimated_cost_usd"] == 0
    assert scorecard["raw_response_retained"] is False
    assert scorecard["model_source"] == "fake-model"
    assert scorecard["retry_count"] == 1
    assert scorecard["evidence_coverage"] == 1.0
    assert scorecard["final_branch"] == "autonomy-lab/benchmark-llm-patch-adapter-attempt-2"
    assert scorecard["final_diff_retained"] is True
    assert "calculator/core.py" in scorecard["final_diff"]
    assert "return a + b" in scorecard["final_diff"]

    fixture_repo = tmp_path / "fixture-llm-patch-adapter"
    assert subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=fixture_repo,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip() == scorecard["final_branch"]
    assert json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))["suite"] == "llm-patch-adapter"


def test_llm_patch_adapter_benchmark_does_not_invoke_provider_when_live_disabled(tmp_path):
    calls = 0

    class RaisingProvider:
        def propose_patch(self, request: PatchProposalRequest) -> str:
            nonlocal calls
            calls += 1
            raise AssertionError("live provider must not be invoked by default")

    scorecard = run_llm_patch_adapter_benchmark(output_dir=tmp_path, live_provider=RaisingProvider())

    assert scorecard["completed"] is True
    assert scorecard["live_enabled"] is False
    assert scorecard["live_provider_invoked"] is False
    assert scorecard["model_source"] == "fake-model"
    assert scorecard["live_provider_configured"] is False
    assert scorecard["live_provider_refused_reason"] == "live_gate_disabled"
    assert scorecard["credential_accessed"] is False
    assert calls == 0


def test_llm_patch_adapter_benchmark_routes_enabled_provider_through_dry_run_path(tmp_path):
    calls = 0

    class FakeLiveProvider:
        def propose_patch(self, request: PatchProposalRequest) -> str:
            nonlocal calls
            calls += 1
            assert request.acceptance_test.endswith("scripts/acceptance.py")
            assert request.prompt_packet is not None
            assert request.prompt_metadata.prompt_template_version
            assert request.prompt_packet.file_snippets == request.file_snippets
            assert request.prompt_packet.metadata.prompt_hash == request.prompt_metadata.prompt_hash
            assert request.prompt_packet.metadata.omitted_paths == []
            return json.dumps(
                {
                    "target_path": "calculator/core.py",
                    "old_text": request.file_snippets["calculator/core.py"],
                    "new_text": request.file_snippets["calculator/core.py"].replace("return a - b", "return a + b"),
                    "rationale": "Repair subtraction with addition through the dry-run adapter path.",
                    "rollback_hint": "Restore calculator/core.py from main branch.",
                    "acceptance_test": request.acceptance_test,
                },
                sort_keys=True,
            )

    scorecard = run_llm_patch_adapter_benchmark(
        output_dir=tmp_path,
        live_provider=FakeLiveProvider(),
        live_config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "fake",
                    "credential_source": {"type": "env", "env_var": "HERMES_FAKE_PATCH_TOKEN"},
                },
            }
        },
        live_env={"HERMES_FAKE_PATCH_TOKEN": "test-token"},
    )

    assert scorecard["completed"] is True
    assert scorecard["live_enabled"] is True
    assert scorecard["live_provider_invoked"] is True
    assert scorecard["model_source"] == "live-provider"
    assert scorecard["live_provider_configured"] is True
    assert scorecard["live_provider_name"] == "fake"
    assert scorecard["live_provider_refused_reason"] == ""
    assert scorecard["credential_accessed"] is True
    assert scorecard["credential_source_name"] == "env:HERMES_FAKE_PATCH_TOKEN"
    assert scorecard["provider_timeout_seconds"] == 0
    assert scorecard["provider_retry_budget"] == 0
    assert scorecard["raw_response_retained"] is False
    assert scorecard["adapter_filesystem_modified"] is False
    assert scorecard["dry_run_accepted"] is True
    assert calls == 1


def test_llm_patch_adapter_cli_live_provider_opt_in_uses_env_gate_without_real_network(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HERMES_AUTONOMY_LIVE_PATCH_MODEL", "1")
    monkeypatch.setenv("HERMES_FAKE_PATCH_TOKEN", "test-token")

    exit_code = main(
        [
            "--suite",
            "llm-patch-adapter",
            "--output-dir",
            str(tmp_path),
            "--live-provider",
            "fake",
            "--live-provider-api-key-env",
            "HERMES_FAKE_PATCH_TOKEN",
        ]
    )

    assert exit_code == 0
    scorecard = json.loads(capsys.readouterr().out)
    assert scorecard["completed"] is True
    assert scorecard["live_enabled"] is True
    assert scorecard["live_provider_invoked"] is True
    assert scorecard["model_source"] == "live-provider"
    assert scorecard["credential_accessed"] is True
    assert scorecard["credential_source_name"] == "env:HERMES_FAKE_PATCH_TOKEN"
    assert scorecard["raw_response_retained"] is False
