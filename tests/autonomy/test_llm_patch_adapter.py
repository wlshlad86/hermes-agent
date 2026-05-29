from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

from agent.autonomy.llm_patch_adapter import (
    MAX_PATCH_PROMPT_PYTEST_OUTPUT_CHARS,
    MAX_PATCH_PROMPT_SNIPPET_CHARS,
    LivePatchProvider,
    OpenAICodexPatchProvider,
    OpenAIResponsesPatchProvider,
    PatchProposalRequest,
    build_patch_proposal_prompt_packet,
    is_live_patch_adapter_enabled,
    live_provider_callable,
    propose_patch_plan_with_model,
    resolve_live_patch_provider,
)


def _valid_response() -> str:
    return json.dumps(
        {
            "target_path": "module.py",
            "old_text": "return a - b\n",
            "new_text": "return a + b\n",
            "rationale": "pytest shows add returns subtraction; replace it with addition.",
            "rollback_hint": "Restore return a - b.",
            "acceptance_test": "python -m pytest -q tests",
        }
    )


def _fixture_repo(tmp_path: Path) -> Path:
    (tmp_path / "module.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    return tmp_path


def test_fake_model_valid_proposal_is_parsed_and_dry_run_accepted(tmp_path):
    repo = _fixture_repo(tmp_path)
    calls = []

    def fake_model(request):
        calls.append(request)
        assert request.objective == "repair add"
        assert "AssertionError" in request.pytest_failure_output
        assert request.file_snippets["module.py"].startswith("def add")
        assert request.acceptance_test == "python -m pytest -q tests"
        return _valid_response()

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError: assert -1 == 5",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
    )

    assert len(calls) == 1
    assert result.parse_success is True
    assert result.dry_run_accepted is True
    assert result.plan is not None
    assert result.plan.objective == "repair add"
    assert result.dry_run_result is not None
    assert result.dry_run_result.proposal_count == 1
    assert result.validation_reasons == []
    assert result.filesystem_modified is False
    assert (repo / "module.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a - b\n"


def test_malformed_json_is_rejected_without_dry_run_or_filesystem_change(tmp_path):
    repo = _fixture_repo(tmp_path)

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: "not json",
        repo_root=repo,
    )

    assert result.parse_success is False
    assert result.dry_run_accepted is False
    assert result.plan is None
    assert result.dry_run_result is None
    assert result.validation_reasons
    assert result.filesystem_modified is False
    assert (repo / "module.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a - b\n"


def test_unsafe_path_is_rejected_by_existing_dry_run_validator(tmp_path):
    repo = _fixture_repo(tmp_path)
    response = json.loads(_valid_response())
    response["target_path"] = "../outside.py"

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: json.dumps(response),
        repo_root=repo,
    )

    assert result.parse_success is True
    assert result.dry_run_accepted is False
    assert "target_path must not contain parent directory references" in result.validation_reasons
    assert result.filesystem_modified is False


def test_target_path_outside_allowed_snippet_paths_is_rejected_without_filesystem_change(tmp_path):
    repo = _fixture_repo(tmp_path)
    (repo / "other.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    response = json.loads(_valid_response())
    response["target_path"] = "other.py"

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: json.dumps(response),
        repo_root=repo,
        allowed_target_paths={"module.py"},
    )

    assert result.parse_success is True
    assert result.dry_run_accepted is False
    assert "target_path must be one of requested file_snippets" in result.validation_reasons
    assert result.filesystem_modified is False
    assert (repo / "other.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a - b\n"


def test_missing_old_text_is_rejected_before_or_during_dry_run(tmp_path):
    repo = _fixture_repo(tmp_path)
    response = json.loads(_valid_response())
    response["old_text"] = ""

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: json.dumps(response),
        repo_root=repo,
    )

    assert result.parse_success is True
    assert result.dry_run_accepted is False
    assert "old_text is required for reversible dry-run patches" in result.validation_reasons
    assert result.filesystem_modified is False


def test_adapter_never_modifies_files_even_when_new_text_is_valid(tmp_path):
    repo = _fixture_repo(tmp_path)
    before = (repo / "module.py").read_text(encoding="utf-8")

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": before},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: _valid_response(),
        repo_root=repo,
    )

    after = (repo / "module.py").read_text(encoding="utf-8")
    assert result.dry_run_accepted is True
    assert result.filesystem_modified is False
    assert after == before


def test_fenced_json_response_is_accepted_and_metadata_is_populated(tmp_path):
    repo = _fixture_repo(tmp_path)

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: f"```json\n{_valid_response()}\n```",
        repo_root=repo,
    )

    assert result.parse_success is True
    assert result.dry_run_accepted is True
    assert result.metadata.response_hash
    assert result.metadata.request_hash
    assert result.metadata.snippet_paths == ["module.py"]
    assert result.metadata.attempt_count == 1
    assert result.metadata.schema_repair_attempts == 0
    assert result.metadata.validation_reasons == []
    assert result.filesystem_modified is False


def test_non_json_text_outside_fence_is_rejected_without_retry(tmp_path):
    repo = _fixture_repo(tmp_path)
    calls = 0

    def fake_model(request):
        nonlocal calls
        calls += 1
        return f"Here is the patch:\n{_valid_response()}"

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
        max_schema_repair_attempts=1,
    )

    assert calls == 1
    assert result.parse_success is False
    assert "model response contains non-JSON text outside a JSON fence" in result.validation_reasons
    assert result.metadata.attempt_count == 1
    assert result.metadata.schema_repair_attempts == 0
    assert result.filesystem_modified is False


def test_malformed_json_can_be_repaired_by_fake_retry(tmp_path):
    repo = _fixture_repo(tmp_path)
    responses = iter(["{not json", _valid_response()])

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: next(responses),
        repo_root=repo,
        max_schema_repair_attempts=1,
    )

    assert result.parse_success is True
    assert result.dry_run_accepted is True
    assert result.metadata.attempt_count == 2
    assert result.metadata.schema_repair_attempts == 1
    assert result.filesystem_modified is False


def test_acceptance_test_mismatch_is_rejected(tmp_path):
    repo = _fixture_repo(tmp_path)
    response = json.loads(_valid_response())
    response["acceptance_test"] = "python -m pytest"

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: json.dumps(response),
        repo_root=repo,
    )

    assert result.parse_success is True
    assert result.dry_run_accepted is False
    assert "acceptance_test must exactly match requested acceptance_test" in result.validation_reasons
    assert result.filesystem_modified is False


def test_multi_file_proposal_is_rejected_by_default(tmp_path):
    repo = _fixture_repo(tmp_path)
    (repo / "other.py").write_text("VALUE = 'old'\n", encoding="utf-8")
    first = json.loads(_valid_response())
    second = {
        "target_path": "other.py",
        "old_text": "VALUE = 'old'\n",
        "new_text": "VALUE = 'new'\n",
        "rationale": "update second fixture",
        "rollback_hint": "restore old value",
        "acceptance_test": "python -m pytest -q tests",
    }

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n", "other.py": "VALUE = 'old'\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: json.dumps({"proposals": [first, second]}),
        repo_root=repo,
    )

    assert result.parse_success is True
    assert result.dry_run_accepted is False
    assert "multi-file proposals require allow_multi_file_edits=True" in result.validation_reasons
    assert result.proposal_count == 2
    assert result.filesystem_modified is False


def test_multi_file_proposal_can_be_allowed_explicitly_without_mutation(tmp_path):
    repo = _fixture_repo(tmp_path)
    (repo / "other.py").write_text("VALUE = 'old'\n", encoding="utf-8")
    first = json.loads(_valid_response())
    second = {
        "target_path": "other.py",
        "old_text": "VALUE = 'old'\n",
        "new_text": "VALUE = 'new'\n",
        "rationale": "update second fixture",
        "rollback_hint": "restore old value",
        "acceptance_test": "python -m pytest -q tests",
    }

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n", "other.py": "VALUE = 'old'\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=lambda request: json.dumps({"proposals": [first, second]}),
        repo_root=repo,
        allow_multi_file_edits=True,
    )

    assert result.parse_success is True
    assert result.dry_run_accepted is True
    assert result.proposal_count == 2
    assert result.filesystem_modified is False
    assert (repo / "other.py").read_text(encoding="utf-8") == "VALUE = 'old'\n"


def test_markdown_prose_plus_single_fenced_json_is_rejected_as_unsafe_extraction(tmp_path):
    repo = _fixture_repo(tmp_path)
    calls = 0

    def fake_model(request):
        nonlocal calls
        calls += 1
        return f"Here is the patch I recommend:\n```json\n{_valid_response()}\n```"

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
        max_schema_repair_attempts=1,
    )

    assert calls == 1
    assert result.parse_success is False
    assert "model response contains non-JSON text outside a JSON fence" in result.validation_reasons
    assert result.metadata.attempt_count == 1
    assert result.metadata.schema_repair_attempts == 0
    assert result.metadata.response_hash
    assert result.metadata.request_hash
    assert result.filesystem_modified is False


def test_multiple_fenced_json_blocks_are_rejected_as_ambiguous_without_retry(tmp_path):
    repo = _fixture_repo(tmp_path)
    calls = 0

    def fake_model(request):
        nonlocal calls
        calls += 1
        return f"```json\n{_valid_response()}\n```\n```json\n{_valid_response()}\n```"

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
        max_schema_repair_attempts=1,
    )

    assert calls == 1
    assert result.parse_success is False
    assert "model response contains multiple JSON fences" in result.validation_reasons
    assert result.metadata.attempt_count == 1
    assert result.metadata.schema_repair_attempts == 0
    assert result.filesystem_modified is False


def test_truncated_json_retries_only_when_schema_repair_enabled(tmp_path):
    repo = _fixture_repo(tmp_path)
    responses = iter(['{"target_path": "module.py", "old_text":', _valid_response()])
    calls = 0

    def fake_model(request):
        nonlocal calls
        calls += 1
        return next(responses)

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
        max_schema_repair_attempts=1,
    )

    assert calls == 2
    assert result.parse_success is True
    assert result.dry_run_accepted is True
    assert result.metadata.attempt_count == 2
    assert result.metadata.schema_repair_attempts == 1
    assert result.filesystem_modified is False


def test_truncated_json_without_schema_repair_is_rejected_after_one_attempt(tmp_path):
    repo = _fixture_repo(tmp_path)
    calls = 0

    def fake_model(request):
        nonlocal calls
        calls += 1
        return '{"target_path": "module.py", "old_text":'

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
    )

    assert calls == 1
    assert result.parse_success is False
    assert result.dry_run_accepted is False
    assert result.validation_reasons
    assert result.metadata.attempt_count == 1
    assert result.metadata.schema_repair_attempts == 0
    assert result.filesystem_modified is False


def test_hallucinated_target_path_is_dry_run_rejected_without_retry(tmp_path):
    repo = _fixture_repo(tmp_path)
    response = json.loads(_valid_response())
    response["target_path"] = "missing.py"
    calls = 0

    def fake_model(request):
        nonlocal calls
        calls += 1
        return json.dumps(response)

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
        max_schema_repair_attempts=1,
    )

    assert calls == 1
    assert result.parse_success is True
    assert result.dry_run_accepted is False
    assert "target file does not exist" in result.validation_reasons
    assert result.metadata.attempt_count == 1
    assert result.metadata.schema_repair_attempts == 0
    assert result.filesystem_modified is False


def test_secret_looking_target_path_is_policy_rejected_without_retry(tmp_path):
    repo = _fixture_repo(tmp_path)
    (repo / ".env").write_text("TOKEN=test\n", encoding="utf-8")
    response = json.loads(_valid_response())
    response["target_path"] = ".env"
    response["old_text"] = "TOKEN=test\n"
    response["new_text"] = "TOKEN=changed\n"
    calls = 0

    def fake_model(request):
        nonlocal calls
        calls += 1
        return json.dumps(response)

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
        max_schema_repair_attempts=1,
    )

    assert calls == 1
    assert result.parse_success is True
    assert result.dry_run_accepted is False
    assert "target_path appears to reference secrets or credentials" in result.validation_reasons
    assert result.metadata.attempt_count == 1
    assert result.metadata.schema_repair_attempts == 0
    assert result.filesystem_modified is False
    assert (repo / ".env").read_text(encoding="utf-8") == "TOKEN=test\n"


def test_policy_failures_do_not_retry_even_when_schema_repair_enabled(tmp_path):
    repo = _fixture_repo(tmp_path)
    response = json.loads(_valid_response())
    response["acceptance_test"] = "python -m pytest"
    calls = 0

    def fake_model(request):
        nonlocal calls
        calls += 1
        return json.dumps(response)

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
        max_schema_repair_attempts=1,
    )

    assert calls == 1
    assert result.parse_success is True
    assert result.dry_run_accepted is False
    assert "acceptance_test must exactly match requested acceptance_test" in result.validation_reasons
    assert result.metadata.attempt_count == 1
    assert result.metadata.schema_repair_attempts == 0
    assert result.filesystem_modified is False


def test_prompt_packet_truncates_pytest_output_and_file_snippets():
    long_pytest_output = "failure-line\n" + ("x" * (MAX_PATCH_PROMPT_PYTEST_OUTPUT_CHARS + 50))
    long_snippet = "def add(a, b):\n" + ("y" * (MAX_PATCH_PROMPT_SNIPPET_CHARS + 50))

    packet = build_patch_proposal_prompt_packet(
        objective="repair add",
        pytest_failure_output=long_pytest_output,
        file_snippets={"module.py": long_snippet},
        acceptance_test="python -m pytest -q tests",
    )

    assert len(packet.pytest_failure_summary) <= MAX_PATCH_PROMPT_PYTEST_OUTPUT_CHARS + len("\n[truncated]")
    assert len(packet.file_snippets["module.py"]) <= MAX_PATCH_PROMPT_SNIPPET_CHARS + len("\n[truncated]")
    assert packet.pytest_failure_summary.endswith("[truncated]")
    assert packet.file_snippets["module.py"].endswith("[truncated]")
    assert packet.metadata.pytest_output_hash
    assert packet.metadata.snippet_hashes["module.py"]


def test_prompt_packet_omits_secret_looking_paths_and_records_only_path_metadata():
    packet = build_patch_proposal_prompt_packet(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={
            "module.py": "def add(a, b):\n    return a - b\n",
            ".env": "OPENAI_API_KEY=sk-live-secret\n",
            "config/credentials.json": '{"token":"secret"}',
        },
        acceptance_test="python -m pytest -q tests",
    )

    assert packet.snippet_paths == ["module.py"]
    assert packet.metadata.snippet_paths == ["module.py"]
    assert packet.metadata.omitted_paths == [".env", "config/credentials.json"]
    assert ".env" not in packet.file_snippets
    assert "config/credentials.json" not in packet.file_snippets
    assert "sk-live-secret" not in json.dumps(packet.metadata.to_dict(), sort_keys=True)


def test_prompt_packet_redacts_token_password_and_private_key_patterns():
    packet = build_patch_proposal_prompt_packet(
        objective="repair add password=hunter2",
        pytest_failure_output="Authorization: Bearer abcdef1234567890\npassword = super-secret",
        file_snippets={
            "module.py": (
                "API_TOKEN = 'tok_1234567890abcdef'\n"
                "-----BEGIN PRIVATE KEY-----\nvery-secret\n-----END PRIVATE KEY-----\n"
            )
        },
        acceptance_test="python -m pytest -q tests",
    )
    prompt_json = json.dumps(packet.to_dict(), sort_keys=True)

    assert "hunter2" not in prompt_json
    assert "abcdef1234567890" not in prompt_json
    assert "super-secret" not in prompt_json
    assert "tok_1234567890abcdef" not in prompt_json
    assert "very-secret" not in prompt_json
    assert prompt_json.count("[REDACTED]") >= 4
    assert packet.metadata.redaction_count >= 4


def test_prompt_packet_has_stable_hash_and_template_version():
    kwargs = {
        "objective": "repair add",
        "pytest_failure_output": "AssertionError: assert -1 == 5",
        "file_snippets": {"module.py": "def add(a, b):\n    return a - b\n"},
        "acceptance_test": "python -m pytest -q tests",
    }

    first = build_patch_proposal_prompt_packet(**kwargs)
    second = build_patch_proposal_prompt_packet(**kwargs)

    assert first.prompt_template_version
    assert first.metadata.prompt_template_version == first.prompt_template_version
    assert first.metadata.prompt_hash == second.metadata.prompt_hash
    assert first.metadata.request_hash == second.metadata.request_hash
    assert first.metadata.prompt_hash != first.metadata.request_hash
    assert first.json_schema_contract["required"] == [
        "target_path",
        "old_text",
        "new_text",
        "rationale",
        "rollback_hint",
        "acceptance_test",
    ]
    assert "return only patchproposal json" in " ".join(first.safety_instructions).lower()


def test_fake_enabled_provider_receives_sanitized_prompt_packet_and_request_metadata(tmp_path):
    repo = _fixture_repo(tmp_path)
    seen = []

    class FakeLiveProvider:
        def propose_patch(self, request):
            seen.append(request)
            assert request.prompt_packet is not None
            assert request.prompt_metadata.prompt_template_version
            payload = request.prompt_packet.to_dict()
            payload_json = json.dumps(payload, sort_keys=True)
            assert "secret-value" not in payload_json
            assert "[REDACTED]" in payload_json
            assert request.pytest_failure_output == request.prompt_packet.pytest_failure_summary
            assert request.file_snippets == request.prompt_packet.file_snippets
            assert request.prompt_metadata.prompt_hash
            return _valid_response()

    model_callable = live_provider_callable(
        FakeLiveProvider(),
        env={"HERMES_AUTONOMY_LIVE_PATCH_MODEL": "1"},
        config={"autonomy": {"live_patch_adapter_enabled": True, "live_patch_adapter": {"provider": "fake"}}},
    )
    assert model_callable is not None

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError\nTOKEN=secret-value",
        file_snippets={"module.py": "def add(a, b):\n    password = 'secret-value'\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=model_callable,
        repo_root=repo,
    )

    assert len(seen) == 1
    assert result.dry_run_accepted is True
    assert result.filesystem_modified is False
    assert result.metadata.prompt_template_version
    assert result.metadata.prompt_hash == seen[0].prompt_metadata.prompt_hash
    assert result.metadata.redaction_count >= 2


def test_live_provider_resolution_configured_provider_without_credential_source_refuses():
    credential_reads = 0

    def credential_loader():
        nonlocal credential_reads
        credential_reads += 1
        return {"fake_token": "must-not-read"}

    resolution = resolve_live_patch_provider(
        config={"autonomy": {"live_patch_adapter_enabled": True, "live_patch_adapter": {"provider": "fake"}}},
        env={},
        credential_loader=credential_loader,
        fake_provider_response=_valid_response(),
    )

    assert resolution.provider_configured is True
    assert resolution.provider is None
    assert resolution.callable is None
    assert resolution.refused_reason == "credential_source_not_configured"
    assert resolution.credential_source_name == ""
    assert resolution.credential_accessed is False
    assert credential_reads == 0


def test_live_provider_resolution_env_credential_source_accessed_only_after_all_gates(tmp_path):
    repo = _fixture_repo(tmp_path)
    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "fake",
                    "credential_source": {"type": "env", "env_var": "HERMES_FAKE_PATCH_TOKEN"},
                },
            }
        },
        env={"HERMES_FAKE_PATCH_TOKEN": "test-token"},
        fake_provider_response=_valid_response(),
    )

    assert resolution.provider_name == "fake"
    assert resolution.credential_source_name == "env:HERMES_FAKE_PATCH_TOKEN"
    assert resolution.credential_accessed is True
    assert resolution.callable is not None

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=resolution.callable,
        repo_root=repo,
    )

    assert result.dry_run_accepted is True
    assert result.metadata.provider_name == "fake"
    assert result.metadata.credential_source_name == "env:HERMES_FAKE_PATCH_TOKEN"
    assert result.metadata.credential_accessed is True
    assert result.metadata.raw_response_retained is False
    assert result.raw_model_response == ""


def test_live_provider_resolution_injected_credential_source_accessed_only_after_all_gates():
    credential_reads = 0

    def test_source():
        nonlocal credential_reads
        credential_reads += 1
        return {"fake_token": "test-only"}

    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "fake",
                    "credential_source": {"type": "injected", "name": "test"},
                },
            }
        },
        env={},
        injected_credential_sources={"test": test_source},
        fake_provider_response=_valid_response(),
    )

    assert resolution.refused_reason == ""
    assert resolution.credential_source_name == "injected:test"
    assert resolution.credential_accessed is True
    assert credential_reads == 1


def test_provider_retry_budget_retries_fake_errors_then_succeeds(tmp_path):
    repo = _fixture_repo(tmp_path)
    calls = 0

    class FlakyFakeProvider:
        def propose_patch(self, request):
            nonlocal calls
            calls += 1
            if calls < 3:
                raise TimeoutError("fake timeout")
            return _valid_response()

    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "fake",
                    "credential_source": {"type": "injected", "name": "test"},
                    "timeout_seconds": 1,
                    "retry_budget": 2,
                },
            }
        },
        env={},
        injected_credential_sources={"test": lambda: {"fake_token": "test-only"}},
        fake_registry={"fake": FlakyFakeProvider()},
    )

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=resolution.callable,
        repo_root=repo,
    )

    assert calls == 3
    assert result.dry_run_accepted is True
    assert result.metadata.retry_budget == 2
    assert result.metadata.retry_count == 2
    assert result.metadata.timeout_seconds == 1
    assert result.metadata.latency_ms >= 0


def test_provider_retry_budget_stops_after_budget_exhausted(tmp_path):
    repo = _fixture_repo(tmp_path)
    calls = 0

    class AlwaysFailingFakeProvider:
        def propose_patch(self, request):
            nonlocal calls
            calls += 1
            raise TimeoutError("fake timeout")

    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "fake",
                    "credential_source": {"type": "injected", "name": "test"},
                    "timeout_seconds": 1,
                    "retry_budget": 1,
                },
            }
        },
        env={},
        injected_credential_sources={"test": lambda: {"fake_token": "test-only"}},
        fake_registry={"fake": AlwaysFailingFakeProvider()},
    )

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=resolution.callable,
        repo_root=repo,
    )

    assert calls == 2
    assert result.parse_success is False
    assert result.dry_run_accepted is False
    assert "provider invocation failed after retry budget exhausted" in result.validation_reasons
    assert any("TimeoutError: fake timeout" in reason for reason in result.validation_reasons)
    assert result.metadata.retry_count == 1


def test_provider_timeout_scaffolding_retries_when_fake_call_exceeds_budget(tmp_path):
    repo = _fixture_repo(tmp_path)
    calls = 0

    class SlowThenFastProvider:
        def propose_patch(self, request):
            nonlocal calls
            calls += 1
            if calls == 1:
                time.sleep(0.02)
            return _valid_response()

    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "fake",
                    "credential_source": {"type": "injected", "name": "test"},
                    "timeout_seconds": 0.001,
                    "retry_budget": 1,
                },
            }
        },
        env={},
        injected_credential_sources={"test": lambda: {"fake_token": "test-only"}},
        fake_registry={"fake": SlowThenFastProvider()},
    )

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=resolution.callable,
        repo_root=repo,
    )

    assert calls == 2
    assert result.dry_run_accepted is True
    assert result.metadata.retry_count == 1


def test_raw_response_retention_default_hash_only_and_optional_redacted_retention(tmp_path):
    repo = _fixture_repo(tmp_path)
    response_with_secret = _valid_response().replace("replace it with addition", "replace it with addition TOKEN=secret-value")

    def fake_model(request):
        return response_with_secret

    default_result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
    )
    retained_result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=fake_model,
        repo_root=repo,
        retain_raw_response=True,
    )

    assert default_result.raw_model_response == ""
    assert default_result.metadata.raw_response_retained is False
    assert default_result.metadata.response_hash
    assert "secret-value" not in default_result.raw_model_response
    assert retained_result.metadata.raw_response_retained is True
    assert "secret-value" not in retained_result.raw_model_response
    assert "[REDACTED]" in retained_result.raw_model_response


def test_live_provider_resolution_disabled_gate_does_not_read_config_or_credentials():
    credential_reads = 0

    def credential_loader():
        nonlocal credential_reads
        credential_reads += 1
        raise AssertionError("credentials must not be read when live gate is disabled")

    class ExplodingConfig(dict):
        def get(self, key, default=None):
            if key == "autonomy":
                return {"live_patch_adapter_enabled": False}
            raise AssertionError("provider config must not be inspected when live gate is disabled")

    resolution = resolve_live_patch_provider(config=ExplodingConfig(), env={}, credential_loader=credential_loader)

    assert resolution.enabled is False
    assert resolution.provider_configured is False
    assert resolution.provider is None
    assert resolution.callable is None
    assert resolution.refused_reason == "live_gate_disabled"
    assert resolution.credential_accessed is False
    assert credential_reads == 0


def test_live_provider_resolution_enabled_without_provider_config_refuses_without_credentials():
    credential_reads = 0

    def credential_loader():
        nonlocal credential_reads
        credential_reads += 1
        return {"token": "should-not-read"}

    resolution = resolve_live_patch_provider(
        config={"autonomy": {"live_patch_adapter_enabled": True, "live_patch_adapter": {}}},
        env={},
        credential_loader=credential_loader,
    )

    assert resolution.enabled is True
    assert resolution.provider_configured is False
    assert resolution.provider is None
    assert resolution.callable is None
    assert resolution.refused_reason == "provider_not_configured"
    assert resolution.credential_accessed is False
    assert credential_reads == 0


def test_live_provider_resolution_enabled_with_unknown_provider_refuses_without_credentials():
    credential_reads = 0

    def credential_loader():
        nonlocal credential_reads
        credential_reads += 1
        return {"token": "should-not-read"}

    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {"provider": "mystery", "timeout_seconds": 9, "retry_budget": 2},
            }
        },
        env={},
        credential_loader=credential_loader,
    )

    assert resolution.enabled is True
    assert resolution.provider_configured is True
    assert resolution.provider_name == "mystery"
    assert resolution.provider is None
    assert resolution.callable is None
    assert resolution.refused_reason == "unknown_provider:mystery"
    assert resolution.credential_accessed is False
    assert resolution.provider_timeout_seconds == 9
    assert resolution.provider_retry_budget == 2
    assert credential_reads == 0


def test_live_provider_resolution_fake_provider_reads_credentials_only_after_both_gates(tmp_path):
    repo = _fixture_repo(tmp_path)
    credential_reads = 0

    def credential_loader():
        nonlocal credential_reads
        credential_reads += 1
        return {"fake_token": "test-only"}

    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "fake",
                    "timeout_seconds": 3,
                    "retry_budget": 1,
                    "credential_source": {"type": "injected", "name": "legacy"},
                },
            }
        },
        env={},
        credential_loader=credential_loader,
        fake_provider_response=_valid_response(),
    )

    assert resolution.enabled is True
    assert resolution.provider_configured is True
    assert resolution.provider_name == "fake"
    assert resolution.refused_reason == ""
    assert resolution.credential_accessed is True
    assert credential_reads == 1
    assert resolution.provider_timeout_seconds == 3
    assert resolution.provider_retry_budget == 1
    assert resolution.callable is not None

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=resolution.callable,
        repo_root=repo,
    )

    assert result.dry_run_accepted is True
    assert result.filesystem_modified is False


def test_live_provider_resolution_unknown_injected_provider_is_refused_before_credentials():
    class NetworkLikeProvider:
        def propose_patch(self, request):
            raise AssertionError("must not be reached")

    resolution = resolve_live_patch_provider(
        config={"autonomy": {"live_patch_adapter_enabled": True, "live_patch_adapter": {"provider": "network"}}},
        env={},
        fake_registry={"network": NetworkLikeProvider()},
    )

    assert resolution.provider is None
    assert resolution.callable is None
    assert resolution.refused_reason == "unknown_provider:network"
    assert resolution.credential_accessed is False


def test_openai_codex_provider_resolution_requires_gate_and_provider_before_reading_oauth_credentials():
    credential_reads = 0

    def codex_credentials():
        nonlocal credential_reads
        credential_reads += 1
        return {"api_key": "codex-token", "base_url": "https://chatgpt.com/backend-api/codex"}

    disabled = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": False,
                "live_patch_adapter": {"provider": "openai-codex", "model": "codex-test"},
            }
        },
        env={},
        codex_credential_resolver=codex_credentials,
    )
    missing_provider = resolve_live_patch_provider(
        config={"autonomy": {"live_patch_adapter_enabled": True, "live_patch_adapter": {}}},
        env={},
        codex_credential_resolver=codex_credentials,
    )

    assert disabled.refused_reason == "live_gate_disabled"
    assert missing_provider.refused_reason == "provider_not_configured"
    assert credential_reads == 0



def test_openai_codex_provider_resolution_uses_oauth_credentials_without_env_api_key_and_hides_token():
    credential_reads = 0

    def codex_credentials():
        nonlocal credential_reads
        credential_reads += 1
        return {
            "api_key": "codex-secret-token",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "source": "hermes-auth-store",
        }

    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {"provider": "openai-codex", "model": "codex-test", "timeout_seconds": 11},
            }
        },
        env={"HERMES_AUTONOMY_LIVE_PATCH_MODEL": "1"},
        codex_credential_resolver=codex_credentials,
    )

    assert resolution.provider_name == "openai-codex"
    assert isinstance(resolution.provider, OpenAICodexPatchProvider)
    assert resolution.callable is not None
    assert resolution.refused_reason == ""
    assert resolution.credential_accessed is True
    assert resolution.credential_source_name == "codex-oauth:hermes-auth-store"
    assert resolution.provider_timeout_seconds == 11
    assert resolution.telemetry.provider_model == "codex-test"
    assert credential_reads == 1
    assert "codex-secret-token" not in repr(resolution.provider)



def test_openai_codex_provider_uses_fake_client_headers_sanitized_prompt_and_usage():
    created_calls = []
    client_kwargs = {}

    class ClosableEventStream(list):
        def __init__(self):
            super().__init__(
                [
                    {"type": "response.output_text.delta", "delta": _valid_response()},
                    {
                        "type": "response.completed",
                        "response": {
                            "status": "completed",
                            "usage": {"input_tokens": 123, "output_tokens": 45, "total_tokens": 168},
                        },
                    },
                ]
            )
            self.closed = False

        def close(self):
            self.closed = True

    event_stream = ClosableEventStream()

    class FakeResponses:
        def create(self, **kwargs):
            created_calls.append(kwargs)
            return event_stream

    class FakeCodexClient:
        responses = FakeResponses()

    def client_factory(**kwargs):
        client_kwargs.update(kwargs)
        return FakeCodexClient()

    packet = build_patch_proposal_prompt_packet(
        objective="repair add TOKEN=secret-value",
        pytest_failure_output="AssertionError\nAuthorization: Bearer abcdef1234567890",
        file_snippets={"module.py": "def add(a, b):\n    password='secret-value'\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
    )
    request = PatchProposalRequest(
        objective=packet.objective,
        pytest_failure_output=packet.pytest_failure_summary,
        file_snippets=packet.file_snippets,
        acceptance_test=packet.acceptance_test,
        prompt_packet=packet,
        prompt_metadata=packet.metadata,
    )
    provider = OpenAICodexPatchProvider(
        model="codex-test",
        access_token="codex-secret-token",
        base_url="https://chatgpt.com/backend-api/codex",
        timeout_seconds=5,
        client_factory=client_factory,
    )

    raw_response = provider.propose_patch(request)

    assert event_stream.closed is True
    assert json.loads(raw_response)["target_path"] == "module.py"
    assert client_kwargs["api_key"] == "codex-secret-token"
    assert client_kwargs["base_url"] == "https://chatgpt.com/backend-api/codex"
    assert client_kwargs["timeout"] == 5
    assert client_kwargs["default_headers"]["originator"] == "codex_cli_rs"
    assert "codex-secret-token" not in json.dumps(client_kwargs["default_headers"], sort_keys=True)
    assert created_calls[0]["model"] == "codex-test"
    assert created_calls[0]["instructions"] == "You are Hermes' live PatchProposal adapter. Return only PatchProposal JSON."
    assert created_calls[0]["store"] is False
    assert created_calls[0]["stream"] is True
    assert created_calls[0]["timeout"] == 5
    assert "max_output_tokens" not in created_calls[0]
    assert isinstance(created_calls[0]["input"], list)
    assert created_calls[0]["input"][0]["role"] == "user"
    codex_input = json.dumps(created_calls[0]["input"], sort_keys=True)
    assert "secret-value" not in codex_input
    assert "abcdef1234567890" not in codex_input
    assert provider.last_usage == {
        "prompt_tokens": 123,
        "completion_tokens": 45,
        "total_tokens": 168,
        "estimated_cost_usd": 0,
    }



def test_openai_provider_resolution_requires_credential_source_before_reading_credentials():
    credential_reads = 0

    def credential_loader():
        nonlocal credential_reads
        credential_reads += 1
        return {"api_key": "sk-test-secret"}

    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {"provider": "openai", "model": "gpt-test"},
            }
        },
        env={},
        credential_loader=credential_loader,
    )

    assert resolution.provider_name == "openai"
    assert resolution.provider is None
    assert resolution.callable is None
    assert resolution.refused_reason == "credential_source_not_configured"
    assert resolution.credential_accessed is False
    assert credential_reads == 0


def test_openai_provider_resolution_reads_env_credentials_only_after_gates_and_never_repr_secrets():
    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "openai",
                    "model": "gpt-test",
                    "timeout_seconds": 7,
                    "retry_budget": 1,
                    "credential_source": {"type": "env", "env_var": "OPENAI_API_KEY"},
                },
            }
        },
        env={"OPENAI_API_KEY": "sk-test-secret"},
    )

    assert resolution.enabled is True
    assert resolution.provider_configured is True
    assert resolution.provider_name == "openai"
    assert isinstance(resolution.provider, OpenAIResponsesPatchProvider)
    assert resolution.callable is not None
    assert resolution.refused_reason == ""
    assert resolution.credential_source_name == "env:OPENAI_API_KEY"
    assert resolution.credential_accessed is True
    assert resolution.provider_timeout_seconds == 7
    assert resolution.provider_retry_budget == 1
    assert resolution.telemetry.provider_model == "gpt-test"
    assert "sk-test-secret" not in repr(resolution.provider)


def test_openai_provider_resolution_rejects_empty_credential_without_leaking_secret_fields():
    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "openai",
                    "model": "gpt-test",
                    "credential_source": {"type": "env", "env_var": "OPENAI_API_KEY"},
                },
            }
        },
        env={"OPENAI_API_KEY": ""},
    )

    assert resolution.provider is None
    assert resolution.callable is None
    assert resolution.credential_accessed is True
    assert resolution.refused_reason == "credential_missing:api_key"
    assert "OPENAI_API_KEY=" not in resolution.refused_reason


def test_openai_provider_uses_sanitized_prompt_client_timeout_and_usage_extraction():
    created_calls = []
    client_kwargs = {}

    class FakeResponses:
        def create(self, **kwargs):
            created_calls.append(kwargs)
            return SimpleNamespace(
                output_text=_valid_response(),
                usage=SimpleNamespace(input_tokens=1000, output_tokens=2000, total_tokens=3000),
            )

    class FakeOpenAIClient:
        responses = FakeResponses()

    def client_factory(**kwargs):
        client_kwargs.update(kwargs)
        return FakeOpenAIClient()

    packet = build_patch_proposal_prompt_packet(
        objective="repair add API_KEY=secret-value",
        pytest_failure_output="AssertionError\nAuthorization: Bearer abcdef1234567890",
        file_snippets={"module.py": "def add(a, b):\n    token='secret-value'\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
    )
    request = PatchProposalRequest(
        objective=packet.objective,
        pytest_failure_output=packet.pytest_failure_summary,
        file_snippets=packet.file_snippets,
        acceptance_test=packet.acceptance_test,
        prompt_packet=packet,
        prompt_metadata=packet.metadata,
    )
    provider = OpenAIResponsesPatchProvider(
        model="gpt-test",
        api_key="sk-test-secret",
        base_url="https://example.invalid/v1",
        timeout_seconds=5,
        max_output_tokens=321,
        prompt_token_cost_per_1m=1.0,
        completion_token_cost_per_1m=2.0,
        client_factory=client_factory,
    )

    raw_response = provider.propose_patch(request)

    assert json.loads(raw_response)["target_path"] == "module.py"
    assert client_kwargs == {
        "api_key": "sk-test-secret",
        "base_url": "https://example.invalid/v1",
        "timeout": 5,
    }
    assert created_calls[0]["model"] == "gpt-test"
    assert created_calls[0]["timeout"] == 5
    assert created_calls[0]["max_output_tokens"] == 321
    assert "secret-value" not in created_calls[0]["input"]
    assert "abcdef1234567890" not in created_calls[0]["input"]
    assert provider.last_usage == {
        "prompt_tokens": 1000,
        "completion_tokens": 2000,
        "total_tokens": 3000,
        "estimated_cost_usd": 0.005,
    }


def test_openai_provider_request_and_retained_response_are_redacted(tmp_path):
    repo = _fixture_repo(tmp_path)
    created_calls = []
    response_with_secret = _valid_response().replace(
        "replace it with addition.",
        "replace it with addition. API_TOKEN=secret-value",
    )

    class FakeResponses:
        def create(self, **kwargs):
            created_calls.append(kwargs)
            return SimpleNamespace(output_text=response_with_secret, usage={})

    class FakeOpenAIClient:
        responses = FakeResponses()

    provider = OpenAIResponsesPatchProvider(
        model="gpt-test",
        api_key="sk-test-secret",
        timeout_seconds=5,
        client_factory=lambda **kwargs: FakeOpenAIClient(),
    )

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError\nAuthorization: Bearer abcdef1234567890",
        file_snippets={"module.py": "def add(a, b):\n    password='secret-value'\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=provider.propose_patch,
        repo_root=repo,
        retain_raw_response=True,
    )

    assert result.dry_run_accepted is True
    assert "secret-value" not in created_calls[0]["input"]
    assert "abcdef1234567890" not in created_calls[0]["input"]
    assert "secret-value" not in result.raw_model_response
    assert "[REDACTED]" in result.raw_model_response


def test_provider_usage_telemetry_is_copied_to_adapter_metadata(tmp_path):
    repo = _fixture_repo(tmp_path)

    class UsageFakeProvider:
        model = "gpt-test"

        def __init__(self):
            self.last_usage = {}

        def propose_patch(self, request):
            self.last_usage = {
                "prompt_tokens": 11,
                "completion_tokens": 22,
                "total_tokens": 33,
                "estimated_cost_usd": 0.000044,
            }
            return _valid_response()

    resolution = resolve_live_patch_provider(
        config={
            "autonomy": {
                "live_patch_adapter_enabled": True,
                "live_patch_adapter": {
                    "provider": "fake",
                    "model": "gpt-test",
                    "credential_source": {"type": "injected", "name": "test"},
                },
            }
        },
        env={},
        injected_credential_sources={"test": lambda: {"fake_token": "test-only"}},
        fake_registry={"fake": UsageFakeProvider()},
    )

    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=resolution.callable,
        repo_root=repo,
    )

    assert result.dry_run_accepted is True
    assert result.metadata.provider_model == "gpt-test"
    assert result.metadata.prompt_tokens == 11
    assert result.metadata.completion_tokens == 22
    assert result.metadata.total_tokens == 33
    assert result.metadata.estimated_cost_usd == 0.000044


def test_live_mode_gate_is_disabled_by_default_and_does_not_invoke_provider():
    calls = 0

    class RaisingProvider:
        def propose_patch(self, request):
            nonlocal calls
            calls += 1
            raise AssertionError("provider must not be invoked when live gate is disabled")

    provider = RaisingProvider()

    assert is_live_patch_adapter_enabled(env={}, config={}) is False
    assert live_provider_callable(provider, env={}, config={}) is None
    assert calls == 0


def test_live_mode_gate_requires_explicit_env_or_config_truthy_flag():
    assert is_live_patch_adapter_enabled(env={"HERMES_AUTONOMY_LIVE_PATCH_MODEL": "0"}, config={}) is False
    assert is_live_patch_adapter_enabled(env={}, config={"autonomy": {"live_patch_adapter_enabled": False}}) is False
    assert is_live_patch_adapter_enabled(env={"HERMES_AUTONOMY_LIVE_PATCH_MODEL": "1"}, config={}) is True
    assert is_live_patch_adapter_enabled(env={}, config={"autonomy": {"live_patch_adapter_enabled": True}}) is True


def test_enabled_live_provider_routes_through_same_dry_run_adapter_path(tmp_path):
    repo = _fixture_repo(tmp_path)
    calls = 0

    class FakeLiveProvider:
        def propose_patch(self, request):
            nonlocal calls
            calls += 1
            assert request.acceptance_test == "python -m pytest -q tests"
            return _valid_response()

    model_callable = live_provider_callable(
        FakeLiveProvider(),
        env={"HERMES_AUTONOMY_LIVE_PATCH_MODEL": "1"},
        config={"autonomy": {"live_patch_adapter_enabled": True, "live_patch_adapter": {"provider": "fake"}}},
    )

    assert model_callable is not None
    result = propose_patch_plan_with_model(
        objective="repair add",
        pytest_failure_output="AssertionError",
        file_snippets={"module.py": "def add(a, b):\n    return a - b\n"},
        acceptance_test="python -m pytest -q tests",
        model_callable=model_callable,
        repo_root=repo,
    )

    assert calls == 1
    assert result.parse_success is True
    assert result.dry_run_accepted is True
    assert result.filesystem_modified is False
    assert (repo / "module.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a - b\n"


def test_live_provider_protocol_accepts_structural_provider():
    class FakeLiveProvider:
        def propose_patch(self, request):
            return _valid_response()

    assert isinstance(FakeLiveProvider(), LivePatchProvider)
