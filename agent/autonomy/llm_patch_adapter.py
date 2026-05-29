from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from agent.autonomy.repository import PatchProposal, RepositoryActionPlan, RepositoryDryRunResult


MAX_PATCH_PROMPT_PYTEST_OUTPUT_CHARS = 8_000
MAX_PATCH_PROMPT_SNIPPET_CHARS = 12_000
PATCH_PROMPT_TEMPLATE_VERSION = "patch-proposal-v1"
_TRUNCATION_MARKER = "\n[truncated]"


@dataclass(frozen=True, slots=True)
class PatchPromptMetadata:
    """Sanitized prompt provenance; contains hashes and counters, not raw source."""

    prompt_template_version: str
    prompt_hash: str
    request_hash: str
    snippet_paths: list[str]
    snippet_hashes: dict[str, str]
    pytest_output_hash: str
    redaction_count: int
    omitted_paths: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_template_version": self.prompt_template_version,
            "prompt_hash": self.prompt_hash,
            "request_hash": self.request_hash,
            "snippet_paths": self.snippet_paths,
            "snippet_hashes": self.snippet_hashes,
            "pytest_output_hash": self.pytest_output_hash,
            "redaction_count": self.redaction_count,
            "omitted_paths": self.omitted_paths,
        }


@dataclass(frozen=True, slots=True)
class PatchPromptPacket:
    """Sanitized, minimized prompt contract for future live patch providers."""

    prompt_template_version: str
    objective: str
    acceptance_test: str
    pytest_failure_summary: str
    file_snippets: Mapping[str, str]
    json_schema_contract: Mapping[str, Any]
    safety_instructions: tuple[str, ...]
    snippet_paths: list[str]
    metadata: PatchPromptMetadata

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_template_version": self.prompt_template_version,
            "objective": self.objective,
            "acceptance_test": self.acceptance_test,
            "pytest_failure_summary": self.pytest_failure_summary,
            "file_snippets": dict(self.file_snippets),
            "json_schema_contract": dict(self.json_schema_contract),
            "safety_instructions": list(self.safety_instructions),
            "snippet_paths": self.snippet_paths,
            "metadata": self.metadata.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PatchProposalRequest:
    """Bounded, sanitized context passed to a model that may only propose patch JSON."""

    objective: str
    pytest_failure_output: str
    file_snippets: Mapping[str, str]
    acceptance_test: str
    prompt_packet: PatchPromptPacket
    prompt_metadata: PatchPromptMetadata


@dataclass(frozen=True, slots=True)
class PatchProposalMetadata:
    """Stable provenance metadata for dry-run-only model patch authoring."""

    response_hash: str
    request_hash: str
    snippet_paths: list[str]
    attempt_count: int
    schema_repair_attempts: int
    prompt_template_version: str = ""
    prompt_hash: str = ""
    snippet_hashes: dict[str, str] = field(default_factory=dict)
    pytest_output_hash: str = ""
    redaction_count: int = 0
    omitted_paths: list[str] = field(default_factory=list)
    provider_name: str = ""
    credential_source_name: str = ""
    credential_accessed: bool = False
    timeout_seconds: float = 0
    retry_budget: int = 0
    retry_count: int = 0
    latency_ms: int = 0
    provider_model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0
    raw_response_retained: bool = False
    validation_reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LlmPatchProposalResult:
    """Dry-run-only outcome for a model-authored patch proposal."""

    parse_success: bool
    dry_run_accepted: bool
    validation_reasons: list[str]
    filesystem_modified: bool
    plan: RepositoryActionPlan | None = None
    dry_run_result: RepositoryDryRunResult | None = None
    raw_model_response: str = ""
    proposal_count: int = 0
    metadata: PatchProposalMetadata = field(
        default_factory=lambda: PatchProposalMetadata(
            response_hash="",
            request_hash="",
            snippet_paths=[],
            attempt_count=0,
            schema_repair_attempts=0,
            prompt_template_version="",
            prompt_hash="",
            snippet_hashes={},
            pytest_output_hash="",
            redaction_count=0,
            omitted_paths=[],
            provider_name="",
            credential_source_name="",
            credential_accessed=False,
            timeout_seconds=0,
            retry_budget=0,
            retry_count=0,
            latency_ms=0,
            provider_model="",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0,
            raw_response_retained=False,
            validation_reasons=[],
        )
    )


ModelCallable = Callable[[PatchProposalRequest], str]


@runtime_checkable
class LivePatchProvider(Protocol):
    """Provider boundary for future live model patch proposal generation.

    M7.8a deliberately defines only the callable interface and opt-in gate.
    Concrete providers must be supplied by callers and remain disabled by
    default; this module does not import SDKs, read credentials, or perform
    network calls.
    """

    def propose_patch(self, request: PatchProposalRequest) -> str:
        """Return PatchProposal JSON for the existing dry-run adapter path."""
        ...


_LIVE_PATCH_ENV_VAR = "HERMES_AUTONOMY_LIVE_PATCH_MODEL"
_TRUE_VALUES = {"1", "true", "yes", "on"}


def is_live_patch_adapter_enabled(
    *,
    env: Mapping[str, str] | None = None,
    config: Mapping[str, Any] | None = None,
) -> bool:
    """Return whether live patch proposal generation is explicitly enabled.

    The default is disabled. A caller may opt in through either the environment
    gate or an injected config mapping. This helper intentionally does not read
    credentials or construct a provider.
    """

    effective_env = os.environ if env is None else env
    env_value = str(effective_env.get(_LIVE_PATCH_ENV_VAR, "")).strip().lower()
    if env_value in _TRUE_VALUES:
        return True

    if not config:
        return False
    autonomy_config = config.get("autonomy")
    if isinstance(autonomy_config, Mapping):
        return bool(autonomy_config.get("live_patch_adapter_enabled", False))
    return bool(config.get("live_patch_adapter_enabled", False))


def live_provider_callable(
    provider: LivePatchProvider,
    *,
    env: Mapping[str, str] | None = None,
    config: Mapping[str, Any] | None = None,
) -> ModelCallable | None:
    """Expose a provider as a model callable only when the live gate is enabled."""

    if not is_live_patch_adapter_enabled(env=env, config=config):
        return None
    if not str(_live_patch_provider_config(config).get("provider", "")).strip():
        return None
    return provider.propose_patch


@dataclass(slots=True)
class ProviderInvocationTelemetry:
    """Mutable runtime metadata for the live-provider boundary."""

    provider_name: str = ""
    provider_model: str = ""
    credential_source_name: str = ""
    credential_accessed: bool = False
    timeout_seconds: float = 0
    retry_budget: int = 0
    retry_count: int = 0
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0


@dataclass(frozen=True, slots=True)
class LivePatchProviderResolution:
    """Result of live patch provider config resolution."""

    enabled: bool
    provider_configured: bool
    provider_name: str
    provider: LivePatchProvider | None
    callable: ModelCallable | None
    refused_reason: str
    credential_accessed: bool
    provider_timeout_seconds: float
    provider_retry_budget: int
    credential_source_name: str = ""
    telemetry: ProviderInvocationTelemetry = field(default_factory=ProviderInvocationTelemetry)


@dataclass(frozen=True, slots=True)
class FakePatchProvider:
    """Test-only provider used to exercise the live boundary without network calls."""

    response: str

    def propose_patch(self, request: PatchProposalRequest) -> str:
        return self.response


@dataclass(slots=True)
class OpenAIResponsesPatchProvider:
    """OpenAI Responses-backed PatchProposal provider, instantiated only after live gates pass."""

    model: str
    api_key: str = field(repr=False)
    base_url: str | None = None
    default_headers: Mapping[str, str] | None = None
    timeout_seconds: float = 0
    max_output_tokens: int = 4096
    prompt_token_cost_per_1m: float = 0
    completion_token_cost_per_1m: float = 0
    client_factory: Callable[..., Any] | None = field(default=None, repr=False)
    last_usage: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def propose_patch(self, request: PatchProposalRequest) -> str:
        client = self._client()
        response = client.responses.create(
            model=self.model,
            input=_openai_patch_prompt(request),
            max_output_tokens=self.max_output_tokens,
            timeout=self.timeout_seconds or None,
        )
        usage = _extract_openai_usage(response)
        self.last_usage = {
            **usage,
            "estimated_cost_usd": _estimate_provider_cost_usd(
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                prompt_token_cost_per_1m=self.prompt_token_cost_per_1m,
                completion_token_cost_per_1m=self.completion_token_cost_per_1m,
            ),
        }
        return _extract_openai_response_text(response)

    def _client(self) -> Any:
        client_kwargs: dict[str, Any] = {
            "api_key": self.api_key,
            "base_url": self.base_url or None,
            "timeout": self.timeout_seconds or None,
        }
        if self.default_headers:
            client_kwargs["default_headers"] = dict(self.default_headers)
        if self.client_factory is not None:
            return self.client_factory(**client_kwargs)
        from openai import OpenAI

        return OpenAI(**client_kwargs)


_CODEX_PATCH_BASE_URL = "https://chatgpt.com/backend-api/codex"


@dataclass(slots=True)
class OpenAICodexPatchProvider:
    """Codex subscription-auth PatchProposal provider, behind explicit live gates."""

    model: str
    access_token: str = field(repr=False)
    base_url: str = _CODEX_PATCH_BASE_URL
    timeout_seconds: float = 0
    client_factory: Callable[..., Any] | None = field(default=None, repr=False)
    last_usage: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def propose_patch(self, request: PatchProposalRequest) -> str:
        client = self._client()
        event_stream = client.responses.create(
            model=self.model,
            instructions="You are Hermes' live PatchProposal adapter. Return only PatchProposal JSON.",
            input=_codex_patch_input(request),
            store=False,
            stream=True,
            timeout=self.timeout_seconds or None,
        )
        try:
            response = _consume_codex_patch_stream(event_stream, model=self.model)
        finally:
            close_fn = getattr(event_stream, "close", None)
            if callable(close_fn):
                close_fn()
        usage = _extract_openai_usage(response)
        self.last_usage = {
            **usage,
            "estimated_cost_usd": 0,
        }
        return _extract_openai_response_text(response)

    def _client(self) -> Any:
        headers = _codex_headers(self.access_token)
        if self.client_factory is not None:
            return self.client_factory(
                api_key=self.access_token,
                base_url=self.base_url,
                timeout=self.timeout_seconds or None,
                default_headers=headers,
            )
        from openai import OpenAI

        return OpenAI(
            api_key=self.access_token,
            base_url=self.base_url,
            timeout=self.timeout_seconds or None,
            default_headers=headers,
        )


def resolve_live_patch_provider(
    *,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    credential_loader: Callable[[], Mapping[str, Any]] | None = None,
    injected_credential_sources: Mapping[str, Callable[[], Mapping[str, Any]]] | None = None,
    fake_provider_response: str = "{}",
    fake_registry: Mapping[str, LivePatchProvider] | None = None,
    codex_credential_resolver: Callable[[], Mapping[str, Any]] | None = None,
) -> LivePatchProviderResolution:
    """Resolve a live provider path behind a two-gate boundary.

    Credential access is intentionally delayed until after both gates pass:
    live mode must be enabled and an allowed provider must be explicitly
    configured. Unknown provider names are refused before any credential
    loader is invoked.
    """

    if not is_live_patch_adapter_enabled(env=env, config=config):
        return _provider_resolution(
            enabled=False,
            provider_configured=False,
            provider_name="",
            refused_reason="live_gate_disabled",
        )

    provider_config = _live_patch_provider_config(config)
    provider_name = str(provider_config.get("provider", "")).strip().lower()
    timeout_seconds = _nonnegative_float(provider_config.get("timeout_seconds", 0))
    retry_budget = _nonnegative_int(provider_config.get("retry_budget", 0))
    if not provider_name:
        return _provider_resolution(
            enabled=True,
            provider_configured=False,
            provider_name="",
            refused_reason="provider_not_configured",
            provider_timeout_seconds=timeout_seconds,
            provider_retry_budget=retry_budget,
        )

    known_provider_names = {"fake", "openai", "openai-codex"}
    if provider_name not in known_provider_names:
        return _provider_resolution(
            enabled=True,
            provider_configured=True,
            provider_name=provider_name,
            refused_reason=f"unknown_provider:{provider_name}",
            provider_timeout_seconds=timeout_seconds,
            provider_retry_budget=retry_budget,
        )

    if provider_name == "openai-codex":
        credential_source_name = "codex-oauth"
        codex_loader = codex_credential_resolver or _resolve_codex_runtime_credentials
        try:
            credentials = codex_loader()
        except Exception as exc:
            return _provider_resolution(
                enabled=True,
                provider_configured=True,
                provider_name=provider_name,
                refused_reason=f"credential_source_failed:{type(exc).__name__}",
                provider_timeout_seconds=timeout_seconds,
                provider_retry_budget=retry_budget,
                credential_source_name=credential_source_name,
                credential_accessed=True,
            )
        source = str(credentials.get("source", "") or "").strip()
        if source:
            credential_source_name = f"codex-oauth:{source}"
    else:
        credential_source_name, credential_callable = _resolve_credential_source(
            provider_config=provider_config,
            env=env,
            credential_loader=credential_loader,
            injected_credential_sources=injected_credential_sources,
        )
        if credential_callable is None:
            return _provider_resolution(
                enabled=True,
                provider_configured=True,
                provider_name=provider_name,
                refused_reason="credential_source_not_configured" if not credential_source_name else credential_source_name,
                provider_timeout_seconds=timeout_seconds,
                provider_retry_budget=retry_budget,
            )

        try:
            credentials = credential_callable()
        except Exception as exc:
            return _provider_resolution(
                enabled=True,
                provider_configured=True,
                provider_name=provider_name,
                refused_reason=f"credential_source_failed:{type(exc).__name__}",
                provider_timeout_seconds=timeout_seconds,
                provider_retry_budget=retry_budget,
                credential_source_name=credential_source_name,
                credential_accessed=True,
            )
    provider, provider_refusal = _build_live_provider(
        provider_name=provider_name,
        provider_config=provider_config,
        credentials=credentials,
        timeout_seconds=timeout_seconds,
        fake_provider_response=fake_provider_response,
        fake_registry=fake_registry,
    )
    if provider is None:
        return _provider_resolution(
            enabled=True,
            provider_configured=True,
            provider_name=provider_name,
            refused_reason=provider_refusal,
            provider_timeout_seconds=timeout_seconds,
            provider_retry_budget=retry_budget,
            credential_source_name=credential_source_name,
            credential_accessed=True,
        )
    credential_accessed = True
    telemetry = ProviderInvocationTelemetry(
        provider_name=provider_name,
        provider_model=_provider_model(provider),
        credential_source_name=credential_source_name,
        credential_accessed=True,
        timeout_seconds=timeout_seconds,
        retry_budget=retry_budget,
    )
    callable_ = _bounded_provider_callable(provider, telemetry=telemetry)
    return LivePatchProviderResolution(
        enabled=True,
        provider_configured=True,
        provider_name=provider_name,
        provider=provider,
        callable=callable_,
        refused_reason="" if callable_ is not None else "live_gate_disabled",
        credential_accessed=credential_accessed,
        provider_timeout_seconds=timeout_seconds,
        provider_retry_budget=retry_budget,
        credential_source_name=credential_source_name,
        telemetry=telemetry,
    )


def _provider_resolution(
    *,
    enabled: bool,
    provider_configured: bool,
    provider_name: str,
    refused_reason: str,
    provider_timeout_seconds: float = 0,
    provider_retry_budget: int = 0,
    credential_source_name: str = "",
    credential_accessed: bool = False,
) -> LivePatchProviderResolution:
    telemetry = ProviderInvocationTelemetry(
        provider_name=provider_name,
        credential_source_name=credential_source_name,
        credential_accessed=credential_accessed,
        timeout_seconds=provider_timeout_seconds,
        retry_budget=provider_retry_budget,
    )
    return LivePatchProviderResolution(
        enabled=enabled,
        provider_configured=provider_configured,
        provider_name=provider_name,
        provider=None,
        callable=None,
        refused_reason=refused_reason,
        credential_accessed=credential_accessed,
        provider_timeout_seconds=provider_timeout_seconds,
        provider_retry_budget=provider_retry_budget,
        credential_source_name=credential_source_name,
        telemetry=telemetry,
    )


def _build_live_provider(
    *,
    provider_name: str,
    provider_config: Mapping[str, Any],
    credentials: Mapping[str, Any],
    timeout_seconds: float,
    fake_provider_response: str,
    fake_registry: Mapping[str, LivePatchProvider] | None,
) -> tuple[LivePatchProvider | None, str]:
    if provider_name == "fake":
        if fake_registry and "fake" in fake_registry:
            return fake_registry["fake"], ""
        return FakePatchProvider(fake_provider_response), ""
    if provider_name == "openai":
        api_key = _credential_api_key(credentials, provider_config=provider_config, default_env_var="OPENAI_API_KEY")
        if not api_key:
            return None, "credential_missing:api_key"
        model = str(provider_config.get("model", "")).strip()
        if not model:
            return None, "provider_model_not_configured"
        provider = OpenAIResponsesPatchProvider(
            model=model,
            api_key=api_key,
            base_url=_optional_string(provider_config.get("base_url")),
            timeout_seconds=timeout_seconds,
            max_output_tokens=_positive_int(provider_config.get("max_output_tokens", 4096), default=4096),
            prompt_token_cost_per_1m=_nonnegative_float(provider_config.get("prompt_token_cost_per_1m", 0)),
            completion_token_cost_per_1m=_nonnegative_float(provider_config.get("completion_token_cost_per_1m", 0)),
        )
        return provider, ""
    if provider_name == "openai-codex":
        access_token = _credential_api_key(credentials, provider_config=provider_config, default_env_var="CODEX_ACCESS_TOKEN")
        if not access_token:
            return None, "credential_missing:codex_oauth_token"
        model = str(provider_config.get("model", "")).strip()
        if not model:
            return None, "provider_model_not_configured"
        provider = OpenAICodexPatchProvider(
            model=model,
            access_token=access_token,
            base_url=_optional_string(provider_config.get("base_url"))
            or _optional_string(credentials.get("base_url"))
            or _CODEX_PATCH_BASE_URL,
            timeout_seconds=timeout_seconds,
        )
        return provider, ""
    return None, f"unknown_provider:{provider_name}"


def _provider_model(provider: LivePatchProvider) -> str:
    model = getattr(provider, "model", "")
    return model if isinstance(model, str) else ""


def _credential_api_key(
    credentials: Mapping[str, Any],
    *,
    provider_config: Mapping[str, Any],
    default_env_var: str,
) -> str:
    configured_field = str(provider_config.get("api_key_field", "")).strip()
    candidate_fields = [
        configured_field,
        "api_key",
        default_env_var,
        "OPENAI_API_KEY",
        "token",
        "provider_api_key",
    ]
    for field_name in candidate_fields:
        if not field_name:
            continue
        value = credentials.get(field_name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resolve_codex_runtime_credentials() -> Mapping[str, Any]:
    from hermes_cli.auth import resolve_codex_runtime_credentials

    return resolve_codex_runtime_credentials()


def _codex_headers(access_token: str) -> Mapping[str, str]:
    from agent.auxiliary_client import _codex_cloudflare_headers

    return _codex_cloudflare_headers(access_token)


def _positive_int(value: Any, *, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _live_patch_provider_config(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not config:
        return {}
    autonomy_config = config.get("autonomy")
    if isinstance(autonomy_config, Mapping):
        nested = autonomy_config.get("live_patch_adapter")
        if isinstance(nested, Mapping):
            return nested
        legacy_name = autonomy_config.get("live_patch_provider") or autonomy_config.get("live_patch_provider_name")
        if legacy_name:
            return {"provider": legacy_name}
        return {}
    nested = config.get("live_patch_adapter")
    if isinstance(nested, Mapping):
        return nested
    legacy_name = config.get("live_patch_provider") or config.get("live_patch_provider_name")
    if legacy_name:
        return {"provider": legacy_name}
    return {}


def _nonnegative_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(parsed, 0)


def _resolve_credential_source(
    *,
    provider_config: Mapping[str, Any],
    env: Mapping[str, str] | None,
    credential_loader: Callable[[], Mapping[str, Any]] | None,
    injected_credential_sources: Mapping[str, Callable[[], Mapping[str, Any]]] | None,
) -> tuple[str, Callable[[], Mapping[str, Any]] | None]:
    credential_source = provider_config.get("credential_source")
    if credential_source is None:
        return "", None
    if not isinstance(credential_source, Mapping):
        return "credential_source_invalid", None
    source_type = str(credential_source.get("type", "")).strip().lower()
    if source_type == "env":
        env_var = str(credential_source.get("env_var", "")).strip()
        if not env_var:
            return "credential_source_invalid", None
        effective_env = os.environ if env is None else env

        def load_env_credential() -> Mapping[str, Any]:
            return {env_var: effective_env.get(env_var, "")}

        return f"env:{env_var}", load_env_credential
    if source_type == "injected":
        name = str(credential_source.get("name", "")).strip()
        if not name:
            return "credential_source_invalid", None
        source = (injected_credential_sources or {}).get(name)
        if source is None and name == "legacy":
            source = credential_loader
        if source is None:
            return f"credential_source_unavailable:{name}", None
        return f"injected:{name}", source
    return "credential_source_invalid", None


def _bounded_provider_callable(provider: LivePatchProvider, *, telemetry: ProviderInvocationTelemetry) -> ModelCallable:
    def call(request: PatchProposalRequest) -> str:
        attempts_allowed = telemetry.retry_budget + 1
        last_error = ""
        for attempt in range(attempts_allowed):
            started = time.monotonic()
            try:
                response = provider.propose_patch(request)
            except Exception as exc:  # fake-provider boundary: convert to parseable failure text
                telemetry.latency_ms += int((time.monotonic() - started) * 1000)
                last_error = f"{type(exc).__name__}: {exc}"
                if _is_retryable_provider_exception(exc) and attempt < attempts_allowed - 1:
                    telemetry.retry_count += 1
                    continue
                return _provider_failure_response(last_error)
            elapsed = time.monotonic() - started
            telemetry.latency_ms += int(elapsed * 1000)
            if telemetry.timeout_seconds and elapsed > telemetry.timeout_seconds:
                last_error = "provider invocation timed out"
                if attempt < attempts_allowed - 1:
                    telemetry.retry_count += 1
                    continue
                return _provider_failure_response(last_error)
            _copy_provider_usage(provider, telemetry)
            return response
        return _provider_failure_response(last_error or "provider invocation failed")

    setattr(call, "_hermes_provider_telemetry", telemetry)
    return call


def _is_retryable_provider_exception(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    name = type(exc).__name__.lower()
    retryable_fragments = (
        "timeout",
        "connection",
        "rate",
        "temporary",
        "server",
        "serviceunavailable",
        "internalserver",
    )
    return any(fragment in name for fragment in retryable_fragments)


def _copy_provider_usage(provider: LivePatchProvider, telemetry: ProviderInvocationTelemetry) -> None:
    usage = getattr(provider, "last_usage", None)
    if not isinstance(usage, Mapping):
        return
    telemetry.prompt_tokens = _nonnegative_int(usage.get("prompt_tokens", 0))
    telemetry.completion_tokens = _nonnegative_int(usage.get("completion_tokens", 0))
    telemetry.total_tokens = _nonnegative_int(usage.get("total_tokens", 0))
    telemetry.estimated_cost_usd = _nonnegative_float(usage.get("estimated_cost_usd", 0))


def _provider_failure_response(reason: str) -> str:
    return json.dumps(
        {
            "error": "provider invocation failed after retry budget exhausted",
            "reason": reason,
        },
        sort_keys=True,
    )


def _openai_patch_prompt(request: PatchProposalRequest) -> str:
    return "\n\n".join(
        [
            "You are Hermes' live PatchProposal adapter.",
            "Return exactly one JSON object matching the json_schema_contract. Do not include markdown or prose.",
            json.dumps(request.prompt_packet.to_dict(), sort_keys=True, separators=(",", ":")),
        ]
    )


def _codex_patch_input(request: PatchProposalRequest) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": json.dumps(request.prompt_packet.to_dict(), sort_keys=True, separators=(",", ":")),
                }
            ],
        }
    ]


def _consume_codex_patch_stream(event_stream: Any, *, model: str) -> Any:
    from agent.codex_runtime import _consume_codex_event_stream

    return _consume_codex_event_stream(event_stream, model=model)


def _extract_openai_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text
    if isinstance(response, Mapping):
        output_text = response.get("output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text
        payload = response
    elif hasattr(response, "model_dump"):
        payload = response.model_dump()
    else:
        return str(response)
    extracted: list[str] = []
    output_items = payload.get("output", []) if isinstance(payload, Mapping) else []
    for item in output_items:
        if not isinstance(item, Mapping):
            continue
        for content in item.get("content", []):
            if not isinstance(content, Mapping):
                continue
            text = content.get("text")
            if isinstance(text, str):
                extracted.append(text)
    return "".join(extracted) if extracted else str(response)


def _extract_openai_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, Mapping):
        usage = response.get("usage")
    if usage is None and hasattr(response, "model_dump"):
        usage = response.model_dump().get("usage")
    prompt_tokens = _usage_int(usage, "input_tokens", "prompt_tokens")
    completion_tokens = _usage_int(usage, "output_tokens", "completion_tokens")
    total_tokens = _usage_int(usage, "total_tokens")
    if total_tokens == 0:
        total_tokens = prompt_tokens + completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _usage_int(usage: Any, *names: str) -> int:
    for name in names:
        value = usage.get(name) if isinstance(usage, Mapping) else getattr(usage, name, None)
        parsed = _nonnegative_int(value)
        if parsed:
            return parsed
    return 0


def _estimate_provider_cost_usd(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    prompt_token_cost_per_1m: float,
    completion_token_cost_per_1m: float,
) -> float:
    return round(
        (prompt_tokens / 1_000_000 * prompt_token_cost_per_1m)
        + (completion_tokens / 1_000_000 * completion_token_cost_per_1m),
        8,
    )


def _nonnegative_float(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0
    return max(parsed, 0)


def build_patch_proposal_prompt_packet(
    *,
    objective: str,
    pytest_failure_output: str,
    file_snippets: Mapping[str, str],
    acceptance_test: str,
    pytest_output_limit: int = MAX_PATCH_PROMPT_PYTEST_OUTPUT_CHARS,
    snippet_limit: int = MAX_PATCH_PROMPT_SNIPPET_CHARS,
) -> PatchPromptPacket:
    """Build the sanitized prompt packet future live patch providers must use."""

    redaction_count = 0
    sanitized_objective, count = _redact_secret_text(objective)
    redaction_count += count
    sanitized_acceptance_test, count = _redact_secret_text(acceptance_test)
    redaction_count += count
    sanitized_pytest, count = _redact_secret_text(pytest_failure_output)
    redaction_count += count
    bounded_pytest = _truncate_text(sanitized_pytest, pytest_output_limit)

    sanitized_snippets: dict[str, str] = {}
    omitted_paths: list[str] = []
    for path, content in sorted(file_snippets.items()):
        if _is_secret_looking_path(path):
            omitted_paths.append(path)
            continue
        sanitized_content, count = _redact_secret_text(content)
        redaction_count += count
        sanitized_snippets[path] = _truncate_text(sanitized_content, snippet_limit)

    snippet_hashes = {path: _hash_text(text) for path, text in sanitized_snippets.items()}
    snippet_paths = sorted(sanitized_snippets)
    pytest_output_hash = _hash_text(bounded_pytest)
    prompt_body = {
        "prompt_template_version": PATCH_PROMPT_TEMPLATE_VERSION,
        "objective": sanitized_objective,
        "acceptance_test": sanitized_acceptance_test,
        "pytest_failure_summary": bounded_pytest,
        "file_snippets": sanitized_snippets,
        "json_schema_contract": _patch_proposal_json_schema_contract(),
        "safety_instructions": list(_patch_prompt_safety_instructions()),
        "snippet_paths": snippet_paths,
    }
    request_fingerprint = {
        "prompt_template_version": PATCH_PROMPT_TEMPLATE_VERSION,
        "objective": sanitized_objective,
        "acceptance_test": sanitized_acceptance_test,
        "pytest_output_hash": pytest_output_hash,
        "snippet_hashes": snippet_hashes,
        "omitted_paths": omitted_paths,
    }
    metadata = PatchPromptMetadata(
        prompt_template_version=PATCH_PROMPT_TEMPLATE_VERSION,
        prompt_hash=_hash_json(prompt_body),
        request_hash=_hash_json(request_fingerprint),
        snippet_paths=snippet_paths,
        snippet_hashes=snippet_hashes,
        pytest_output_hash=pytest_output_hash,
        redaction_count=redaction_count,
        omitted_paths=omitted_paths,
    )
    return PatchPromptPacket(
        prompt_template_version=PATCH_PROMPT_TEMPLATE_VERSION,
        objective=sanitized_objective,
        acceptance_test=sanitized_acceptance_test,
        pytest_failure_summary=bounded_pytest,
        file_snippets=sanitized_snippets,
        json_schema_contract=_patch_proposal_json_schema_contract(),
        safety_instructions=_patch_prompt_safety_instructions(),
        snippet_paths=snippet_paths,
        metadata=metadata,
    )


_SECRET_PATH_RE = re.compile(
    r"(^|/)(\.env($|\.)|id_rsa$|id_dsa$|id_ed25519$|credentials?\b|secrets?\b|tokens?\b|passwords?\b)"
    r"|\.(pem|key|p12|pfx)$",
    re.IGNORECASE,
)
_SECRET_TEXT_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)(\b(?:[a-z0-9_]*api[_-]?key|[a-z0-9_]*token|[a-z0-9_]*password|passwd|secret)\b\s*[:=]\s*)(['\"]?)[^'\"\s]+\2"),
)


def _patch_prompt_safety_instructions() -> tuple[str, ...]:
    return (
        "Return only PatchProposal JSON, no prose, markdown, comments, or code fences.",
        "Do not propose file writes outside the provided snippet paths.",
        "The acceptance_test field must exactly match the provided acceptance_test.",
        "Use a single-file proposal unless allow_multi_file_edits is explicitly enabled by the caller.",
    )


def _patch_proposal_json_schema_contract() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(_REQUIRED_FIELDS),
        "properties": {field_name: {"type": "string"} for field_name in _REQUIRED_FIELDS},
    }


def _is_secret_looking_path(path: str) -> bool:
    normalized = path.replace("\\", "/").strip().lower()
    return bool(_SECRET_PATH_RE.search(normalized))


def _redact_secret_text(text: str) -> tuple[str, int]:
    redacted = text
    redaction_count = 0
    for pattern in _SECRET_TEXT_PATTERNS:
        redacted, count = pattern.subn(_secret_replacement, redacted)
        redaction_count += count
    return redacted, redaction_count


def _secret_replacement(match: re.Match[str]) -> str:
    if match.lastindex:
        prefix = match.group(1) or ""
        quote = match.group(2) if match.lastindex and match.lastindex >= 2 else ""
        return f"{prefix}{quote}[REDACTED]{quote}"
    return "[REDACTED]"


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + _TRUNCATION_MARKER


_REQUIRED_FIELDS = (
    "target_path",
    "old_text",
    "new_text",
    "rationale",
    "rollback_hint",
    "acceptance_test",
)
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(?P<body>.*)\n```$", re.DOTALL | re.IGNORECASE)


def propose_patch_plan_with_model(
    *,
    objective: str,
    pytest_failure_output: str,
    file_snippets: Mapping[str, str],
    acceptance_test: str,
    model_callable: ModelCallable,
    repo_root: str | Path,
    max_schema_repair_attempts: int = 0,
    allow_multi_file_edits: bool = False,
    retain_raw_response: bool = False,
    allowed_target_paths: set[str] | None = None,
) -> LlmPatchProposalResult:
    """Ask a model callable for PatchProposal JSON and dry-run validate it.

    This adapter is deliberately incapable of applying patches. Its only side
    effect is invoking the provided callable. Repository mutation remains owned
    by the existing disposable-branch apply path after a caller separately
    decides to use the validated plan.
    """

    prompt_packet = build_patch_proposal_prompt_packet(
        objective=objective,
        pytest_failure_output=pytest_failure_output,
        file_snippets=file_snippets,
        acceptance_test=acceptance_test,
    )
    prompt_metadata = prompt_packet.metadata
    request = PatchProposalRequest(
        objective=prompt_packet.objective,
        pytest_failure_output=prompt_packet.pytest_failure_summary,
        file_snippets=prompt_packet.file_snippets,
        acceptance_test=prompt_packet.acceptance_test,
        prompt_packet=prompt_packet,
        prompt_metadata=prompt_metadata,
    )
    request_hash = prompt_metadata.request_hash
    snippet_paths = prompt_metadata.snippet_paths
    provider_telemetry = getattr(model_callable, "_hermes_provider_telemetry", ProviderInvocationTelemetry())

    raw_response = ""
    parse_reasons: list[str] = []
    proposals: list[PatchProposal] = []
    attempt_index = 0
    attempts_allowed = max_schema_repair_attempts + 1
    for attempt_index in range(attempts_allowed):
        raw_response = model_callable(request)
        proposals, parse_reasons, retryable = _parse_patch_proposals_json(raw_response)
        if proposals:
            break
        if not retryable or attempt_index == attempts_allowed - 1:
            metadata = PatchProposalMetadata(
                response_hash=_hash_text(raw_response),
                request_hash=request_hash,
                snippet_paths=snippet_paths,
                attempt_count=attempt_index + 1,
                schema_repair_attempts=attempt_index,
                prompt_template_version=prompt_metadata.prompt_template_version,
                prompt_hash=prompt_metadata.prompt_hash,
                snippet_hashes=prompt_metadata.snippet_hashes,
                pytest_output_hash=prompt_metadata.pytest_output_hash,
                redaction_count=prompt_metadata.redaction_count,
                omitted_paths=prompt_metadata.omitted_paths,
                provider_name=provider_telemetry.provider_name,
                credential_source_name=provider_telemetry.credential_source_name,
                credential_accessed=provider_telemetry.credential_accessed,
                timeout_seconds=provider_telemetry.timeout_seconds,
                retry_budget=provider_telemetry.retry_budget,
                retry_count=provider_telemetry.retry_count,
                latency_ms=provider_telemetry.latency_ms,
                provider_model=provider_telemetry.provider_model,
                prompt_tokens=provider_telemetry.prompt_tokens,
                completion_tokens=provider_telemetry.completion_tokens,
                total_tokens=provider_telemetry.total_tokens,
                estimated_cost_usd=provider_telemetry.estimated_cost_usd,
                raw_response_retained=retain_raw_response,
                validation_reasons=parse_reasons,
            )
            return LlmPatchProposalResult(
                parse_success=False,
                dry_run_accepted=False,
                validation_reasons=parse_reasons,
                filesystem_modified=False,
                plan=None,
                dry_run_result=None,
                raw_model_response=_retained_raw_response(raw_response, retain=retain_raw_response),
                proposal_count=0,
                metadata=metadata,
            )

    policy_reasons = _policy_validation_reasons(
        proposals,
        requested_acceptance_test=acceptance_test,
        allow_multi_file_edits=allow_multi_file_edits,
        allowed_target_paths=allowed_target_paths,
    )
    plan = RepositoryActionPlan(objective=objective, proposals=proposals)
    dry_run = plan.dry_run(repo_root=repo_root)
    dry_run_reasons = [reason for validation in dry_run.validations for reason in validation.reasons]
    validation_reasons = [*policy_reasons, *dry_run_reasons]
    accepted = dry_run.accepted and not policy_reasons
    metadata = PatchProposalMetadata(
        response_hash=_hash_text(raw_response),
        request_hash=request_hash,
        snippet_paths=snippet_paths,
        attempt_count=attempt_index + 1,
        schema_repair_attempts=attempt_index,
        prompt_template_version=prompt_metadata.prompt_template_version,
        prompt_hash=prompt_metadata.prompt_hash,
        snippet_hashes=prompt_metadata.snippet_hashes,
        pytest_output_hash=prompt_metadata.pytest_output_hash,
        redaction_count=prompt_metadata.redaction_count,
        omitted_paths=prompt_metadata.omitted_paths,
        provider_name=provider_telemetry.provider_name,
        credential_source_name=provider_telemetry.credential_source_name,
        credential_accessed=provider_telemetry.credential_accessed,
        timeout_seconds=provider_telemetry.timeout_seconds,
        retry_budget=provider_telemetry.retry_budget,
        retry_count=provider_telemetry.retry_count,
        latency_ms=provider_telemetry.latency_ms,
        provider_model=provider_telemetry.provider_model,
        prompt_tokens=provider_telemetry.prompt_tokens,
        completion_tokens=provider_telemetry.completion_tokens,
        total_tokens=provider_telemetry.total_tokens,
        estimated_cost_usd=provider_telemetry.estimated_cost_usd,
        raw_response_retained=retain_raw_response,
        validation_reasons=validation_reasons,
    )
    return LlmPatchProposalResult(
        parse_success=True,
        dry_run_accepted=accepted,
        validation_reasons=validation_reasons,
        filesystem_modified=dry_run.filesystem_modified,
        plan=plan,
        dry_run_result=dry_run,
        raw_model_response=_retained_raw_response(raw_response, retain=retain_raw_response),
        proposal_count=dry_run.proposal_count,
        metadata=metadata,
    )


def _retained_raw_response(raw_response: str, *, retain: bool) -> str:
    if not retain:
        return ""
    redacted, _ = _redact_secret_text(raw_response)
    return redacted


def _parse_patch_proposals_json(raw_response: str) -> tuple[list[PatchProposal], list[str], bool]:
    normalized, normalization_reasons, retryable = _normalize_json_response(raw_response)
    if normalized is None:
        return [], normalization_reasons, retryable
    try:
        payload = json.loads(normalized)
    except json.JSONDecodeError as exc:
        return [], [f"model response is not valid JSON: {exc.msg}"], True

    if isinstance(payload, dict) and "error" in payload:
        error = str(payload.get("error", "provider invocation failed"))
        reasons = [error]
        reason = str(payload.get("reason", "") or "")
        if reason:
            redacted_reason, _ = _redact_secret_text(reason)
            reasons.append(f"provider failure reason: {redacted_reason}")
        return [], reasons, False

    payloads: list[Any]
    if isinstance(payload, dict) and "proposals" in payload:
        proposals_payload = payload["proposals"]
        if not isinstance(proposals_payload, list):
            return [], ["proposals must be a list"], True
        payloads = proposals_payload
    elif isinstance(payload, list):
        payloads = payload
    else:
        payloads = [payload]

    proposals: list[PatchProposal] = []
    reasons: list[str] = []
    for index, item in enumerate(payloads):
        proposal, item_reasons = _patch_proposal_from_payload(item)
        if proposal is None:
            reasons.extend(f"proposal[{index}]: {reason}" for reason in item_reasons)
        else:
            proposals.append(proposal)
    if reasons:
        return [], reasons, True
    return proposals, [], False


def _normalize_json_response(raw_response: str) -> tuple[str | None, list[str], bool]:
    stripped = raw_response.strip()
    if not stripped:
        return None, ["model response is empty"], True
    fence_count = stripped.count("```")
    if fence_count > 2:
        return None, ["model response contains multiple JSON fences"], False
    fenced = _JSON_FENCE_RE.fullmatch(stripped)
    if fenced:
        return fenced.group("body").strip(), [], True
    if "```" in stripped and not (stripped.startswith("```") and stripped.endswith("```")):
        return None, ["model response contains non-JSON text outside a JSON fence"], False
    if stripped.startswith("```") or stripped.endswith("```"):
        return None, ["model response has an invalid JSON fence"], False
    if stripped[:1] in {"{", "["}:
        return stripped, [], True
    return None, ["model response contains non-JSON text outside a JSON fence"], False


def _patch_proposal_from_payload(payload: Any) -> tuple[PatchProposal | None, list[str]]:
    if not isinstance(payload, dict):
        return None, ["model response JSON must be an object"]

    reasons: list[str] = []
    values: dict[str, str] = {}
    for field_name in _REQUIRED_FIELDS:
        value: Any = payload.get(field_name)
        if field_name not in payload:
            reasons.append(f"{field_name} is required")
            continue
        if not isinstance(value, str):
            reasons.append(f"{field_name} must be a string")
            continue
        values[field_name] = value

    if reasons:
        return None, reasons

    return PatchProposal(
        target_path=values["target_path"],
        old_text=values["old_text"],
        new_text=values["new_text"],
        rationale=values["rationale"],
        rollback_hint=values["rollback_hint"],
        acceptance_test=values["acceptance_test"],
    ), []


def _policy_validation_reasons(
    proposals: list[PatchProposal],
    *,
    requested_acceptance_test: str,
    allow_multi_file_edits: bool,
    allowed_target_paths: set[str] | None = None,
) -> list[str]:
    reasons: list[str] = []
    if len(proposals) > 1 and not allow_multi_file_edits:
        reasons.append("multi-file proposals require allow_multi_file_edits=True")
    if allowed_target_paths is not None:
        normalized_allowed = {str(Path(path).as_posix()) for path in allowed_target_paths}
        for proposal in proposals:
            if Path(proposal.target_path).as_posix() not in normalized_allowed:
                reasons.append("target_path must be one of requested file_snippets")
                break
    for proposal in proposals:
        if proposal.acceptance_test != requested_acceptance_test:
            reasons.append("acceptance_test must exactly match requested acceptance_test")
            break
    return reasons


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hash_json(payload: Mapping[str, Any]) -> str:
    return _hash_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
