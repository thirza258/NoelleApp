"""Anthropic Claude API Provider Adapter (Messages API over HTTPS, no SDK).

Supports:
- LLM: chat and streaming chat (Server-Sent Events) on the current Claude models
- Vision: base64 image content blocks
- Embeddings, speech and image generation are not offered by Anthropic; those calls
  raise structured ``UNSUPPORTED_TASK`` errors.

Wire contract (API version ``2026-10-21``):
- headers ``x-api-key`` and ``anthropic-version``; the key never appears in a URL or a log;
- the system prompt is the top-level ``system`` field, never a ``system`` message;
- ``temperature``/``top_p``/``top_k`` are never sent (this API version rejects them);
- current models think adaptively by default: ``thinking`` blocks and deltas are skipped
  and only ``text`` blocks form the answer; thinking tokens are billed as output;
- on the models that support it, refused requests are retried server-side on the model
  Anthropic recommends (``fallbacks: "default"`` under the ``server-side-fallback`` beta).
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from typing import Any, Iterator, Mapping

import httpx

from noelle.providers import cloud_common as cc
from noelle.providers.base import (
    AIProvider,
    Modality,
    NodeRequest,
    NodeResponse,
    ProviderCapabilities,
    TelemetryRecord,
)
from noelle.providers.credentials import get_api_key
from noelle.providers.model_ids import direct_model_id, is_claude_model
from noelle.providers.pricing import known_cost
from noelle.providers.provider import AsyncProviderMixin, ProviderCapabilities as StrictCapabilities, ProviderError
from noelle.providers.resilience import CallHandle, ProviderHealth, Resilience, RetryPolicy

log = logging.getLogger("noelle.providers.anthropic")

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2026-10-21"
DEFAULT_MODEL = "claude-opus-5-5"
# Thinking models can take minutes on a long non-streamed answer; the official SDKs wait 10 min.
DEFAULT_TIMEOUT = httpx.Timeout(600.0, connect=10.0)
CHAT_MAX_TOKENS = 16_000
STREAM_MAX_TOKENS = 64_000

SUPPORTED_MODELS: tuple[str, ...] = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
)
# Models that accept server-side refusal fallbacks (Claude Haiku 5.5 rejects the parameter).
FALLBACK_MODELS = frozenset({"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
                             "claude-sonnet-5-5"})
FALLBACK_BETA = "server-side-fallback-2026-07-01"
EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh", "max"})

_TYPE_KINDS: dict[str, cc.ErrorKind] = {
    "invalid_request_error": cc.BAD_REQUEST,
    "authentication_error": cc.UNAUTHORIZED,
    "billing_error": cc.QUOTA_EXCEEDED,
    "permission_error": cc.FORBIDDEN,
    "not_found_error": cc.MODEL_NOT_FOUND,
    "request_too_large": cc.REQUEST_TOO_LARGE,
    "rate_limit_error": cc.RATE_LIMITED,
    "api_error": cc.CLOUD_ERROR,
    "overloaded_error": cc.OVERLOADED,
}
_STATUS_KINDS: dict[int, cc.ErrorKind] = {
    400: cc.BAD_REQUEST, 401: cc.UNAUTHORIZED, 402: cc.QUOTA_EXCEEDED, 403: cc.FORBIDDEN,
    404: cc.MODEL_NOT_FOUND, 413: cc.REQUEST_TOO_LARGE, 429: cc.RATE_LIMITED, 529: cc.OVERLOADED,
}


def anthropic_messages(messages: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-style chat messages (system already removed) to Messages API turns."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = "assistant" if str(message.get("role", "user")) == "assistant" else "user"
        blocks: list[dict[str, Any]] = []
        for part in cc.normalize_parts(message.get("content")):
            if part["type"] == "text":
                blocks.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image":
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": part["mime"],
                                                           "data": part["data"]}})
            else:
                blocks.append({"type": "image", "source": {"type": "url", "url": part["url"]}})
        if not blocks:
            continue
        content: Any = blocks[0]["text"] if len(blocks) == 1 and blocks[0]["type"] == "text" else blocks
        converted.append({"role": role, "content": content})
    return converted


class AnthropicProvider(AIProvider, AsyncProviderMixin):
    id: str = "anthropic"
    name: str = "Anthropic Claude API"
    is_local: bool = False
    display = "Anthropic"
    #: Workflow node parameters honoured (this API version rejects top_p, so it is never sent).
    node_parameter_support: dict[str, frozenset[str]] = {
        "llm": frozenset({"stream"}),
        "vision": frozenset(),
    }

    def __init__(self, api_key: str | None = None, base_url: str = ANTHROPIC_BASE_URL,
                 client: httpx.Client | None = None, *, default_model: str = DEFAULT_MODEL,
                 refusal_fallbacks: bool = True, local_only: cc.LocalOnlyCheck | None = None,
                 retry: RetryPolicy | None = None, health: ProviderHealth | None = None) -> None:
        self._explicit_key = api_key
        self.base_url = base_url.rstrip("/")
        self._client = client
        self.default_model = default_model
        self.refusal_fallbacks = refusal_fallbacks
        self._fallbacks_rejected = False
        self._local_only = local_only or cc.local_only_enabled
        self.last_metrics: dict[str, Any] = {}
        #: Retries / circuit breaker / cancellation (``health`` is shared when passed in).
        self.resilience = Resilience(self.id, self.display, policy=retry, health=health)

    @property
    def api_key(self) -> str | None:
        """The configured key, stripped; a blank key counts as missing."""
        key = (self._explicit_key or "").strip() or get_api_key("anthropic")
        return key.strip() if key and key.strip() else None

    # ------------------------------------------------------------ workflow layer
    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id=self.id,
            display_name=self.name,
            is_local=False,
            modalities={Modality.LLM.value, Modality.VISION.value},
            supported_models=list(SUPPORTED_MODELS),
            supports_streaming=True,
            supports_json_schema=False,
            max_context_window=1_000_000,
        )

    def estimate_cost(self, request: NodeRequest) -> float:
        """Predicted USD cost; 0.0 when the model has no published price (shown as unknown)."""
        model = self._safe_model(request.model)
        prompt_tokens = len((request.system_prompt + " " + request.prompt).split()) * 2
        max_tokens = request.max_tokens or 512
        return known_cost(model, input_tokens=prompt_tokens, output_tokens=max_tokens // 2) or 0.0

    def execute(self, request: NodeRequest) -> NodeResponse:
        requested = request.model or self.default_model
        if self._local_only():
            return self._error_response(requested, cc.local_only_error(provider_id=self.id, name=self.display,
                                                                       model=requested))
        key = self.api_key
        if not key:
            return NodeResponse(
                output="",
                telemetry=TelemetryRecord(latency_ms=0.0),
                provider_id=self.id,
                model_id=requested,
                is_error=True,
                error_message="Missing Anthropic API Key. Set it in Settings › AI Providers or via ANTHROPIC_API_KEY.",
            )
        modality = request.modality_str
        if modality not in (Modality.LLM.value, Modality.VISION.value):
            return NodeResponse(
                output="",
                telemetry=TelemetryRecord(latency_ms=0.0),
                provider_id=self.id,
                model_id=requested,
                is_error=True,
                error_message=f"Unsupported modality '{modality}' for Anthropic provider",
            )
        start = time.perf_counter()
        try:
            model = self._model_id(request.model)
            content: list[dict[str, Any]] = []
            if request.image_bytes or request.image_path:
                mime, data = cc.load_image(data=request.image_bytes, path=request.image_path)
                content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
            content.append({"type": "text", "text": request.prompt or ("Describe this image." if content else "")})
            messages = [{"role": "user", "content": content if len(content) > 1 else content[0]["text"]}]
            params = dict(request.extra or {})
            text, info = self._complete(key, model, messages, system=request.system_prompt,
                                        max_tokens=request.max_tokens or CHAT_MAX_TOKENS, params=params)
        except ProviderError as exc:
            return self._error_response(requested, exc, start)
        except Exception as exc:  # noqa: BLE001 - adapters report failures, they never raise from execute()
            log.warning("Anthropic execution failure: %s", cc.redact(exc, key))
            return self._error_response(requested, ProviderError("CLOUD_ERROR", cc.redact(exc, key),
                                                                 category="cloud", provider_id=self.id), start)
        latency_ms = (time.perf_counter() - start) * 1000.0
        tps = (info["output_tokens"] / (latency_ms / 1000.0)) if latency_ms > 0 else 0.0
        return NodeResponse(
            output=text,
            telemetry=TelemetryRecord(
                latency_ms=latency_ms,
                cost_usd=info["cost_usd"] or 0.0,
                input_tokens=info["input_tokens"],
                output_tokens=info["output_tokens"],
                tokens_per_second=tps,
            ),
            provider_id=self.id,
            model_id=info["model"],
            raw_payload={**info["raw"], "cost_usd": info["cost_usd"], "cost_known": info["cost_usd"] is not None,
                         "pricing": "published" if info["cost_usd"] is not None else "unknown"},
        )

    def _error_response(self, model: str, error: ProviderError, start: float | None = None) -> NodeResponse:
        latency = (time.perf_counter() - start) * 1000.0 if start is not None else 0.0
        return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=latency), provider_id=self.id,
                            model_id=model, is_error=True, error_message=error.info.message,
                            raw_payload={"error": error.to_dict()})

    # ------------------------------------------------------------- HTTP plumbing
    def _headers(self, key: str, *, beta: str | None = None) -> dict[str, str]:
        headers = {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
        if beta:
            headers["anthropic-beta"] = beta
        return headers

    def _client_ctx(self) -> Any:
        if self._client is not None:
            return contextlib.nullcontext(self._client)
        # Never follow redirects: httpx would forward the x-api-key header to the new host.
        return httpx.Client(timeout=DEFAULT_TIMEOUT, follow_redirects=False)

    def _guard(self, model: str | None = None) -> str:
        if self._local_only():
            raise cc.local_only_error(provider_id=self.id, name=self.display, model=model)
        return self._require_key()

    def _require_key(self) -> str:
        key = self.api_key
        if not key:
            raise ProviderError("MISSING_API_KEY", "Missing Anthropic API key.",
                                category="auth", recoverable=False,
                                suggested_actions=("configure_api_key",), provider_id=self.id)
        return key

    def _safe_model(self, model: str | None) -> str:
        try:
            return self._model_id(model)
        except ProviderError:
            return self.default_model

    def _model_id(self, model: str | None) -> str:
        """Direct Claude id for ``model``; refuses ids from another provider's catalogue."""
        if not model or not model.strip():
            return self.default_model
        if not is_claude_model(model):
            raise ProviderError("MODEL_NOT_FOUND", f"'{model}' is not a Claude model id.",
                                category="request", recoverable=False, suggested_actions=("change_model",),
                                provider_id=self.id, model_id=model)
        return direct_model_id(model) if "/" in model else model.strip().split("[", 1)[0]

    def _http_error(self, response: httpx.Response, model: str | None, key: str) -> cc.CloudProviderError:
        status = response.status_code
        error: dict[str, Any] = {}
        request_id = response.headers.get("request-id")
        try:
            payload = response.json()
            if isinstance(payload, Mapping):
                error = dict(payload.get("error") or {})
                request_id = payload.get("request_id") or request_id
        except ValueError:
            pass
        return self._error_from(status, error, response.headers.get("retry-after"), model, key,
                                request_id=request_id, fallback_text=response.text)

    def _error_from(self, status: int | None, error: Mapping[str, Any], retry_after_header: str | None,
                    model: str | None, key: str, *, request_id: str | None = None,
                    fallback_text: str = "") -> cc.CloudProviderError:
        error_type = str(error.get("type") or "")
        kind = _TYPE_KINDS.get(error_type) or (_STATUS_KINDS.get(status) if status is not None else None)
        if kind is None:
            kind = cc.CLOUD_ERROR if status is None or status >= 500 else cc.BAD_REQUEST
        details = error.get("details") if isinstance(error.get("details"), Mapping) else {}
        retry_after = cc.parse_retry_after(retry_after_header)
        if kind is cc.RATE_LIMITED and details.get("error_code") == "enforced_spend_limit_reached":
            kind = cc.QUOTA_EXCEEDED  # monthly spend cap: retrying cannot succeed until access resumes
            retry_after = None
        detail = str(error.get("message") or fallback_text or "")
        if request_id:
            detail = f"{detail} (request {request_id})" if detail else f"request {request_id}"
        return cc.make_error(kind, provider_id=self.id, name=self.display, status=status, model=model,
                             detail=detail, secrets=(key,), retry_after=retry_after)

    def _beta_rejected(self, response: httpx.Response, body: Mapping[str, Any]) -> bool:
        """A 400 caused by the optional fallback beta (not enabled for this organisation)."""
        if response.status_code != 400 or "fallbacks" not in body:
            return False
        text = response.text.lower()
        return "anthropic-beta" in text or "fallbacks" in text

    def _prepare(self, key: str, body: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
        if self.refusal_fallbacks and not self._fallbacks_rejected and body.get("model") in FALLBACK_MODELS:
            return self._headers(key, beta=FALLBACK_BETA), {**body, "fallbacks": "default"}
        return self._headers(key), body

    def _post_messages(self, key: str, body: dict[str, Any]) -> dict[str, Any]:
        """``POST /messages`` with retries (transient failures only) and the circuit breaker."""
        model = str(body.get("model"))

        def attempt(handle: CallHandle) -> dict[str, Any]:
            headers, payload = self._prepare(key, body)
            for beta_attempt in (1, 2):  # the second one only drops a refused optional beta
                try:
                    with self._client_ctx() as client:
                        response = client.post(f"{self.base_url}/messages", headers=headers, json=payload,
                                               extensions=handle.extensions())
                except httpx.TransportError as exc:
                    raise cc.transport_error(exc, provider_id=self.id, name=self.display, model=model,
                                             secrets=(key,)) from exc
                if response.status_code >= 400:
                    if beta_attempt == 1 and self._beta_rejected(response, payload):
                        log.info("Anthropic refused the fallback beta; continuing without server-side fallbacks")
                        self._fallbacks_rejected = True
                        headers, payload = self._headers(key), body
                        continue
                    raise self._http_error(response, model, key)
                try:
                    data = response.json()
                except ValueError as exc:
                    raise cc.make_error(cc.CLOUD_ERROR, provider_id=self.id, name=self.display,
                                        status=response.status_code, model=model,
                                        detail="the response was not JSON") from exc
                return data if isinstance(data, dict) else {}
            raise AssertionError("unreachable")  # pragma: no cover

        return self.resilience.call(attempt, key=key)

    def _body(self, model: str, messages: list[dict[str, Any]], *, system: str, max_tokens: int,
              params: Mapping[str, Any], stream: bool = False) -> dict[str, Any]:
        if not messages:
            raise ProviderError("BAD_REQUEST", "There is no user message to send to Anthropic.", category="request",
                                recoverable=False, provider_id=self.id, model_id=model)
        body: dict[str, Any] = {"model": model, "max_tokens": int(max_tokens), "messages": messages}
        if system:
            body["system"] = system
        effort = cc.option(params, "effort")
        if isinstance(effort, str) and effort in EFFORT_LEVELS:
            body["output_config"] = {"effort": effort}
        if stream:
            body["stream"] = True
        return body

    @staticmethod
    def _usage(usage: Mapping[str, Any]) -> dict[str, int]:
        """Anthropic usage fields are additive: input excludes cache reads and writes."""
        def number(value: Any) -> int:
            try:
                return max(int(value or 0), 0)
            except (TypeError, ValueError):
                return 0

        creation = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), Mapping) else {}
        write_1h = number(creation.get("ephemeral_1h_input_tokens"))
        write_total = number(usage.get("cache_creation_input_tokens"))
        return {"input": number(usage.get("input_tokens")), "output": number(usage.get("output_tokens")),
                "cache_read": number(usage.get("cache_read_input_tokens")),
                "cache_write": max(write_total - write_1h, 0), "cache_write_1h": write_1h}

    def _accounting(self, requested: str, served: str | None, usage: Mapping[str, Any],
                    stop_reason: str | None) -> dict[str, Any]:
        counts = self._usage(usage)
        model = served or requested
        cost = known_cost(model, input_tokens=counts["input"], output_tokens=counts["output"],
                          cache_read_tokens=counts["cache_read"], cache_write_tokens=counts["cache_write"],
                          cache_write_1h_tokens=counts["cache_write_1h"])
        prompt_total = counts["input"] + counts["cache_read"] + counts["cache_write"] + counts["cache_write_1h"]
        return {"model": model, "input_tokens": prompt_total, "output_tokens": counts["output"],
                "cache_read_tokens": counts["cache_read"],
                "cache_write_tokens": counts["cache_write"] + counts["cache_write_1h"],
                "cost_usd": cost, "stop_reason": stop_reason}

    def _check_stop(self, stop_reason: str | None, text: str, model: str, max_tokens: int,
                    stop_details: Any = None) -> None:
        if stop_reason == "refusal":
            category = stop_details.get("category") if isinstance(stop_details, Mapping) else None
            suffix = f" (category: {category})" if category else ""
            raise ProviderError("REFUSED", f"Claude declined this request{suffix}.", category="request",
                                recoverable=False, suggested_actions=("rephrase_request", "change_model"),
                                provider_id=self.id, model_id=model)
        if stop_reason == "max_tokens" and not text.strip():
            raise ProviderError("MAX_TOKENS_REACHED",
                                f"Claude used the whole max_tokens budget ({max_tokens}) before writing an answer "
                                "(thinking counts toward it). Raise max_tokens.", category="request",
                                recoverable=True, suggested_actions=("raise_max_tokens",), provider_id=self.id,
                                model_id=model)

    def _complete(self, key: str, model: str, messages: list[Mapping[str, Any]], *, system: str,
                  max_tokens: int, params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        body = self._body(model, anthropic_messages(list(messages)), system=system, max_tokens=max_tokens,
                          params=params)
        data = self._post_messages(key, body)
        text = "".join(str(block.get("text") or "") for block in data.get("content") or []
                       if isinstance(block, Mapping) and block.get("type") == "text")
        stop_reason = data.get("stop_reason")
        self._check_stop(stop_reason, text, str(data.get("model") or model), max_tokens, data.get("stop_details"))
        info = self._accounting(model, data.get("model"), data.get("usage") or {}, stop_reason)
        info["raw"] = data
        return text, info

    # ------------------------------------------------------------- strict contract
    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> str:
        model_id = self._model_id(model)
        key = self._guard(model_id)
        system, rest = cc.split_system(messages, cc.option(params, "system_prompt"))
        max_tokens = cc.int_option(params, "max_tokens", "max_new_tokens", "max_output_tokens",
                                   default=CHAT_MAX_TOKENS)
        start = time.perf_counter()
        text, info = self._complete(key, model_id, rest, system=system, max_tokens=max_tokens, params=params)
        info.pop("raw", None)
        self.last_metrics = {**info, "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
                             "provider_id": self.id}
        return text

    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
                    **params: Any) -> Iterator[str]:
        model_id = self._model_id(model)
        key = self._guard(model_id)
        system, rest = cc.split_system(messages, cc.option(params, "system_prompt"))
        max_tokens = cc.int_option(params, "max_tokens", "max_new_tokens", "max_output_tokens",
                                   default=STREAM_MAX_TOKENS)
        body = self._body(model_id, anthropic_messages(rest), system=system, max_tokens=max_tokens,
                          params=params, stream=True)
        start = time.perf_counter()

        def open_stream(handle: CallHandle) -> Iterator[str]:
            headers, payload = self._prepare(key, body)
            retried = False
            while True:
                try:
                    with self._client_ctx() as client:
                        with client.stream("POST", f"{self.base_url}/messages", headers=headers, json=payload,
                                           extensions=handle.extensions()) as response:
                            handle.attach(response)
                            if response.status_code >= 400:
                                response.read()
                                if not retried and self._beta_rejected(response, payload):
                                    retried = True
                                    self._fallbacks_rejected = True
                                    headers, payload = self._headers(key), body
                                    continue
                                raise self._http_error(response, model_id, key)
                            yield from self._consume_stream(handle.lines(response), key, model_id, max_tokens,
                                                            start)
                            return
                except httpx.TransportError as exc:
                    raise cc.transport_error(exc, provider_id=self.id, name=self.display, model=model_id,
                                             secrets=(key,)) from exc

        yield from self.resilience.stream(open_stream, key=key)

    def _consume_stream(self, lines: Any, key: str, model: str, max_tokens: int,
                        start: float) -> Iterator[str]:
        """Parse the SSE ``lines`` (or an ``httpx.Response``) of a Messages stream."""
        if isinstance(lines, httpx.Response):
            lines = lines.iter_lines()
        served: str | None = None
        usage: dict[str, Any] = {}
        stop_reason: str | None = None
        stop_details: Any = None
        produced: list[str] = []
        for event, data in cc.iter_sse(lines):
            if event == "ping":
                continue
            try:
                payload = json.loads(data)
            except ValueError:
                continue
            if not isinstance(payload, Mapping):
                continue
            kind = payload.get("type") or event
            if kind == "message_start":
                message = payload.get("message") or {}
                served = message.get("model") or served
                usage.update({k: v for k, v in (message.get("usage") or {}).items() if v is not None})
            elif kind == "content_block_delta":
                delta = payload.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    text = str(delta["text"])
                    produced.append(text)
                    yield text
            elif kind == "message_delta":
                delta = payload.get("delta") or {}
                stop_reason = delta.get("stop_reason") or stop_reason
                stop_details = delta.get("stop_details") or stop_details
                # message_delta usage is cumulative for the message.
                usage.update({k: v for k, v in (payload.get("usage") or {}).items() if v is not None})
            elif kind == "error":
                raise self._error_from(None, payload.get("error") or {}, None, model, key)
            elif kind == "message_stop":
                break
        info = self._accounting(model, served, usage, stop_reason)
        self.last_metrics = {**info, "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
                             "provider_id": self.id}
        self._check_stop(stop_reason, "".join(produced), served or model, max_tokens, stop_details)

    def embed(self, texts: list[str], *, model: str | None = None, **params: Any) -> list[list[float]]:
        raise ProviderError("UNSUPPORTED_TASK", "Anthropic does not offer an embeddings API; use Gemini, OpenAI or a "
                            "local embedding model.", category="request", recoverable=False,
                            suggested_actions=("use_gemini", "use_openai", "use_local_embedding"),
                            provider_id=self.id)

    def transcribe(self, audio_path: str, *, model: str | None = None, language: str | None = None,
                   **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Anthropic does not provide speech recognition.",
                            category="request", recoverable=False, suggested_actions=("use_openai", "use_local_asr"),
                            provider_id=self.id)

    def synthesize(self, text: str, *, model: str | None = None, voice: int | str = 0,
                   **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Anthropic does not provide speech synthesis.",
                            category="request", recoverable=False, suggested_actions=("use_openai", "use_local_tts"),
                            provider_id=self.id)

    def generate_image(self, prompt: str, *, model: str | None = None, **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Image generation is not offered by this provider.",
                            category="request", recoverable=False, suggested_actions=("use_local_diffusion",),
                            provider_id=self.id)

    def vision(self, image_path: str, prompt: str = "", *, model: str | None = None,
               **params: Any) -> str:
        model_id = self._model_id(model)
        key = self._guard(model_id)
        mime, data = cc.load_image(path=image_path)
        content = [{"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}},
                   {"type": "text", "text": prompt or "Describe this image."}]
        max_tokens = cc.int_option(params, "max_tokens", "max_new_tokens", default=CHAT_MAX_TOKENS)
        text, info = self._complete(key, model_id, [{"role": "user", "content": content}],
                                    system=str(cc.option(params, "system_prompt") or ""), max_tokens=max_tokens,
                                    params=params)
        info.pop("raw", None)
        self.last_metrics = {**info, "provider_id": self.id}
        return text

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        from noelle.runtime.tools import execute_tool

        return execute_tool(name, arguments).to_dict()

    def list_models(self) -> list[str]:
        """``GET /v1/models`` (no tokens billed); used by the Settings connection test.

        A probe: one attempt, not gated by the circuit breaker or by an earlier key
        rejection. Success forgets a rejected key; a 401/403 remembers it.
        """
        key = self._guard()

        def fetch(handle: CallHandle) -> httpx.Response:
            try:
                with self._client_ctx() as client:
                    response = client.get(f"{self.base_url}/models", headers=self._headers(key),
                                          extensions=handle.extensions())
            except httpx.TransportError as exc:
                raise cc.transport_error(exc, provider_id=self.id, name=self.display, secrets=(key,)) from exc
            if response.status_code >= 400:
                raise self._http_error(response, None, key)
            return response

        response = self.resilience.probe(fetch, key=key)
        try:
            data = response.json()
        except ValueError:
            data = {}
        return [str(item.get("id")) for item in (data.get("data") or []) if isinstance(item, Mapping)]

    def cancel(self) -> None:
        """Stop this adapter's in-flight calls (backoff waits and blocked stream reads end promptly)."""
        self.resilience.cancel()

    def health(self) -> dict[str, Any]:
        return {"provider_id": self.id, "configured": bool(self.api_key), "reachable": bool(self.api_key),
                "is_local": False}

    def circuit_health(self) -> dict[str, Any]:
        """Circuit-breaker state for diagnostics: ``state``, ``consecutive_failures``, ``opened_at``,
        ``last_error_code``, ``key_rejected`` and ``active_calls``."""
        return self.resilience.snapshot()

    def capabilities(self) -> StrictCapabilities:
        return StrictCapabilities(chat=True, streaming=True, vision=True, audio_input=False, audio_output=False,
                                  tools=True, embedding=False, image_generation=False, is_local=False,
                                  models=SUPPORTED_MODELS)
