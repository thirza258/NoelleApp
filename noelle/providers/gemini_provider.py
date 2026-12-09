"""Google Gemini API Provider Adapter (Generative Language REST API, no SDK).

Supports:
- LLM: ``models/{model}:generateContent`` and ``:streamGenerateContent?alt=sse``
- Vision: inline (base64) image parts
- Embeddings: ``:embedContent`` / ``:batchEmbedContents`` (``gemini-embedding-2`` by default)
- Speech and image generation are not wired; those calls raise ``UNSUPPORTED_TASK``.

The API key travels only in the ``x-goog-api-key`` header - never as ``?key=`` in a URL,
so it cannot leak through access logs, proxies or ``httpx`` request logging. Model ids are
validated before they are placed in the URL path. ``temperature``/``top_p``/``top_k``
are not sent: Google's guide says to remove them and Gemini 3.6 Flash and newer ignore
them. Thought parts are skipped; thinking tokens are billed as output.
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
from noelle.providers.model_ids import direct_model_id, is_gemini_model, safe_gemini_id
from noelle.providers.pricing import known_cost, normalize_model_id, published_price
from noelle.providers.provider import AsyncProviderMixin, ProviderCapabilities as StrictCapabilities, ProviderError
from noelle.providers.resilience import CallHandle, ProviderHealth, Resilience, RetryPolicy

log = logging.getLogger("noelle.providers.gemini")

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
# Google's model guide: "For new projects, use our latest models: Gemini 4 Hydrogen or 3.5 Flash-Lite."
DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"
DEFAULT_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
CHAT_MAX_TOKENS = 16_000
STREAM_MAX_TOKENS = 64_000
EMBED_BATCH_LIMIT = 100

SUPPORTED_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
    "gemini-embedding-2",
    "gemini-embedding-001",
)
# finishReason / blockReason values that mean the answer was withheld for policy reasons.
BLOCKED_REASONS = frozenset({"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE",
                             "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "OTHER"})


def gemini_contents(messages: list[Mapping[str, Any]], *, provider_id: str = "gemini") -> list[dict[str, Any]]:
    """Convert OpenAI-style chat messages (system already removed) to Gemini ``contents``."""
    contents: list[dict[str, Any]] = []
    for message in messages:
        role = "model" if str(message.get("role", "user")) in ("assistant", "model") else "user"
        parts: list[dict[str, Any]] = []
        for part in cc.normalize_parts(message.get("content")):
            if part["type"] == "text":
                parts.append({"text": part["text"]})
            elif part["type"] == "image":
                parts.append({"inlineData": {"mimeType": part["mime"], "data": part["data"]}})
            else:
                raise ProviderError("BAD_REQUEST", "Gemini needs inline image data; remote image URLs are not "
                                    "supported. Attach the image file instead.", category="request",
                                    recoverable=False, suggested_actions=("attach_image_file",),
                                    provider_id=provider_id)
        if parts:
            contents.append({"role": role, "parts": parts})
    return contents


def _number(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0


class GeminiProvider(AIProvider, AsyncProviderMixin):
    id: str = "gemini"
    name: str = "Google Gemini API"
    is_local: bool = False
    display = "Gemini"
    #: Workflow node parameters honoured through ``execute`` / ``stream_chat``.
    node_parameter_support: dict[str, frozenset[str]] = {
        "llm": frozenset({"stream"}),
        "vision": frozenset(),
        "embedding": frozenset(),
    }

    def __init__(self, api_key: str | None = None, base_url: str = GEMINI_BASE_URL,
                 client: httpx.Client | None = None, *, default_model: str = DEFAULT_MODEL,
                 embedding_model: str = DEFAULT_EMBEDDING_MODEL,
                 local_only: cc.LocalOnlyCheck | None = None, retry: RetryPolicy | None = None,
                 health: ProviderHealth | None = None) -> None:
        self._explicit_key = api_key
        self.base_url = base_url.rstrip("/")
        self._client = client
        self.default_model = default_model
        self.embedding_model = embedding_model
        self._local_only = local_only or cc.local_only_enabled
        self.last_metrics: dict[str, Any] = {}
        #: Retries / circuit breaker / cancellation (``health`` is shared when passed in).
        self.resilience = Resilience(self.id, self.display, policy=retry, health=health)

    @property
    def api_key(self) -> str | None:
        """The configured key, stripped; a blank key counts as missing."""
        key = (self._explicit_key or "").strip() or get_api_key("gemini")
        return key.strip() if key and key.strip() else None

    # ------------------------------------------------------------ workflow layer
    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id=self.id,
            display_name=self.name,
            is_local=False,
            modalities={Modality.LLM.value, Modality.VISION.value, Modality.EMBEDDING.value},
            supported_models=list(SUPPORTED_MODELS),
            supports_streaming=True,
            supports_json_schema=False,
            max_context_window=1_000_000,
        )

    def estimate_cost(self, request: NodeRequest) -> float:
        """Predicted USD cost; 0.0 when the model has no published price (shown as unknown)."""
        embedding = request.modality_str == Modality.EMBEDDING.value
        model = self._safe_model(request.model, embedding=embedding)
        if embedding:
            texts = request.texts or [request.prompt]
            return known_cost(model, input_tokens=sum(len(t.split()) * 2 for t in texts)) or 0.0
        prompt_tokens = len((request.system_prompt + " " + request.prompt).split()) * 2
        max_tokens = request.max_tokens or 512
        return known_cost(model, input_tokens=prompt_tokens, output_tokens=max_tokens // 2) or 0.0

    def execute(self, request: NodeRequest) -> NodeResponse:
        modality = request.modality_str
        embedding = modality == Modality.EMBEDDING.value
        requested = request.model or (self.embedding_model if embedding else self.default_model)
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
                error_message="Missing Gemini API Key. Set it in Settings › AI Providers or via GEMINI_API_KEY "
                              "(GOOGLE_API_KEY is also accepted).",
            )
        if modality not in (Modality.LLM.value, Modality.VISION.value, Modality.EMBEDDING.value):
            return NodeResponse(
                output="",
                telemetry=TelemetryRecord(latency_ms=0.0),
                provider_id=self.id,
                model_id=requested,
                is_error=True,
                error_message=f"Unsupported modality '{modality}' for Gemini provider",
            )
        start = time.perf_counter()
        try:
            if embedding:
                model = self._model_id(request.model, embedding=True)
                texts = list(request.texts) if request.texts else [request.prompt or ""]
                vectors, info = self._embed(key, model, texts)
                output: Any = vectors if len(vectors) > 1 else vectors[0]
            else:
                model = self._model_id(request.model)
                content: list[dict[str, Any]] = []
                if request.image_bytes or request.image_path:
                    mime, data = cc.load_image(data=request.image_bytes, path=request.image_path)
                    content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
                content.append({"type": "text", "text": request.prompt or ("Describe this image." if content else "")})
                output, info = self._complete(key, model, [{"role": "user", "content": content}],
                                              system=request.system_prompt,
                                              max_tokens=request.max_tokens or CHAT_MAX_TOKENS)
        except ProviderError as exc:
            return self._error_response(requested, exc, start)
        except Exception as exc:  # noqa: BLE001 - adapters report failures, they never raise from execute()
            log.warning("Gemini execution failure: %s", cc.redact(exc, key))
            return self._error_response(requested, ProviderError("CLOUD_ERROR", cc.redact(exc, key),
                                                                 category="cloud", provider_id=self.id), start)
        latency_ms = (time.perf_counter() - start) * 1000.0
        tps = (info["output_tokens"] / (latency_ms / 1000.0)) if latency_ms > 0 and info["output_tokens"] else 0.0
        return NodeResponse(
            output=output,
            telemetry=TelemetryRecord(
                latency_ms=latency_ms,
                cost_usd=info["cost_usd"] or 0.0,
                input_tokens=info["input_tokens"],
                output_tokens=info["output_tokens"],
                tokens_per_second=tps,
            ),
            provider_id=self.id,
            model_id=info["model"],
            raw_payload={**info.get("raw", {}), "cost_usd": info["cost_usd"],
                         "cost_known": info["cost_usd"] is not None,
                         "pricing": "published" if info["cost_usd"] is not None else "unknown"},
        )

    def _error_response(self, model: str, error: ProviderError, start: float | None = None) -> NodeResponse:
        latency = (time.perf_counter() - start) * 1000.0 if start is not None else 0.0
        return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=latency), provider_id=self.id,
                            model_id=model, is_error=True, error_message=error.info.message,
                            raw_payload={"error": error.to_dict()})

    # ------------------------------------------------------------- HTTP plumbing
    @staticmethod
    def _headers(key: str) -> dict[str, str]:
        return {"x-goog-api-key": key, "content-type": "application/json"}

    def _client_ctx(self) -> Any:
        if self._client is not None:
            return contextlib.nullcontext(self._client)
        # Never follow redirects: httpx would forward the x-goog-api-key header to the new host.
        return httpx.Client(timeout=DEFAULT_TIMEOUT, follow_redirects=False)

    def _guard(self, model: str | None = None) -> str:
        if self._local_only():
            raise cc.local_only_error(provider_id=self.id, name=self.display, model=model)
        key = self.api_key
        if not key:
            raise ProviderError("MISSING_API_KEY", "Missing Gemini API key.", category="auth", recoverable=False,
                                suggested_actions=("configure_api_key",), provider_id=self.id)
        return key

    def _safe_model(self, model: str | None, *, embedding: bool = False) -> str:
        try:
            return self._model_id(model, embedding=embedding)
        except ProviderError:
            return self.embedding_model if embedding else self.default_model

    def _model_id(self, model: str | None, *, embedding: bool = False) -> str:
        """Direct Gemini id, validated for safe use in the URL path."""
        if not model or not model.strip():
            return self.embedding_model if embedding else self.default_model
        if not is_gemini_model(model):
            raise ProviderError("MODEL_NOT_FOUND", f"'{model}' is not a Gemini model id.", category="request",
                                recoverable=False, suggested_actions=("change_model",), provider_id=self.id,
                                model_id=model)
        model_id = direct_model_id(model)
        if not safe_gemini_id(model_id):
            raise ProviderError("BAD_REQUEST", f"'{model}' is not a valid Gemini model id.", category="request",
                                recoverable=False, suggested_actions=("change_model",), provider_id=self.id,
                                model_id=model)
        return model_id

    def _url(self, model: str, method: str) -> str:
        return f"{self.base_url}/models/{model}:{method}"

    def _http_error(self, response: httpx.Response, model: str | None, key: str) -> cc.CloudProviderError:
        error: Mapping[str, Any] = {}
        try:
            payload = response.json()
            if isinstance(payload, list) and payload:
                payload = payload[0]
            if isinstance(payload, Mapping) and isinstance(payload.get("error"), Mapping):
                error = payload["error"]
        except ValueError:
            pass
        return self._error_from(response.status_code, error, response.headers.get("retry-after"), model, key,
                                fallback_text=response.text)

    def _error_from(self, status: int | None, error: Mapping[str, Any], retry_after_header: str | None,
                    model: str | None, key: str, *, fallback_text: str = "") -> cc.CloudProviderError:
        code_field = error.get("code")
        http = status if status is not None else (code_field if isinstance(code_field, int) else None)
        snake = code_field.lower() if isinstance(code_field, str) else ""   # newer error style
        rpc = str(error.get("status") or "").upper()                        # google.rpc style
        message = str(error.get("message") or fallback_text or "")
        lowered = message.lower()
        details = [d for d in (error.get("details") or []) if isinstance(d, Mapping)]
        reasons = {str(d.get("reason") or "") for d in details}
        quota_ids = " ".join(str(v.get("quotaId") or "") for d in details for v in (d.get("violations") or [])
                             if isinstance(v, Mapping))
        retry_after = cc.parse_retry_after(retry_after_header)
        if retry_after is None:
            for item in details:
                if "RetryInfo" in str(item.get("@type") or "") or "retryDelay" in item:
                    retry_after = cc.parse_duration(item.get("retryDelay"))
                    break

        if "API_KEY_INVALID" in reasons or snake == "authentication" or http == 401 \
                or "api key not valid" in lowered or rpc == "UNAUTHENTICATED":
            kind = cc.UNAUTHORIZED
        elif snake == "payment_required" or http == 402:
            kind = cc.QUOTA_EXCEEDED
        elif http == 429 or rpc == "RESOURCE_EXHAUSTED" or snake in ("quota_exceeded", "rate_limit_exceeded",
                                                                      "too_many_requests"):
            if snake == "quota_exceeded" or "PerDay" in quota_ids:
                kind = cc.QUOTA_EXCEEDED
            elif snake in ("rate_limit_exceeded", "too_many_requests") or retry_after is not None:
                kind = cc.RATE_LIMITED
            elif "per day" in lowered or "daily" in lowered or "billing" in lowered:
                kind = cc.QUOTA_EXCEEDED
            else:
                kind = cc.RATE_LIMITED
        elif http == 403 or rpc == "PERMISSION_DENIED" or snake == "permission_denied":
            kind = cc.FORBIDDEN
        elif http == 404 or rpc == "NOT_FOUND" or snake in ("not_found", "model_not_found"):
            kind = cc.MODEL_NOT_FOUND
        elif rpc == "FAILED_PRECONDITION" or snake == "failed_precondition":
            kind = cc.QUOTA_EXCEEDED  # e.g. "free tier is not available in your country; enable billing"
        elif http == 413:
            kind = cc.REQUEST_TOO_LARGE
        elif http == 503 or rpc == "UNAVAILABLE" or snake == "service_unavailable":
            kind = cc.OVERLOADED
        elif http == 504 or rpc == "DEADLINE_EXCEEDED" or snake == "deadline_exceeded":
            kind = cc.TIMEOUT
        elif http is not None and 400 <= http < 500:
            kind = cc.BAD_REQUEST
        else:
            kind = cc.CLOUD_ERROR
        if kind is cc.QUOTA_EXCEEDED:
            retry_after = None  # a daily quota or billing problem does not clear by retrying
        return cc.make_error(kind, provider_id=self.id, name=self.display, status=status, model=model,
                             detail=message, secrets=(key,), retry_after=retry_after)

    def _post(self, key: str, url: str, body: Mapping[str, Any], model: str) -> dict[str, Any]:
        """One POST with retries (transient failures only) and the circuit breaker."""
        def attempt(handle: CallHandle) -> dict[str, Any]:
            try:
                with self._client_ctx() as client:
                    response = client.post(url, headers=self._headers(key), json=body,
                                           extensions=handle.extensions())
            except httpx.TransportError as exc:
                raise cc.transport_error(exc, provider_id=self.id, name=self.display, model=model,
                                         secrets=(key,)) from exc
            if response.status_code >= 400:
                raise self._http_error(response, model, key)
            try:
                data = response.json()
            except ValueError as exc:
                raise cc.make_error(cc.CLOUD_ERROR, provider_id=self.id, name=self.display,
                                    status=response.status_code, model=model, detail="the response was not JSON",
                                    secrets=(key,)) from exc
            return data if isinstance(data, dict) else {}

        return self.resilience.call(attempt, key=key)

    @staticmethod
    def _body(contents: list[dict[str, Any]], *, system: str, max_tokens: int) -> dict[str, Any]:
        body: dict[str, Any] = {"contents": contents}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        body["generationConfig"] = {"maxOutputTokens": int(max_tokens)}
        return body

    @staticmethod
    def _chunk_text(chunk: Mapping[str, Any]) -> tuple[str, str | None]:
        candidates = chunk.get("candidates") or []
        candidate = candidates[0] if candidates and isinstance(candidates[0], Mapping) else {}
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(str(part.get("text") or "") for part in parts
                       if isinstance(part, Mapping) and not part.get("thought") and part.get("text"))
        return text, candidate.get("finishReason")

    def _price_model(self, requested: str, served: str | None) -> str:
        if not served:
            return requested
        if published_price(served) is not None:
            return served
        if normalize_model_id(served).startswith(normalize_model_id(requested) + "-"):
            return requested  # a versioned spelling of the requested model
        return served

    def _accounting(self, requested: str, served: str | None, usage: Mapping[str, Any]) -> dict[str, Any]:
        prompt = _number(usage.get("promptTokenCount"))
        cached = min(_number(usage.get("cachedContentTokenCount")), prompt)  # subset of the prompt
        output = _number(usage.get("candidatesTokenCount")) + _number(usage.get("thoughtsTokenCount"))
        model = self._price_model(requested, served)
        cost = known_cost(model, input_tokens=prompt - cached, output_tokens=output, cache_read_tokens=cached)
        return {"model": served or requested, "input_tokens": prompt, "output_tokens": output,
                "cache_read_tokens": cached, "cost_usd": cost}

    def _check_outcome(self, data: Mapping[str, Any], text: str, finish: str | None, model: str,
                       max_tokens: int) -> None:
        block = (data.get("promptFeedback") or {}).get("blockReason")
        if block:
            raise ProviderError("REFUSED", f"Gemini blocked the prompt ({block}).", category="request",
                                recoverable=False, suggested_actions=("rephrase_request", "change_model"),
                                provider_id=self.id, model_id=model)
        if finish in BLOCKED_REASONS and (finish != "OTHER" or not text.strip()):
            raise ProviderError("REFUSED", f"Gemini withheld the answer (finish reason {finish}).",
                                category="request", recoverable=False,
                                suggested_actions=("rephrase_request", "change_model"), provider_id=self.id,
                                model_id=model)
        if finish == "MAX_TOKENS" and not text.strip():
            raise ProviderError("MAX_TOKENS_REACHED",
                                f"Gemini used the whole output budget ({max_tokens} tokens) before writing an "
                                "answer (thinking counts toward it). Raise max_tokens.", category="request",
                                recoverable=True, suggested_actions=("raise_max_tokens",), provider_id=self.id,
                                model_id=model)

    def _complete(self, key: str, model: str, messages: list[Mapping[str, Any]], *, system: str,
                  max_tokens: int) -> tuple[str, dict[str, Any]]:
        contents = gemini_contents(list(messages), provider_id=self.id)
        if not contents:
            raise ProviderError("BAD_REQUEST", "There is no user message to send to Gemini.", category="request",
                                recoverable=False, provider_id=self.id, model_id=model)
        data = self._post(key, self._url(model, "generateContent"),
                          self._body(contents, system=system, max_tokens=max_tokens), model)
        text, finish = self._chunk_text(data)
        self._check_outcome(data, text, finish, model, max_tokens)
        info = self._accounting(model, data.get("modelVersion"), data.get("usageMetadata") or {})
        info["finish_reason"] = finish
        info["raw"] = data
        return text, info

    def _embed(self, key: str, model: str, texts: list[str]) -> tuple[list[list[float]], dict[str, Any]]:
        if not texts:
            raise ProviderError("BAD_REQUEST", "Nothing to embed.", category="request", recoverable=False,
                                provider_id=self.id, model_id=model)
        vectors: list[list[float]] = []
        tokens = 0
        usage_seen = False
        for offset in range(0, len(texts), EMBED_BATCH_LIMIT):
            batch = texts[offset:offset + EMBED_BATCH_LIMIT]
            requests = [{"model": f"models/{model}", "content": {"parts": [{"text": text}]}} for text in batch]
            if len(requests) == 1:
                data = self._post(key, self._url(model, "embedContent"), requests[0], model)
                found = [data.get("embedding")] if isinstance(data.get("embedding"), Mapping) else []
            else:
                data = self._post(key, self._url(model, "batchEmbedContents"), {"requests": requests}, model)
                found = [item for item in (data.get("embeddings") or []) if isinstance(item, Mapping)]
            if len(found) != len(batch):
                raise cc.make_error(cc.CLOUD_ERROR, provider_id=self.id, name=self.display, model=model,
                                    detail=f"expected {len(batch)} embeddings, got {len(found)}")
            vectors.extend([float(value) for value in (item.get("values") or [])] for item in found)
            usage = data.get("usageMetadata")
            if isinstance(usage, Mapping) and usage.get("promptTokenCount") is not None:
                usage_seen = True
                tokens += _number(usage.get("promptTokenCount"))
        cost = known_cost(model, input_tokens=tokens) if usage_seen else None
        return vectors, {"model": model, "input_tokens": tokens, "output_tokens": 0, "cost_usd": cost}

    # ------------------------------------------------------------- strict contract
    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> str:
        model_id = self._model_id(model)
        key = self._guard(model_id)
        system, rest = cc.split_system(messages, cc.option(params, "system_prompt"))
        max_tokens = cc.int_option(params, "max_tokens", "max_new_tokens", "max_output_tokens",
                                   default=CHAT_MAX_TOKENS)
        start = time.perf_counter()
        text, info = self._complete(key, model_id, rest, system=system, max_tokens=max_tokens)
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
        contents = gemini_contents(rest, provider_id=self.id)
        if not contents:
            raise ProviderError("BAD_REQUEST", "There is no user message to send to Gemini.", category="request",
                                recoverable=False, provider_id=self.id, model_id=model_id)
        body = self._body(contents, system=system, max_tokens=max_tokens)
        start = time.perf_counter()
        url = self._url(model_id, "streamGenerateContent")

        def open_stream(handle: CallHandle) -> Iterator[str]:
            try:
                with self._client_ctx() as client:
                    with client.stream("POST", url, params={"alt": "sse"}, headers=self._headers(key), json=body,
                                       extensions=handle.extensions()) as response:
                        handle.attach(response)
                        if response.status_code >= 400:
                            response.read()
                            raise self._http_error(response, model_id, key)
                        yield from self._consume_stream(handle.lines(response), key, model_id, max_tokens, start)
            except httpx.TransportError as exc:
                raise cc.transport_error(exc, provider_id=self.id, name=self.display, model=model_id,
                                         secrets=(key,)) from exc

        yield from self.resilience.stream(open_stream, key=key)

    def _consume_stream(self, lines: Any, key: str, model: str, max_tokens: int,
                        start: float) -> Iterator[str]:
        """Parse the SSE ``lines`` (or an ``httpx.Response``) of a streamGenerateContent call."""
        if isinstance(lines, httpx.Response):
            lines = lines.iter_lines()
        served: str | None = None
        usage: Mapping[str, Any] = {}
        finish: str | None = None
        produced: list[str] = []
        feedback: dict[str, Any] = {}
        for _event, data in cc.iter_sse(lines):
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if isinstance(chunk, list) and chunk:
                chunk = chunk[0]
            if not isinstance(chunk, Mapping):
                continue
            if isinstance(chunk.get("error"), Mapping):
                error = chunk["error"]
                code = error.get("code")
                raise self._error_from(code if isinstance(code, int) else None, error, None, model, key)
            if chunk.get("promptFeedback"):
                feedback = {"promptFeedback": chunk.get("promptFeedback")}
                if (chunk["promptFeedback"] or {}).get("blockReason"):
                    break
            served = chunk.get("modelVersion") or served
            if isinstance(chunk.get("usageMetadata"), Mapping):
                usage = chunk["usageMetadata"]
            text, reason = self._chunk_text(chunk)
            finish = reason or finish
            if text:
                produced.append(text)
                yield text
        info = self._accounting(model, served, usage)
        info["finish_reason"] = finish
        self.last_metrics = {**info, "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
                             "provider_id": self.id}
        self._check_outcome(feedback, "".join(produced), finish, served or model, max_tokens)

    def embed(self, texts: list[str], *, model: str | None = None, **params: Any) -> list[list[float]]:
        model_id = self._model_id(model, embedding=True)
        key = self._guard(model_id)
        vectors, info = self._embed(key, model_id, list(texts))
        self.last_metrics = {**info, "provider_id": self.id}
        return vectors

    def transcribe(self, audio_path: str, *, model: str | None = None, language: str | None = None,
                   **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Gemini speech recognition is not wired in this release.",
                            category="request", recoverable=False, suggested_actions=("use_openai", "use_local_asr"),
                            provider_id=self.id)

    def synthesize(self, text: str, *, model: str | None = None, voice: int | str = 0,
                   **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Gemini speech synthesis is not wired in this release.",
                            category="request", recoverable=False, suggested_actions=("use_openai", "use_local_tts"),
                            provider_id=self.id)

    def generate_image(self, prompt: str, *, model: str | None = None, **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Gemini image generation is not wired in this release.",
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
                                    system=str(cc.option(params, "system_prompt") or ""), max_tokens=max_tokens)
        info.pop("raw", None)
        self.last_metrics = {**info, "provider_id": self.id}
        return text

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        from noelle.runtime.tools import execute_tool

        return execute_tool(name, arguments).to_dict()

    def list_models(self) -> list[str]:
        """``GET /v1beta/models`` (no tokens billed); used by the Settings connection test.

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
        names = [str(item.get("name") or "") for item in (data.get("models") or []) if isinstance(item, Mapping)]
        return [name.split("/", 1)[1] if name.startswith("models/") else name for name in names if name]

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
                                  tools=True, embedding=True, image_generation=False, is_local=False,
                                  models=SUPPORTED_MODELS)
