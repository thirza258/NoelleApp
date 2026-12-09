"""OpenRouter API Gateway Provider Adapter.

Provides access to 100+ frontier and open-weight models (Claude 3.5, Gemini 2.0,
Qwen 2.5, Llama 3.3, DeepSeek R1) over a normalized API with live cost tracking.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import time
from typing import Any, Iterator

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
from noelle.providers.pricing import calculate_cost
from noelle.providers.provider import AsyncProviderMixin, ProviderCapabilities as StrictCapabilities, ProviderError
from noelle.providers.resilience import CallHandle, ProviderHealth, Resilience, RetryPolicy

log = logging.getLogger("noelle.providers.openrouter")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_TIMEOUT = httpx.Timeout(90.0, connect=10.0)


class OpenRouterProvider(AIProvider, AsyncProviderMixin):
    id: str = "openrouter"
    name: str = "OpenRouter Gateway"
    is_local: bool = False
    display = "OpenRouter"
    #: Workflow node parameters honoured through ``execute`` (see ``noelle.workflow.nodes``).
    node_parameter_support: dict[str, frozenset[str]] = {
        "llm": frozenset({"top_p", "stream"}),
        "vision": frozenset({"top_p"}),
    }

    def __init__(self, api_key: str | None = None, base_url: str = OPENROUTER_BASE_URL,
                 client: httpx.Client | None = None, *, retry: RetryPolicy | None = None,
                 health: ProviderHealth | None = None) -> None:
        self._explicit_key = api_key
        self.base_url = base_url.rstrip("/")
        self._client = client
        self._cached_models: list[str] = []
        #: Retries / circuit breaker / cancellation (``health`` is shared when passed in).
        self.resilience = Resilience(self.id, self.display, policy=retry, health=health)
        self.last_metrics: dict[str, Any] = {}

    @property
    def api_key(self) -> str | None:
        """The configured key, stripped; a blank key counts as missing."""
        key = (self._explicit_key or "").strip() or get_api_key("openrouter")
        return key.strip() if key and key.strip() else None

    def get_capabilities(self) -> ProviderCapabilities:
        models = self._cached_models or [
            "anthropic/claude-3.5-sonnet",
            "anthropic/claude-3.5-haiku",
            "google/gemini-2.0-flash",
            "google/gemini-pro-1.5",
            "meta-llama/llama-3.3-70b-instruct",
            "qwen/qwen-2.5-72b-instruct",
            "deepseek/deepseek-chat",
            "deepseek/deepseek-r1",
        ]
        return ProviderCapabilities(
            provider_id=self.id,
            display_name=self.name,
            is_local=False,
            modalities={Modality.LLM.value, Modality.VISION.value},
            supported_models=models,
            supports_streaming=True,
            supports_json_schema=True,
            max_context_window=200_000,
        )

    def fetch_live_models(self) -> list[str]:
        """Query OpenRouter for all live models available."""
        try:
            resp = self._request("GET", f"{self.base_url}/models")
            if resp.is_success:
                    data = resp.json()
                    self._cached_models = [m["id"] for m in data.get("data", [])]
                    return self._cached_models
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not fetch OpenRouter models: %s", exc)
        return self.get_capabilities().supported_models

    def estimate_cost(self, request: NodeRequest) -> float:
        model = request.model or "qwen/qwen-2.5-72b-instruct"
        prompt_tokens = len(request.prompt.split()) * 2
        max_tokens = request.max_tokens or 512
        return calculate_cost(model, input_tokens=prompt_tokens, output_tokens=max_tokens // 2)

    def _client_ctx(self, timeout: Any = None) -> Any:
        if self._client is not None:
            return contextlib.nullcontext(self._client)
        return httpx.Client(timeout=timeout or DEFAULT_TIMEOUT, follow_redirects=True)

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """One raw request (no retries, no error mapping); used by the model-list probe."""
        with self._client_ctx() as client:
            return client.request(method, url, **kwargs)

    def _http_error(self, response: httpx.Response, model: str | None, key: str) -> cc.CloudProviderError:
        return cc.openai_compatible_error(response, provider_id=self.id, name=self.display, model=model,
                                          secrets=(key,))

    def _send(self, method: str, url: str, *, key: str, model: str | None = None, **kwargs: Any) -> httpx.Response:
        """A request with retries, the circuit breaker and structured (redacted) errors."""
        def attempt(handle: CallHandle) -> httpx.Response:
            try:
                with self._client_ctx() as client:
                    response = client.request(method, url, extensions=handle.extensions(), **kwargs)
            except httpx.TransportError as exc:
                raise cc.transport_error(exc, provider_id=self.id, name=self.display, model=model,
                                         secrets=(key,)) from exc
            if response.status_code >= 400:
                raise self._http_error(response, model, key)
            return response

        return self.resilience.call(attempt, key=key)

    def execute(self, request: NodeRequest) -> NodeResponse:
        key = self.api_key
        if not key:
            return NodeResponse(
                output="",
                telemetry=TelemetryRecord(latency_ms=0.0),
                provider_id=self.id,
                model_id=request.model,
                is_error=True,
                error_message="Missing OpenRouter API Key. Configure it in Settings › AI Providers or set OPENROUTER_API_KEY.",
            )

        model = request.model or "qwen/qwen-2.5-72b-instruct"
        start_time = time.perf_counter()
        messages: list[dict[str, Any]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        content: Any = request.prompt
        if request.image_path or request.image_bytes:
            data = request.image_bytes
            mime = "image/jpeg"
            if data is None and request.image_path:
                with open(request.image_path, "rb") as handle:
                    data = handle.read()
                mime = "image/png" if request.image_path.lower().endswith(".png") else "image/jpeg"
            content = [
                {"type": "text", "text": request.prompt or "Describe this image."},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,"
                                                              f"{base64.b64encode(data or b'').decode('ascii')}"}},
            ]
        messages.append({"role": "user", "content": content})

        headers = {
            "Authorization": f"Bearer {key}",
            "HTTP-Referer": "https://noelle.nevatal.id",
            "X-Title": "Noelle AI Studio",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        top_p = (request.extra or {}).get("top_p")
        if isinstance(top_p, (int, float)) and not isinstance(top_p, bool) and 0 < float(top_p) < 1:
            body["top_p"] = float(top_p)

        try:
            resp = self._send("POST", f"{self.base_url}/chat/completions", key=key, model=model, headers=headers,
                              json=body)
            data = resp.json()

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            output_text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)

            # Check if OpenRouter provided explicit cost in response
            cost = 0.0
            if "total_cost" in data:
                cost = float(data["total_cost"])
            else:
                cost = calculate_cost(model, input_tokens=prompt_tokens, output_tokens=completion_tokens)

            tps = (completion_tokens / (latency_ms / 1000.0)) if latency_ms > 0 else 0.0

            return NodeResponse(
                output=output_text,
                telemetry=TelemetryRecord(
                    latency_ms=latency_ms,
                    cost_usd=cost,
                    input_tokens=prompt_tokens,
                    output_tokens=completion_tokens,
                    tokens_per_second=tps,
                ),
                provider_id=self.id,
                model_id=model,
                raw_payload=data,
            )
        except ProviderError as exc:
            log.warning("OpenRouter request failed: %s", exc.code)
            return NodeResponse(output="", telemetry=TelemetryRecord(
                latency_ms=(time.perf_counter() - start_time) * 1000.0), provider_id=self.id, model_id=model,
                is_error=True, error_message=exc.info.message, raw_payload={"error": exc.to_dict()})
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            log.warning("OpenRouter request failed: %s", cc.redact(exc, key))
            return NodeResponse(
                output="",
                telemetry=TelemetryRecord(latency_ms=latency_ms),
                provider_id=self.id,
                model_id=model,
                is_error=True,
                error_message=cc.redact(exc, key),
            )

    # ------------------------------------------------ strict provider contract
    def _require_key(self) -> str:
        key = self.api_key
        if not key:
            raise ProviderError("MISSING_API_KEY", "Missing OpenRouter API key.", category="auth",
                                recoverable=False, suggested_actions=("configure_api_key",),
                                provider_id=self.id)
        return key

    def _headers(self, key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}", "HTTP-Referer": "https://noelle.nevatal.id",
                "X-Title": "Noelle AI Studio", "Content-Type": "application/json"}

    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> str:
        key = self._require_key()
        model_id = model or "deepseek/deepseek-chat"
        body = {"model": model_id, "messages": messages,
                "temperature": float(params.get("temperature", 0.7)),
                "max_tokens": int(params.get("max_tokens", 1024)), "stream": False}
        start = time.perf_counter()
        response = self._send("POST", f"{self.base_url}/chat/completions", key=key, model=model_id,
                              headers=self._headers(key), json=body)
        data = response.json()
        self._remember_usage(data, model_id, start)
        return str(data["choices"][0]["message"].get("content") or "")

    def _remember_usage(self, data: Any, model: str, start: float) -> None:
        data = data if isinstance(data, dict) else {}
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        metrics: dict[str, Any] = {"provider_id": self.id, "model": str(data.get("model") or model),
                                   "input_tokens": int(usage.get("prompt_tokens") or 0),
                                   "output_tokens": int(usage.get("completion_tokens") or 0),
                                   "latency_ms": round((time.perf_counter() - start) * 1000.0, 2)}
        cost = usage.get("cost", data.get("total_cost"))
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            metrics["cost_usd"] = float(cost)
        self.last_metrics = metrics

    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
                    **params: Any) -> Iterator[str]:
        key = self._require_key()
        model_id = model or "deepseek/deepseek-chat"
        body: dict[str, Any] = {"model": model_id, "messages": messages,
                                "temperature": float(params.get("temperature", 0.7)),
                                "max_tokens": int(params.get("max_tokens", 1024)), "stream": True}
        if isinstance(params.get("top_p"), (int, float)) and 0 < float(params["top_p"]) < 1:
            body["top_p"] = float(params["top_p"])
        url = f"{self.base_url}/chat/completions"
        headers = self._headers(key)
        start = time.perf_counter()

        def open_stream(handle: CallHandle) -> Iterator[str]:
            try:
                with self._client_ctx() as client:
                    with client.stream("POST", url, headers=headers, json=body,
                                       extensions=handle.extensions()) as response:
                        handle.attach(response)
                        if response.status_code >= 400:
                            response.read()
                            raise self._http_error(response, model_id, key)
                        yield from self._consume_stream(handle.lines(response), model_id, start)
            except httpx.TransportError as exc:
                raise cc.transport_error(exc, provider_id=self.id, name=self.display, model=model_id,
                                         secrets=(key,)) from exc

        yield from self.resilience.stream(open_stream, key=key)

    def _consume_stream(self, lines: Iterator[str], model: str, start: float) -> Iterator[str]:
        usage: dict[str, Any] = {}
        served = model
        for line in lines:
            if not line or not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            try:
                chunk = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(chunk, dict):
                continue
            if isinstance(chunk.get("error"), dict):  # OpenRouter reports mid-stream failures as an error chunk
                error = chunk["error"]
                status = error.get("code") if isinstance(error.get("code"), int) else 502
                kind = cc.RATE_LIMITED if status == 429 else (cc.OVERLOADED if status in (503, 529)
                                                              else cc.CLOUD_ERROR)
                raise cc.make_error(kind, provider_id=self.id, name=self.display, model=model,
                                    detail=str(error.get("message") or ""), secrets=(self.api_key,))
            served = str(chunk.get("model") or served)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                text = (choices[0].get("delta") or {}).get("content")
                if text:
                    yield str(text)
        self._remember_usage({"model": served, "usage": usage}, model, start)

    def cancel(self) -> None:
        """Stop this adapter's in-flight calls (backoff waits and blocked stream reads end promptly)."""
        self.resilience.cancel()

    def embed(self, texts: list[str], *, model: str | None = None, **params: Any) -> list[list[float]]:
        raise ProviderError("UNSUPPORTED_TASK", "OpenRouter does not expose embeddings here; use OpenAI or a "
                            "local embedding model.", category="request",
                            suggested_actions=("use_openai", "use_local_embedding"))

    def transcribe(self, audio_path: str, *, model: str | None = None, language: str | None = None,
                   **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "OpenRouter does not provide speech recognition.",
                            category="request", suggested_actions=("use_openai", "use_local_asr"))

    def synthesize(self, text: str, *, model: str | None = None, voice: int | str = 0,
                   **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "OpenRouter does not provide speech synthesis.",
                            category="request", suggested_actions=("use_openai", "use_local_tts"))

    def generate_image(self, prompt: str, *, model: str | None = None, **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Image generation is not offered by this provider.",
                            category="request", suggested_actions=("use_local_diffusion",))

    def vision(self, image_path: str, prompt: str = "", *, model: str | None = None,
               **params: Any) -> str:
        request = NodeRequest(modality=Modality.VISION, image_path=image_path, prompt=prompt,
                              model=model or "anthropic/claude-3.5-sonnet")
        response = self.execute(request)
        if response.is_error:
            error = response.raw_payload.get("error") if isinstance(response.raw_payload, dict) else None
            if isinstance(error, dict) and error.get("code"):  # keep the structured code (e.g. RATE_LIMITED)
                raise ProviderError(str(error["code"]), response.error_message or "OpenRouter vision failed.",
                                    category=str(error.get("category") or "cloud"),
                                    recoverable=bool(error.get("recoverable", True)),
                                    suggested_actions=tuple(error.get("suggested_actions") or ()),
                                    provider_id=self.id, model_id=response.model_id or None)
            raise ProviderError("CLOUD_ERROR", response.error_message or "OpenRouter vision failed.",
                                category="cloud", suggested_actions=("retry", "enable_cloud_fallback"))
        return str(response.output)

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        from noelle.runtime.tools import execute_tool

        return execute_tool(name, arguments).to_dict()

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
                                  models=tuple(self.get_capabilities().supported_models))
