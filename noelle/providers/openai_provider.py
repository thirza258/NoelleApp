"""OpenAI API Provider Adapter.

Supports:
- LLM: Chat completions (gpt-4o, gpt-4o-mini, o1, o3-mini)
- Embeddings: text-embedding-3-small, text-embedding-3-large
- STT: whisper-1 audio transcription
- TTS: tts-1, tts-1-hd text-to-speech synthesis
- Vision: Multimodal image comprehension
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import time
from pathlib import Path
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

log = logging.getLogger("noelle.providers.openai")

OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT = httpx.Timeout(60.0, connect=10.0)


class OpenAIProvider(AIProvider, AsyncProviderMixin):
    id: str = "openai"
    name: str = "OpenAI Direct API"
    is_local: bool = False
    display = "OpenAI"
    #: Workflow node parameters honoured through ``execute`` (see ``noelle.workflow.nodes``).
    node_parameter_support: dict[str, frozenset[str]] = {
        "llm": frozenset({"top_p", "stream"}),
        "vision": frozenset({"top_p"}),
        "embedding": frozenset(),
        "stt": frozenset({"timestamps", "temperature_fallback"}),
        "tts": frozenset({"rate"}),
    }

    def __init__(self, api_key: str | None = None, base_url: str = OPENAI_BASE_URL,
                 client: httpx.Client | None = None, *, retry: RetryPolicy | None = None,
                 health: ProviderHealth | None = None) -> None:
        self._explicit_key = api_key
        self.base_url = base_url.rstrip("/")
        self._client = client
        #: Retries / circuit breaker / cancellation (``health`` is shared when passed in).
        self.resilience = Resilience(self.id, self.display, policy=retry, health=health)
        self.last_metrics: dict[str, Any] = {}

    @property
    def api_key(self) -> str | None:
        """The configured key, stripped; a blank key counts as missing."""
        key = (self._explicit_key or "").strip() or get_api_key("openai")
        return key.strip() if key and key.strip() else None

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id=self.id,
            display_name=self.name,
            is_local=False,
            modalities={Modality.LLM.value, Modality.EMBEDDING.value, Modality.STT.value,
                        Modality.TTS.value, Modality.VISION.value},
            supported_models=[
                "gpt-4o",
                "gpt-4o-mini",
                "o3-mini",
                "o1-mini",
                "text-embedding-3-small",
                "text-embedding-3-large",
                "whisper-1",
                "tts-1",
                "tts-1-hd",
            ],
            supports_streaming=True,
            supports_json_schema=True,
            max_context_window=128_000,
        )

    def estimate_cost(self, request: NodeRequest) -> float:
        model = request.model or "gpt-4o-mini"
        prompt_tokens = len(request.prompt.split()) * 2
        max_tokens = request.max_tokens or 512
        text_chars = len(request.prompt)
        return calculate_cost(
            model,
            input_tokens=prompt_tokens,
            output_tokens=max_tokens // 2,
            text_chars=text_chars if request.modality_str == Modality.TTS.value else 0,
        )

    def _client_ctx(self, timeout: Any = None) -> Any:
        if self._client is not None:
            return contextlib.nullcontext(self._client)
        return httpx.Client(timeout=timeout or DEFAULT_TIMEOUT, follow_redirects=True)

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """One raw request (no retries, no error mapping)."""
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

    def _error_response(self, model: str | None, error: ProviderError, start: float | None = None) -> NodeResponse:
        latency = (time.perf_counter() - start) * 1000.0 if start is not None else 0.0
        return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=latency), provider_id=self.id,
                            model_id=model or "", is_error=True, error_message=error.info.message,
                            raw_payload={"error": error.to_dict()})

    def execute(self, request: NodeRequest) -> NodeResponse:
        key = self.api_key
        if not key:
            return NodeResponse(
                output="",
                telemetry=TelemetryRecord(latency_ms=0.0),
                provider_id=self.id,
                model_id=request.model,
                is_error=True,
                error_message="Missing OpenAI API Key. Set it in Settings › AI Providers or via OPENAI_API_KEY.",
            )

        modality = request.modality_str
        start_time = time.perf_counter()
        try:
            if modality == Modality.LLM.value or modality == Modality.VISION.value:
                return self._execute_chat(request, key, start_time)
            elif modality == Modality.EMBEDDING.value:
                return self._execute_embedding(request, key, start_time)
            elif modality == Modality.STT.value:
                return self._execute_stt(request, key, start_time)
            elif modality == Modality.TTS.value:
                return self._execute_tts(request, key, start_time)
            else:
                return NodeResponse(
                    output="",
                    telemetry=TelemetryRecord(latency_ms=0.0),
                    provider_id=self.id,
                    model_id=request.model,
                    is_error=True,
                    error_message=f"Unsupported modality '{modality}' for OpenAI provider",
                )
        except ProviderError as exc:
            log.warning("OpenAI request failed: %s", exc.code)
            return self._error_response(request.model, exc, start_time)
        except Exception as exc:  # noqa: BLE001
            latency = (time.perf_counter() - start_time) * 1000.0
            log.warning("OpenAI execution failure: %s", cc.redact(exc, key))
            return NodeResponse(
                output="",
                telemetry=TelemetryRecord(latency_ms=latency),
                provider_id=self.id,
                model_id=request.model,
                is_error=True,
                error_message=cc.redact(exc, key),
            )

    def _execute_chat(self, req: NodeRequest, key: str, start: float) -> NodeResponse:
        model = req.model or "gpt-4o-mini"
        messages: list[dict[str, Any]] = []
        if req.system_prompt:
            messages.append({"role": "system", "content": req.system_prompt})

        user_content: Any = req.prompt
        if req.image_bytes or req.image_path:
            # Multimodal Vision Payload
            b64_data = ""
            mime_type = "image/jpeg"
            if req.image_bytes:
                b64_data = base64.b64encode(req.image_bytes).decode("ascii")
            elif req.image_path:
                with open(req.image_path, "rb") as f:
                    b64_data = base64.b64encode(f.read()).decode("ascii")
                if req.image_path.lower().endswith(".png"):
                    mime_type = "image/png"
            user_content = [
                {"type": "text", "text": req.prompt or "Describe this image."},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_data}"}},
            ]

        messages.append({"role": "user", "content": user_content})

        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }
        top_p = (req.extra or {}).get("top_p")
        if isinstance(top_p, (int, float)) and not isinstance(top_p, bool) and 0 < float(top_p) < 1:
            body["top_p"] = float(top_p)

        resp = self._send("POST", f"{self.base_url}/chat/completions", key=key, model=model, headers=headers,
                          json=body)
        data = resp.json()

        latency_ms = (time.perf_counter() - start) * 1000.0
        output_text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)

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

    def _execute_embedding(self, req: NodeRequest, key: str, start: float) -> NodeResponse:
        model = req.model or "text-embedding-3-small"
        texts = req.texts if req.texts else ([req.prompt] if req.prompt else [""])
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": model,
            "input": texts if len(texts) > 1 else texts[0],
        }

        resp = self._send("POST", f"{self.base_url}/embeddings", key=key, model=model, headers=headers, json=body)
        data = resp.json()

        latency_ms = (time.perf_counter() - start) * 1000.0
        embeddings = [item["embedding"] for item in data["data"]]
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        cost = calculate_cost(model, input_tokens=prompt_tokens)

        return NodeResponse(
            output=embeddings if len(embeddings) > 1 else embeddings[0],
            telemetry=TelemetryRecord(
                latency_ms=latency_ms,
                cost_usd=cost,
                input_tokens=prompt_tokens,
            ),
            provider_id=self.id,
            model_id=model,
            raw_payload=data,
        )

    def _execute_stt(self, req: NodeRequest, key: str, start: float) -> NodeResponse:
        model = req.model or "whisper-1"
        headers = {"Authorization": f"Bearer {key}"}

        audio_content = req.audio_bytes
        filename = "audio.wav"
        if not audio_content and req.audio_path:
            with open(req.audio_path, "rb") as f:
                audio_content = f.read()
            filename = Path(req.audio_path).name

        if not audio_content:
            return NodeResponse(
                output="",
                telemetry=TelemetryRecord(latency_ms=0.0),
                provider_id=self.id,
                model_id=model,
                is_error=True,
                error_message="No audio input provided for STT transcription",
            )

        files = {"file": (filename, audio_content, "audio/wav")}
        data_fields: dict[str, Any] = {"model": model}
        if req.language:
            data_fields["language"] = req.language
        extra = req.extra or {}
        temperature = extra.get("temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            data_fields["temperature"] = str(float(temperature))
        if extra.get("timestamps") and model == "whisper-1":
            # Segment timestamps need the verbose JSON format (whisper-1 only).
            data_fields["response_format"] = "verbose_json"
            data_fields["timestamp_granularities[]"] = "segment"

        resp = self._send("POST", f"{self.base_url}/audio/transcriptions", key=key, model=model, headers=headers,
                          files=files, data=data_fields)
        data = resp.json()

        latency_ms = (time.perf_counter() - start) * 1000.0
        transcript = data.get("text", "")
        # Estimate duration roughly from WAV or default
        duration_s = max(1.0, len(audio_content) / 32000.0)
        cost = calculate_cost(model, audio_duration_seconds=duration_s)
        rtf = (latency_ms / 1000.0) / duration_s

        return NodeResponse(
            output=transcript,
            telemetry=TelemetryRecord(
                latency_ms=latency_ms,
                cost_usd=cost,
                audio_duration_s=duration_s,
                real_time_factor=rtf,
            ),
            provider_id=self.id,
            model_id=model,
            raw_payload=data,
        )

    def _execute_tts(self, req: NodeRequest, key: str, start: float) -> NodeResponse:
        model = req.model or "tts-1"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        extra = req.extra or {}
        body: dict[str, Any] = {
            "model": model,
            "input": req.prompt,
            "voice": req.voice or "alloy",
            # WAV (24 kHz PCM) when the node resamples to a chosen rate; MP3 otherwise.
            "response_format": "wav" if extra.get("sample_rate") else "mp3",
        }
        rate = extra.get("rate")
        if isinstance(rate, (int, float)) and not isinstance(rate, bool) and 0.25 <= float(rate) <= 4.0:
            body["speed"] = float(rate)

        resp = self._send("POST", f"{self.base_url}/audio/speech", key=key, model=model, headers=headers, json=body)
        audio_bytes = resp.content

        latency_ms = (time.perf_counter() - start) * 1000.0
        text_chars = len(req.prompt)
        cost = calculate_cost(model, text_chars=text_chars)
        # Approximate audio duration from mp3 size (128kbps = 16KB/s)
        duration_s = max(0.5, len(audio_bytes) / 16000.0)
        rtf = (latency_ms / 1000.0) / duration_s

        return NodeResponse(
            output=audio_bytes,
            telemetry=TelemetryRecord(
                latency_ms=latency_ms,
                cost_usd=cost,
                audio_duration_s=duration_s,
                real_time_factor=rtf,
            ),
            provider_id=self.id,
            model_id=model,
        )

    # ------------------------------------------------ strict provider contract
    def _require_key(self) -> str:
        key = self.api_key
        if not key:
            raise ProviderError("MISSING_API_KEY", "Missing OpenAI API key.",
                                category="auth", recoverable=False,
                                suggested_actions=("configure_api_key",), provider_id=self.id)
        return key

    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> str:
        key = self._require_key()
        model_id = model or "gpt-4o-mini"
        body = {"model": model_id, "messages": messages,
                "temperature": float(params.get("temperature", 0.7)),
                "max_tokens": int(params.get("max_tokens", 1024)), "stream": False}
        if params.get("tools"):
            body["tools"] = params["tools"]
        start = time.perf_counter()
        response = self._send("POST", f"{self.base_url}/chat/completions", key=key, model=model_id,
                              headers={"Authorization": f"Bearer {key}"}, json=body)
        data = response.json()
        self._remember_usage(data, model_id, start)
        return str(data["choices"][0]["message"].get("content") or "")

    def _remember_usage(self, data: Any, model: str, start: float) -> None:
        data = data if isinstance(data, dict) else {}
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        self.last_metrics = {"provider_id": self.id, "model": str(data.get("model") or model),
                             "input_tokens": int(usage.get("prompt_tokens") or 0),
                             "output_tokens": int(usage.get("completion_tokens") or 0),
                             "latency_ms": round((time.perf_counter() - start) * 1000.0, 2)}

    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
                    **params: Any) -> Iterator[str]:
        key = self._require_key()
        model_id = model or "gpt-4o-mini"
        body = {"model": model_id, "messages": messages,
                "temperature": float(params.get("temperature", 0.7)),
                "max_tokens": int(params.get("max_tokens", 1024)), "stream": True,
                "stream_options": {"include_usage": True}}
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        timeout = params.get("timeout") or DEFAULT_TIMEOUT
        url = f"{self.base_url}/chat/completions"
        start = time.perf_counter()

        def open_stream(handle: CallHandle) -> Iterator[str]:
            try:
                with self._client_ctx(timeout) as client:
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
        response = self.execute(NodeRequest(modality=Modality.EMBEDDING, texts=list(texts),
                                            model=model or "text-embedding-3-small"))
        self._raise_node(response)
        embeddings = response.output
        return embeddings if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list) \
            else [embeddings]

    def transcribe(self, audio_path: str, *, model: str | None = None, language: str | None = None,
                   **params: Any) -> dict[str, Any]:
        response = self.execute(NodeRequest(modality=Modality.STT, audio_path=audio_path,
                                            model=model or "whisper-1", language=language or "id"))
        self._raise_node(response)
        return {"text": str(response.output), "metrics": response.telemetry.to_dict()}

    def synthesize(self, text: str, *, model: str | None = None, voice: int | str = "alloy",
                   **params: Any) -> dict[str, Any]:
        response = self.execute(NodeRequest(modality=Modality.TTS, prompt=text,
                                            model=model or "tts-1", voice=str(voice)))
        self._raise_node(response)
        return {"audio": response.output, "metrics": response.telemetry.to_dict()}

    def generate_image(self, prompt: str, *, model: str | None = None, **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "OpenAI image generation is not wired in this release.",
                            category="request", suggested_actions=("use_local_diffusion",))

    def vision(self, image_path: str, prompt: str = "", *, model: str | None = None,
               **params: Any) -> str:
        response = self.execute(NodeRequest(modality=Modality.VISION, image_path=image_path, prompt=prompt,
                                            model=model or "gpt-4o-mini"))
        self._raise_node(response)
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
        caps = self.get_capabilities()
        return StrictCapabilities(chat=True, streaming=True, vision=caps.supports_modality(Modality.VISION),
                                  audio_input=caps.supports_modality(Modality.STT),
                                  audio_output=caps.supports_modality(Modality.TTS), tools=True,
                                  embedding=caps.supports_modality(Modality.EMBEDDING),
                                  image_generation=False, is_local=False, models=tuple(caps.supported_models))

    @staticmethod
    def _raise_node(response: NodeResponse) -> None:
        if response.is_error:
            error = response.raw_payload.get("error") if isinstance(response.raw_payload, dict) else None
            if isinstance(error, dict) and error.get("code"):  # keep the structured code (e.g. RATE_LIMITED)
                raise ProviderError(str(error["code"]), response.error_message or "OpenAI request failed.",
                                    category=str(error.get("category") or "cloud"),
                                    recoverable=bool(error.get("recoverable", True)),
                                    suggested_actions=tuple(error.get("suggested_actions") or ()),
                                    provider_id="openai", model_id=response.model_id or None)
            raise ProviderError("CLOUD_ERROR", response.error_message or "OpenAI request failed.",
                                category="cloud", suggested_actions=("retry", "enable_cloud_fallback"))
