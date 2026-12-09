"""Local provider backed by the real out-of-process Noelle worker (ZeroMQ IPC).

No simulation: every call goes through ``WorkerClient`` to the worker that owns the
model runtime. When the worker is unavailable the provider raises a structured
:class:`ProviderError`, so the UI can offer "start runtime" or cloud fallback.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

from noelle.providers.base import (
    AIProvider,
    Modality,
    NodeRequest,
    NodeResponse,
    ProviderCapabilities as LegacyCapabilities,
    TelemetryRecord,
)
from noelle.providers.provider import AsyncProviderMixin, ProviderCapabilities, ProviderError
from noelle.runtime.client import (
    DEFAULT_HEARTBEAT_TIMEOUT_S,
    WorkerClient,
    WorkerError,
    WorkerProcess,
    live_discovery,
    spawn_worker,
)
from noelle.runtime.protocol import Command, Event, new_id

log = logging.getLogger("noelle.providers.local")

_STATE_IDLE = "IDLE"
_STATE_STARTING = "STARTING"
_STATE_LOADING = "LOADING_MODEL"
_STATE_READY = "READY"
_STATE_GENERATING = "GENERATING"
_STATE_FAILED = "LOADING_FAILED"
_STATE_ERROR = "RUNTIME_ERROR"
_STATE_CRASHED = "WORKER_CRASHED"
_STATE_TIMEOUT = "TIMEOUT"
_STATE_CANCELLED = "CANCELLED"
_TOOL_TIMEOUT_S = 180.0
_RUNTIME_DOWN = frozenset({"WORKER_UNAVAILABLE", "WORKER_NOT_READY", "WORKER_CRASHED", "WORKER_UNRESPONSIVE"})
_WORKER_GONE = frozenset({"WORKER_CRASHED", "WORKER_UNRESPONSIVE"})  # synthesised by the client's liveness checks
_OFFLINE_TOOLS = frozenset({"calculator", "current_datetime"})  # need neither models nor the network


def _voice_argument(voice: int | str | None) -> int | str:
    """Pass a speaker index or a voice name (e.g. Kokoro's ``af_heart``) to the worker unchanged.

    The worker's ``voice_argument`` already maps numeric strings to indexes and unknown
    names (OpenAI's ``alloy``) to the engine's default voice, so coercing with ``int()``
    here would reject every named voice.
    """
    if isinstance(voice, bool) or voice is None:
        return 0
    if isinstance(voice, (int, float)):
        return int(voice)
    if isinstance(voice, str):
        return voice.strip() or 0
    return 0


class LocalProvider(AIProvider, AsyncProviderMixin):
    id: str = "local"
    name: str = "Local On-Device Engine"
    is_local: bool = True
    #: The worker always streams generation, so workflow nodes need no separate streaming path.
    execute_streams = True
    #: Node parameters honoured through ``execute`` (pooling and STT temperature are not in the
    #: worker protocol yet, so nodes report them as ignored).
    node_parameter_support: dict[str, frozenset[str]] = {
        "llm": frozenset({"top_p", "stream"}),
        "embedding": frozenset(),
        "stt": frozenset({"timestamps"}),
        "tts": frozenset({"rate", "pitch"}),
        "vision": frozenset(),
    }

    def __init__(self, runtime_client: Any | None = None, *, endpoint: str | None = None,
                 token: str | None = None, auto_spawn: bool = False, request_timeout: float = 900.0,
                 default_model: str | None = None) -> None:
        self.runtime_client = runtime_client
        self._endpoint = endpoint
        self._token = token
        self._auto_spawn = auto_spawn
        self._timeout = request_timeout
        self._default_model = default_model
        self._owned: WorkerProcess | None = None
        self._lock = threading.RLock()
        self.state = _STATE_IDLE
        self.last_error: ProviderError | None = None
        self.last_route = "local"
        self.last_request_id: str | None = None
        self.last_metrics: dict[str, Any] = {}
        # Requests this provider has in flight: cancel() stops exactly these (never other clients' jobs).
        self._active: set[str] = set()
        self._active_lock = threading.Lock()
        self._worker_pid: int | None = None

    # ------------------------------------------------------------ connection
    def _connection(self) -> tuple[str, str | None]:
        if self.runtime_client is not None:
            state = getattr(self.runtime_client, "state", "ready")
            endpoint = getattr(self.runtime_client, "endpoint", None)
            token = getattr(self.runtime_client, "token", None)
            if state in ("crashed", "unresponsive"):
                raise ProviderError("WORKER_CRASHED", "The model runtime is not running.",
                                    suggested_actions=("restart_runtime", "enable_cloud_fallback"))
            if not endpoint:
                raise ProviderError("WORKER_NOT_READY", "The model runtime is still starting.",
                                    recoverable=True, suggested_actions=("wait", "restart_runtime"))
            pid = getattr(self.runtime_client, "pid", None)
            self._worker_pid = pid if isinstance(pid, int) and not isinstance(pid, bool) else None
            return str(endpoint), token
        if self._endpoint:
            if self._owned is not None:
                self._worker_pid = self._owned.process.pid
            return self._endpoint, self._token
        if self._owned is not None:
            self._worker_pid = self._owned.process.pid
            return self._owned.endpoint, self._owned.token
        if self._auto_spawn:
            with self._lock:
                if self._owned is None:
                    self.state = _STATE_STARTING
                    self._owned = spawn_worker(parent_pid=os.getpid())
                    self._endpoint = self._owned.endpoint
                    self._token = self._owned.token
            self._worker_pid = self._owned.process.pid
            return self._owned.endpoint, self._owned.token
        discovered = live_discovery()  # ignores a worker.json left behind by a killed worker
        if discovered and discovered.get("port"):
            token = os.environ.get("NOELLE_WORKER_TOKEN")
            if token:
                self._worker_pid = discovered.get("pid") if isinstance(discovered.get("pid"), int) else None
                return f"tcp://127.0.0.1:{discovered['port']}", token
        raise ProviderError(
            "WORKER_UNAVAILABLE", "The model runtime is not connected.",
            category="runtime", recoverable=True,
            suggested_actions=("start_runtime", "enable_cloud_fallback", "check_runtime_settings"))

    def _heartbeat_timeout(self) -> float:
        try:
            from noelle.config import get_settings

            value = float(get_settings().get("runtime.heartbeat_timeout_s", DEFAULT_HEARTBEAT_TIMEOUT_S))
        except Exception:  # noqa: BLE001 - settings are optional here
            value = DEFAULT_HEARTBEAT_TIMEOUT_S
        return value if value > 0 else DEFAULT_HEARTBEAT_TIMEOUT_S

    def _client(self) -> WorkerClient:
        endpoint, token = self._connection()
        # With the worker's pid a crash fails the request in about a second instead of after the timeout.
        return WorkerClient(endpoint, token, pid=self._worker_pid, heartbeat_timeout=self._heartbeat_timeout())

    def _track(self, request_id: str) -> None:
        with self._active_lock:
            self._active.add(request_id)
        self.last_request_id = request_id

    def _untrack(self, request_id: str) -> None:
        with self._active_lock:
            self._active.discard(request_id)

    def _worker_error(self, exc: WorkerError) -> ProviderError:
        payload_error = exc.payload if isinstance(exc.payload, Mapping) else {}
        if payload_error.get("code") in _WORKER_GONE:
            self.state = _STATE_CRASHED
            error = ProviderError(str(payload_error.get("code")),
                                  str(payload_error.get("message") or "The model runtime stopped."),
                                  recoverable=True, suggested_actions=("restart_runtime", "enable_cloud_fallback"),
                                  provider_id=self.id)
        else:
            error = ProviderError.from_worker_payload(payload_error, provider_id=self.id)
            self.state = _STATE_LOADING if error.code in ("LOAD_FAILED", "NEEDS_NEWER_RUNTIME") else _STATE_ERROR
        self.last_error = error
        return error

    def _call(self, cmd: Command, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        request_id = new_id()
        try:
            self.state = _STATE_READY
            client = self._client()
            self._track(request_id)
            return client.call(cmd, payload, timeout=timeout or self._timeout, request_id=request_id)
        except TimeoutError as exc:
            self.state = _STATE_TIMEOUT
            raise ProviderError("TIMEOUT", f"The runtime did not answer within {timeout or self._timeout:.0f}s.",
                                recoverable=True, suggested_actions=("retry", "restart_runtime")) from exc
        except WorkerError as exc:
            raise self._worker_error(exc) from exc
        except (ConnectionError, OSError) as exc:
            self.state = _STATE_CRASHED
            raise ProviderError("WORKER_CRASHED", "Lost the connection to the model runtime.",
                                suggested_actions=("restart_runtime", "enable_cloud_fallback")) from exc
        finally:
            self._untrack(request_id)

    def _payload(self, model: str | None, task: str, **extra: Any) -> dict[str, Any]:
        model_id = model or self._default_model
        if not model_id:
            raise ProviderError("MODEL_REQUIRED", "Choose a model before sending a request.", category="request",
                                recoverable=True, suggested_actions=("select_model",))
        payload: dict[str, Any] = {"model_id": model_id, "task": task}
        payload.update({key: value for key, value in extra.items() if value is not None})
        return payload

    # ---------------------------------------------------------------- chat
    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
                    system_prompt: str | None = None, params: dict[str, Any] | None = None,
                    task: str = "text-generation", **options: Any) -> Iterator[Any]:
        """Stream the answer as text pieces.

        With ``tools=[...]`` (OpenAI-style schemas) the worker may ask for tools: each request is yielded, in
        order with the text, as a dict ``{"type": "tool_call", "id", "name", "arguments"}``. Callers that pass
        no tools only ever receive strings.
        """
        wants_tools = bool(options.get("tools"))
        if not wants_tools:
            options.pop("tools", None)
        payload = self._payload(model, task, messages=messages, system_prompt=system_prompt,
                                params=params or {}, **options)
        self.state = _STATE_GENERATING
        client = self._client()
        request_id = new_id()
        self._track(request_id)
        try:
            for message in client.stream(Command.GENERATE_STREAM, payload, timeout=self._timeout,
                                         request_id=request_id):
                event = message.get("event")
                body = message.get("payload") or {}
                if event == Event.TOKEN_STREAM:
                    yield str(body.get("text") or "")
                elif event == Event.TOOL_CALL:
                    if wants_tools and isinstance(body.get("name"), str):
                        arguments = body.get("arguments")
                        yield {"type": "tool_call", "id": str(body.get("id") or ""), "name": body["name"],
                               "arguments": arguments if isinstance(arguments, dict) else {}}
                elif event == Event.ERROR:
                    error = ProviderError.from_worker_payload(body, provider_id=self.id)
                    self.last_error = error
                    self.state = _STATE_ERROR
                    raise error
                elif event in (Event.RESULT, Event.GENERATION_COMPLETE):
                    self.last_metrics = dict(body.get("metrics") or {})
            self.state = _STATE_READY
        except TimeoutError as exc:
            self.state = _STATE_TIMEOUT
            raise ProviderError("TIMEOUT", "The generation did not finish in time.", recoverable=True,
                                suggested_actions=("retry", "reduce_max_tokens")) from exc
        except WorkerError as exc:
            raise self._worker_error(exc) from exc
        finally:
            self._untrack(request_id)
            self.last_request_id = None

    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> str:
        return "".join(piece for piece in self.stream_chat(messages, model=model, **params) if isinstance(piece, str))

    # ---------------------------------------------------------- modalities
    def embed(self, texts: list[str], *, model: str | None = None, **options: Any) -> list[list[float]]:
        payload = self._payload(model, "sentence-similarity", inputs=list(texts), **options)
        result = self._call(Command.EMBED, payload)
        return [list(vector) for vector in (result.get("embeddings") or [])]

    def transcribe(self, audio_path: str, *, model: str | None = None, language: str | None = None,
                   translate: bool = False, timestamps: bool = True, **options: Any) -> dict[str, Any]:
        payload = self._payload(model, "automatic-speech-recognition", audio_path=audio_path,
                                language=language, translate=translate, timestamps=timestamps, **options)
        return self._call(Command.TRANSCRIBE, payload)

    def synthesize(self, text: str, *, model: str | None = None, voice: int | str = 0, speed: float = 1.0,
                   pitch: float = 0.0, **options: Any) -> dict[str, Any]:
        payload = self._payload(model, "text-to-speech", text=text, voice=_voice_argument(voice), speed=speed,
                                pitch=pitch, **options)
        result = self._call(Command.SYNTHESIZE_SPEECH, payload)
        path = result.get("audio_path")
        if path and Path(path).is_file():
            result["audio"] = Path(path).read_bytes()
        return result

    def generate_image(self, prompt: str, *, model: str | None = None, **options: Any) -> dict[str, Any]:
        payload = self._payload(model, "text-to-image", prompt=prompt, **options)
        return self._call(Command.GENERATE_IMAGE, payload)

    def vision(self, image_path: str, prompt: str = "", *, model: str | None = None,
               **options: Any) -> str:
        payload = self._payload(model, "image-text-to-text", image_path=image_path, prompt=prompt, **options)
        result = self._call(Command.VISION_GENERATE, payload)
        return str(result.get("text") or "")

    def execute_tool(self, name: str, arguments: dict[str, Any], *, collection: str | None = None,
                     tool_call_id: str | None = None) -> dict[str, Any]:
        """Run one read-only chat tool through the worker's ``RUN_TOOL`` (knowledge and web search need it).

        Returns the tool result as a dict (``name``, ``ok``, ``summary``, ``data``, ``error``). When the
        runtime is not reachable, the self-contained tools (calculator, date) still run here.
        """
        from noelle.runtime.tools import ToolError, execute_tool

        payload: dict[str, Any] = {"name": name, "arguments": dict(arguments or {})}
        if collection:
            payload["collection"] = collection
        if tool_call_id:
            payload["tool_call_id"] = tool_call_id
        try:
            return dict(self._call(Command.RUN_TOOL, payload, timeout=_TOOL_TIMEOUT_S))
        except ProviderError as exc:
            if exc.code not in _RUNTIME_DOWN or name not in _OFFLINE_TOOLS:
                raise
            log.info("runtime unavailable (%s); running %s in the shell", exc.code, name)
        try:
            return execute_tool(name, arguments).to_dict()
        except ToolError as exc:
            raise ProviderError("TOOL_INVALID", str(exc), category="tool", recoverable=True,
                                suggested_actions=("fix_tool_arguments",)) from exc

    # --------------------------------------------------------------- health
    def health(self) -> dict[str, Any]:
        data: dict[str, Any] = {"provider_id": self.id, "state": self.state, "is_local": True,
                                "last_error": self.last_error.to_dict() if self.last_error else None}
        try:
            payload = self._call(Command.PING, {}, timeout=5.0)
            data.update({"reachable": True, "pid": payload.get("pid"), "runtime_ready": payload.get("runtime_ready"),
                         "uptime_s": payload.get("uptime_s")})
            if self.runtime_client is not None:
                data["loaded_models"] = list(getattr(self.runtime_client, "loaded_models", []))
                data["runtime_caps"] = dict(getattr(self.runtime_client, "runtime_caps", {}) or {})
        except ProviderError as exc:
            data.update({"reachable": False, "error": exc.to_dict()})
        return data

    def cancel(self) -> None:
        """Stop this provider's own in-flight requests by id; other clients' jobs are never touched."""
        with self._active_lock:
            request_ids = sorted(self._active)
        if not request_ids:
            return
        try:
            client = self._client()
        except Exception as exc:  # noqa: BLE001 - cancellation is best effort
            log.debug("cancel failed: %s", exc)
            return
        for request_id in request_ids:
            try:
                client.stop(request_id)
            except Exception as exc:  # noqa: BLE001
                log.debug("cancel of %s failed: %s", request_id, exc)
        self.state = _STATE_CANCELLED

    def capabilities(self) -> ProviderCapabilities:
        loaded = getattr(self.runtime_client, "loaded_models", []) if self.runtime_client is not None else []
        return ProviderCapabilities(
            chat=True, streaming=True, vision=True, audio_input=True, audio_output=True, tools=True,
            embedding=True, image_generation=True, speculative_decoding=True, is_local=True,
            models=tuple(entry.get("model_id", "") for entry in loaded if isinstance(entry, Mapping)),
        )

    # ---------------------------------------------------- legacy workflow API
    def get_capabilities(self) -> LegacyCapabilities:
        return LegacyCapabilities(
            provider_id=self.id, display_name=self.name, is_local=True,
            modalities={m.value for m in Modality}, supported_models=[],
            supports_streaming=True, max_context_window=32_768)

    def estimate_cost(self, request: NodeRequest) -> float:
        return 0.0

    def execute(self, request: NodeRequest) -> NodeResponse:
        start = time.perf_counter()
        modality = request.modality_str
        model = request.model or self._default_model
        chunks: list[Any] = []
        try:
            if modality == Modality.LLM.value:
                messages = ([{"role": "system", "content": request.system_prompt}] if request.system_prompt else [])
                messages.append({"role": "user", "content": request.prompt})
                params: dict[str, Any] = {"max_new_tokens": request.max_tokens, "temperature": request.temperature}
                if isinstance(request.extra.get("top_p"), (int, float)):
                    params["top_p"] = float(request.extra["top_p"])
                output = self.chat(messages, model=model, params=params)
                telemetry = self._telemetry(start, request, output)
            elif modality == Modality.EMBEDDING.value:
                texts = request.texts or [request.prompt]
                output = self.embed(texts, model=model)
                telemetry = self._telemetry(start, request, "")
            elif modality == Modality.STT.value:
                path = request.audio_path
                temporary = None
                if not path and request.audio_bytes:
                    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                    handle.write(request.audio_bytes)
                    handle.close()
                    temporary = handle.name
                    path = temporary
                if not path:
                    raise ProviderError("MISSING_AUDIO", "No audio was provided.", category="request")
                try:
                    result = self.transcribe(path, model=model, language=request.language,
                                             timestamps=bool(request.extra.get("timestamps", True)))
                finally:
                    if temporary:
                        Path(temporary).unlink(missing_ok=True)
                output = result.get("text", "")
                telemetry = self._telemetry(start, request, output)
                telemetry.audio_duration_s = float(result.get("duration_s") or 0.0)
                if telemetry.audio_duration_s > 0:
                    telemetry.real_time_factor = telemetry.latency_ms / 1000.0 / telemetry.audio_duration_s
                chunks = result.get("chunks") if isinstance(result.get("chunks"), list) else []
            elif modality == Modality.TTS.value:
                result = self.synthesize(request.prompt, model=model, voice=request.voice,
                                         speed=float(request.extra.get("rate", 1.0) or 1.0),
                                         pitch=float(request.extra.get("pitch", 0.0) or 0.0))
                output = result.get("audio") or b""
                telemetry = self._telemetry(start, request, "")
                telemetry.audio_duration_s = float(result.get("duration_s") or 0.0)
            elif modality == Modality.VISION.value:
                path = request.image_path
                temporary = None
                if not path and request.image_bytes:
                    handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                    handle.write(request.image_bytes)
                    handle.close()
                    temporary = handle.name
                    path = temporary
                if not path:
                    raise ProviderError("MISSING_IMAGE", "No image was provided.", category="request")
                try:
                    output = self.vision(path, request.prompt, model=model)
                finally:
                    if temporary:
                        Path(temporary).unlink(missing_ok=True)
                telemetry = self._telemetry(start, request, str(output))
            else:
                raise ProviderError("UNSUPPORTED_TASK", f"Unsupported local modality: {modality}",
                                    category="request")
            raw: dict[str, Any] = {"engine": self.last_metrics.get("engine")}
            if chunks:
                raw["chunks"] = chunks
            return NodeResponse(output=output, telemetry=telemetry, provider_id=self.id,
                                model_id=model or "", raw_payload=raw)
        except ProviderError as exc:
            return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=(time.perf_counter() - start) * 1000),
                                provider_id=self.id, model_id=model or "", is_error=True,
                                error_message=exc.info.message, raw_payload=exc.to_dict())
        except Exception as exc:  # noqa: BLE001
            log.exception("Local execution failed")
            return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=(time.perf_counter() - start) * 1000),
                                provider_id=self.id, model_id=model or "", is_error=True, error_message=str(exc))

    @staticmethod
    def _telemetry(start: float, request: NodeRequest, output: str) -> TelemetryRecord:
        latency_ms = (time.perf_counter() - start) * 1000.0
        output_tokens = max(len(output.split()), 0) if output else 0
        return TelemetryRecord(latency_ms=latency_ms, cost_usd=0.0,
                               input_tokens=max(len(request.prompt.split()), 0), output_tokens=output_tokens,
                               tokens_per_second=(output_tokens / (latency_ms / 1000.0)) if latency_ms else 0.0)

    def close(self) -> None:
        if self._owned is not None:
            try:
                self._owned.stop()
            except Exception:  # noqa: BLE001
                pass
            self._owned = None