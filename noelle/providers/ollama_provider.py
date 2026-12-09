"""Ollama runtime provider (a local Ollama server over its HTTP API, no SDK).

PRD §3 row "Local Ollama Runtime": text generation and embeddings are supported, vision
depends on the model, speech and image generation are not offered.

Endpoints used:

* ``GET /api/tags`` -- installed models (also the health / test-connection probe);
* ``GET /api/version`` -- server version (optional, for the Settings status line);
* ``POST /api/show`` -- per-model details; recent servers report ``capabilities``
  (``completion``, ``vision``, ``embedding``...), older ones are classified by family/name;
* ``POST /api/chat`` -- chat, streamed as newline-delimited JSON when ``stream`` is true;
  images travel base64-encoded in the message's ``images`` list;
* ``POST /api/embed`` -- batched embeddings (``/api/embeddings`` on servers without it).

The server address comes from the ``ollama.base_url`` setting (default
``http://127.0.0.1:11434``). Only loopback and private-network (LAN) addresses are accepted:
the provider never talks to a public host. A LAN server is another machine, so it is
treated as data egress (consent in Hybrid mode, refused in Local-only mode); a loopback
server is on-device. Prompts, images and outputs are never logged.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import time
from typing import Any, Iterable, Iterator, Mapping
from urllib.parse import urlsplit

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
from noelle.providers.provider import AsyncProviderMixin, ProviderCapabilities as StrictCapabilities, ProviderError
from noelle.providers.resilience import CallHandle, ProviderHealth, Resilience, RetryPolicy

log = logging.getLogger("noelle.providers.ollama")

PROVIDER_ID = "ollama"
DEFAULT_BASE_URL = "http://127.0.0.1:11434"
SETTING_KEY = "ollama.base_url"
# Local models can take minutes to load and answer; connecting to a local server is instant or fails.
DEFAULT_TIMEOUT = httpx.Timeout(600.0, connect=3.0)
PROBE_TIMEOUT = httpx.Timeout(5.0, connect=1.5)
MAX_SHOW_LOOKUPS = 25  # /api/show calls made while classifying a model list
_LAN_SUFFIXES = (".local", ".lan", ".home.arpa")

# Families/name fragments used when an older server does not report capabilities.
_VISION_HINTS = ("llava", "bakllava", "vision", "-vl", "vl:", "moondream", "minicpm-v", "mllama", "clip",
                 "gemma3", "qwen2.5vl", "granite3.2-vision", "llama4")
_EMBED_HINTS = ("embed", "bge", "nomic-bert", "bert", "e5-", "gte-", "minilm", "arctic-embed", "mxbai")


def ollama_retryable(error: BaseException) -> bool:
    """Ollama retries transport hiccups and 503 (busy loading) only.

    ``OLLAMA_NOT_RUNNING`` (connection refused) is not retried: the server is not there and
    waiting only delays the message telling the user to start it.
    """
    code = getattr(error, "code", None)
    return code in ("NETWORK_ERROR", "TIMEOUT") or getattr(error, "http_status", None) == 503


# --------------------------------------------------------------------------- address policy
def _host_kind(host: str) -> str:
    """``"loopback"``, ``"lan"`` or ``"public"`` for a URL host, without any DNS lookup."""
    name = host.strip().strip("[]").lower().rstrip(".")
    if not name:
        return "public"
    if name == "localhost" or name.endswith(".localhost"):
        return "loopback"
    try:
        address = ipaddress.ip_address(name.split("%", 1)[0])
    except ValueError:
        return "lan" if name.endswith(_LAN_SUFFIXES) else "public"
    if address.is_loopback:
        return "loopback"
    if address.is_private or address.is_link_local:
        return "lan"
    return "public"


def normalize_base_url(url: str | None) -> str:
    """Validated server address without a trailing slash.

    Raises :class:`ProviderError` (``OLLAMA_URL_NOT_ALLOWED``) for anything that is not an
    ``http(s)`` URL on a loopback or private-network host.
    """
    text = (url or "").strip() or DEFAULT_BASE_URL
    if "://" not in text:
        text = f"http://{text}"
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ProviderError("OLLAMA_URL_NOT_ALLOWED", f"'{url}' is not a valid Ollama server address.",
                            category="request", recoverable=False, suggested_actions=("check_ollama_url",),
                            provider_id=PROVIDER_ID)
    if parts.username or parts.password:
        raise ProviderError("OLLAMA_URL_NOT_ALLOWED", "The Ollama address must not contain a user name or password.",
                            category="request", recoverable=False, suggested_actions=("check_ollama_url",),
                            provider_id=PROVIDER_ID)
    if _host_kind(parts.hostname) == "public":
        raise ProviderError("OLLAMA_URL_NOT_ALLOWED",
                            f"Ollama must run on this computer or your local network; '{parts.hostname}' is not a "
                            "local address.", category="privacy", recoverable=False,
                            suggested_actions=("check_ollama_url",), provider_id=PROVIDER_ID)
    path = parts.path.rstrip("/")
    return f"{parts.scheme}://{parts.netloc}{path}"


def is_loopback_url(url: str | None) -> bool:
    """True only for a valid address on this machine (``localhost``, ``127.0.0.0/8``, ``::1``)."""
    try:
        host = urlsplit(normalize_base_url(url)).hostname or ""
    except ProviderError:
        return False
    return _host_kind(host) == "loopback"


def configured_base_url(settings: Any = None) -> str:
    """The ``ollama.base_url`` setting (raw text; validated when a request is made)."""
    try:
        if settings is None:
            from noelle.config.settings import get_settings

            settings = get_settings()
        value = settings.get(SETTING_KEY, None)
    except Exception:  # noqa: BLE001 - unreadable settings fall back to the default address
        value = None
    return str(value).strip() if isinstance(value, str) and value.strip() else DEFAULT_BASE_URL


# --------------------------------------------------------------------------- classification
def modalities_from_details(name: str, entry: Mapping[str, Any] | None = None,
                            capabilities: Iterable[str] | None = None) -> tuple[tuple[str, ...], bool]:
    """``(modalities, reported)`` for a model: from ``/api/show`` capabilities when the server
    reports them (``reported=True``), otherwise a best-effort guess from family and name."""
    if capabilities is not None:
        caps = {str(c).lower() for c in capabilities}
        out: list[str] = []
        if "completion" in caps or "chat" in caps:
            out.append(Modality.LLM.value)
        if "vision" in caps:
            out.append(Modality.VISION.value)
        if "embedding" in caps:
            out.append(Modality.EMBEDDING.value)
        return tuple(out), True
    details = (entry or {}).get("details") if isinstance(entry, Mapping) else None
    families = []
    if isinstance(details, Mapping):
        families = [str(f).lower() for f in (details.get("families") or []) if f]
        if details.get("family"):
            families.append(str(details["family"]).lower())
    haystack = " ".join([name.lower(), *families])
    if any(hint in haystack for hint in _EMBED_HINTS) and not any(f in ("llama", "qwen2", "gemma") for f in families):
        return (Modality.EMBEDDING.value,), False
    out = [Modality.LLM.value]
    if any(hint in haystack for hint in _VISION_HINTS):
        out.append(Modality.VISION.value)
    return tuple(out), False


def _same_model(a: str, b: str) -> bool:
    """Ollama treats ``name`` and ``name:latest`` as the same model."""
    def norm(value: str) -> str:
        value = value.strip()
        return value if ":" in value else f"{value}:latest"

    return bool(a and b) and norm(a) == norm(b)


def _ns_to_ms(value: Any) -> float:
    try:
        return max(float(value or 0) / 1_000_000.0, 0.0)
    except (TypeError, ValueError):
        return 0.0


def _count(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0


class OllamaProvider(AIProvider, AsyncProviderMixin):
    """Talks to one Ollama server; ``base_url`` follows the setting unless given explicitly."""

    id: str = PROVIDER_ID
    name: str = "Ollama (local server)"
    is_local: bool = True
    display = "Ollama"
    #: Streaming happens inside :meth:`execute` (workflow nodes need no separate streaming path).
    execute_streams = True
    #: Node parameters this provider honours (see ``noelle.workflow.nodes``); others are reported as ignored.
    node_parameter_support: dict[str, frozenset[str]] = {
        "llm": frozenset({"top_p", "stream", "context_limit"}),
        "vision": frozenset({"top_p", "context_limit"}),
        "embedding": frozenset(),
    }

    def __init__(self, base_url: str | None = None, client: httpx.Client | None = None, *,
                 settings: Any = None, local_only: cc.LocalOnlyCheck | None = None,
                 default_model: str | None = None, retry: RetryPolicy | None = None) -> None:
        self._explicit_url = base_url
        # Retries for chat/embeddings (never for probes); no circuit breaker for a local server.
        self.resilience = Resilience(PROVIDER_ID, "Ollama",
                                     policy=retry or RetryPolicy.from_settings(retryable=ollama_retryable),
                                     health=ProviderHealth(PROVIDER_ID, "Ollama", failure_threshold=0))
        self._settings = settings
        self._client = client
        self._local_only = local_only or cc.local_only_enabled
        self.default_model = default_model
        self._cached_models: list[str] = []
        self._capabilities: dict[str, tuple[tuple[str, ...], bool]] = {}
        self._context: dict[str, int] = {}
        self.last_metrics: dict[str, Any] = {}

    # ------------------------------------------------------------ address
    @property
    def base_url(self) -> str:
        """The configured address as text (shown as the destination); validated per request."""
        return (self._explicit_url or configured_base_url(self._settings)).rstrip("/")

    @property
    def on_device(self) -> bool:
        return is_loopback_url(self.base_url)

    def _root(self) -> str:
        return normalize_base_url(self.base_url)

    def _guard(self, model: str | None = None) -> str:
        """Validated address; refuses a server on another machine while Local-only mode is on."""
        root = self._root()
        if not is_loopback_url(root) and self._local_only():
            host = urlsplit(root).hostname or root
            raise ProviderError("LOCAL_ONLY", f"Local-only mode is on, so the Ollama server on {host} (another "
                                "computer) was not contacted.", category="privacy", recoverable=False,
                                suggested_actions=("use_local_ollama", "disable_local_only"),
                                provider_id=self.id, model_id=model)
        return root

    def _client_ctx(self, timeout: httpx.Timeout | None = None) -> Any:
        if self._client is not None:
            return contextlib.nullcontext(self._client)
        return httpx.Client(timeout=timeout or DEFAULT_TIMEOUT, follow_redirects=False)

    # ------------------------------------------------------------ errors
    def _not_running(self, root: str, exc: BaseException | None = None) -> ProviderError:
        return ProviderError("OLLAMA_NOT_RUNNING", f"Ollama is not running at {root}. Start the Ollama app (or run "
                             "'ollama serve') and try again.", category="runtime", recoverable=True,
                             suggested_actions=("start_ollama", "check_ollama_url"), provider_id=self.id,
                             detail=type(exc).__name__ if exc is not None else None)

    def _transport_error(self, exc: httpx.TransportError, root: str, model: str | None) -> ProviderError:
        if isinstance(exc, httpx.ConnectError):
            return self._not_running(root, exc)
        if isinstance(exc, httpx.TimeoutException):
            return ProviderError("TIMEOUT", f"Ollama at {root} did not answer in time. Large models can take a "
                                 "while to load; try again.", category="network", recoverable=True,
                                 suggested_actions=("retry",), provider_id=self.id, model_id=model)
        return ProviderError("NETWORK_ERROR", f"Could not talk to Ollama at {root} ({type(exc).__name__}).",
                             category="network", recoverable=True, suggested_actions=("check_ollama_url", "retry"),
                             provider_id=self.id, model_id=model)

    def _http_error(self, response: httpx.Response, model: str | None) -> ProviderError:
        status = response.status_code
        message = ""
        try:
            payload = response.json()
            if isinstance(payload, Mapping):
                message = str(payload.get("error") or "")
        except ValueError:
            message = response.text or ""
        message = cc.redact(message).strip()[:cc.MAX_ERROR_DETAIL]
        lowered = message.lower()
        if status == 404 or "not found" in lowered:
            name = model or "?"
            return ProviderError("MODEL_NOT_FOUND", f"Ollama has no model '{name}'. Download it with: ollama pull "
                                 f"{name}", category="request", recoverable=False,
                                 suggested_actions=("pull_model", "change_model"), provider_id=self.id,
                                 model_id=model, detail=message or None)
        if "does not support" in lowered:
            return ProviderError("UNSUPPORTED_TASK", f"Ollama model '{model}' cannot do this: {message}",
                                 category="request", recoverable=False, suggested_actions=("change_model",),
                                 provider_id=self.id, model_id=model)
        text = f"Ollama returned HTTP {status}" + (f": {message}" if message else "")
        # The status travels with the error so a 503 (model still loading) can be retried.
        return cc.CloudProviderError("RUNTIME_ERROR" if status >= 500 else "BAD_REQUEST", text + ".",
                                     category="runtime", recoverable=status >= 500, suggested_actions=("retry",),
                                     provider_id=self.id, model_id=model, http_status=status)

    def _send(self, method: str, path: str, *, body: Mapping[str, Any] | None = None, model: str | None = None,
              timeout: httpx.Timeout | None = None, retry: bool = False) -> dict[str, Any]:
        """One request; ``retry=True`` (chat, embeddings) retries transport errors and 503."""
        root = self._guard(model)

        def attempt(handle: CallHandle) -> dict[str, Any]:
            try:
                with self._client_ctx(timeout) as client:
                    response = client.request(method, f"{root}{path}", json=body, extensions=handle.extensions())
            except httpx.TransportError as exc:
                raise self._transport_error(exc, root, model) from exc
            if response.status_code >= 400:
                raise self._http_error(response, model)
            try:
                data = response.json()
            except ValueError as exc:
                raise ProviderError("RUNTIME_ERROR", "Ollama sent a response that is not JSON.", category="runtime",
                                    provider_id=self.id, model_id=model) from exc
            return data if isinstance(data, dict) else {}

        if retry:
            return self.resilience.call(attempt)
        return self.resilience.probe(attempt)

    # ------------------------------------------------------------ models
    def list_models_detailed(self, *, timeout: httpx.Timeout | None = None) -> list[dict[str, Any]]:
        """Installed models as reported by ``/api/tags`` (name, size, details...)."""
        data = self._send("GET", "/api/tags", timeout=timeout or PROBE_TIMEOUT)
        models = [dict(item) for item in data.get("models") or [] if isinstance(item, Mapping)
                  and (item.get("name") or item.get("model"))]
        self._cached_models = [str(m.get("name") or m.get("model")) for m in models]
        return models

    def list_models(self) -> list[str]:
        self.list_models_detailed()
        return list(self._cached_models)

    def show(self, model: str, *, timeout: httpx.Timeout | None = None) -> dict[str, Any]:
        data = self._send("POST", "/api/show", body={"model": model}, model=model, timeout=timeout or PROBE_TIMEOUT)
        caps = data.get("capabilities")
        if isinstance(caps, list):
            self._capabilities[model] = modalities_from_details(model, None, caps)
        info = data.get("model_info")
        if isinstance(info, Mapping):
            for key, value in info.items():
                if str(key).endswith(".context_length") and isinstance(value, (int, float)) and value > 0:
                    self._context[model] = int(value)
                    break
        return data

    def model_modalities(self, model: str, entry: Mapping[str, Any] | None = None, *,
                         lookup: bool = True) -> tuple[tuple[str, ...], bool]:
        """``(modalities, reported)``; asks ``/api/show`` once per model when ``lookup`` is true."""
        cached = self._capabilities.get(model)
        if cached is not None:
            return cached
        if lookup:
            try:
                self.show(model)
            except ProviderError as exc:
                log.debug("ollama show failed for a model: %s", exc.code)
            cached = self._capabilities.get(model)
            if cached is not None:
                return cached
        return modalities_from_details(model, entry)

    def context_length(self, model: str) -> int | None:
        return self._context.get(model)

    def classify_models(self, *, limit: int = MAX_SHOW_LOOKUPS) -> list[dict[str, Any]]:
        """``[{"id", "modalities", "context_length", "reported"}]`` for every installed model."""
        out = []
        for index, entry in enumerate(self.list_models_detailed()):
            name = str(entry.get("name") or entry.get("model"))
            modalities, reported = self.model_modalities(name, entry, lookup=index < limit)
            out.append({"id": name, "modalities": list(modalities), "context_length": self._context.get(name),
                        "reported": reported})
        return out

    # ------------------------------------------------------------ request shaping
    @staticmethod
    def _messages(messages: list[Mapping[str, Any]], system_prompt: str | None = None) -> list[dict[str, Any]]:
        """OpenAI/Anthropic-style messages as Ollama chat turns (text plus base64 ``images``)."""
        out: list[dict[str, Any]] = []
        system, rest = cc.split_system(messages, system_prompt)
        if system:
            out.append({"role": "system", "content": system})
        for message in rest:
            role = str(message.get("role", "user"))
            role = role if role in ("user", "assistant", "tool") else "user"
            texts: list[str] = []
            images: list[str] = []
            for part in cc.normalize_parts(message.get("content")):
                if part["type"] == "text":
                    texts.append(part["text"])
                elif part["type"] == "image":
                    images.append(part["data"])
                else:
                    raise ProviderError("BAD_REQUEST", "Ollama needs images as files or inline data, not web links.",
                                        category="request", recoverable=False, provider_id=PROVIDER_ID)
            turn: dict[str, Any] = {"role": role, "content": "\n".join(texts)}
            if images:
                turn["images"] = images
            out.append(turn)
        return out

    @staticmethod
    def _options(params: Mapping[str, Any]) -> dict[str, Any]:
        options: dict[str, Any] = {}
        temperature = cc.option(params, "temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            options["temperature"] = float(temperature)
        top_p = cc.option(params, "top_p")
        if isinstance(top_p, (int, float)) and not isinstance(top_p, bool) and 0 < float(top_p) <= 1:
            options["top_p"] = float(top_p)
        for names, key in ((("max_tokens", "max_new_tokens", "num_predict"), "num_predict"),
                           (("context_limit", "num_ctx"), "num_ctx"), (("seed",), "seed")):
            value = cc.option(params, *names)
            try:
                number = int(value) if value is not None and not isinstance(value, bool) else 0
            except (TypeError, ValueError):
                number = 0
            if number > 0:
                options[key] = number
        stop = cc.option(params, "stop")
        if isinstance(stop, (list, tuple)) and stop:
            options["stop"] = [str(s) for s in stop]
        return options

    def _model(self, model: str | None) -> str:
        chosen = (model or self.default_model or "").strip()
        if not chosen:
            raise ProviderError("MODEL_REQUIRED", "Choose an Ollama model before sending a request.",
                                category="request", recoverable=True, suggested_actions=("select_model",),
                                provider_id=self.id)
        return chosen

    def _chat_body(self, model: str, messages: list[dict[str, Any]], params: Mapping[str, Any],
                   stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
        options = self._options(params)
        if options:
            body["options"] = options
        return body

    def _metrics(self, data: Mapping[str, Any], latency_ms: float, model: str) -> dict[str, Any]:
        output = _count(data.get("eval_count"))
        eval_ms = _ns_to_ms(data.get("eval_duration"))
        compute_ms = _ns_to_ms(data.get("total_duration"))
        metrics = {"model": str(data.get("model") or model), "input_tokens": _count(data.get("prompt_eval_count")),
                   "output_tokens": output, "latency_ms": round(latency_ms, 2), "compute_ms": round(compute_ms, 2),
                   "load_ms": round(_ns_to_ms(data.get("load_duration")), 2),
                   "tokens_per_second": round(output / (eval_ms / 1000.0), 2) if eval_ms > 0 else 0.0,
                   "done_reason": data.get("done_reason"), "provider_id": self.id, "cost_usd": 0.0}
        self.last_metrics = metrics
        return metrics

    # ------------------------------------------------------------ strict contract
    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> str:
        model_id = self._model(model)
        body = self._chat_body(model_id, self._messages(messages, cc.option(params, "system_prompt")), params,
                               stream=False)
        start = time.perf_counter()
        data = self._send("POST", "/api/chat", body=body, model=model_id, retry=True)
        if data.get("error"):
            raise ProviderError("RUNTIME_ERROR", f"Ollama failed: {cc.redact(data['error'])[:300]}",
                                provider_id=self.id, model_id=model_id)
        self._metrics(data, (time.perf_counter() - start) * 1000.0, model_id)
        message = data.get("message") or {}
        return str(message.get("content") or "") if isinstance(message, Mapping) else ""

    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
                    **params: Any) -> Iterator[str]:
        model_id = self._model(model)
        body = self._chat_body(model_id, self._messages(messages, cc.option(params, "system_prompt")), params,
                               stream=True)
        yield from self._stream(body, model_id)

    def _stream(self, body: dict[str, Any], model: str, timing: dict[str, float] | None = None) -> Iterator[str]:
        root = self._guard(model)
        start = time.perf_counter()

        def open_stream(handle: CallHandle) -> Iterator[str]:
            yield from self._stream_once(handle, root, body, model, start, timing)

        yield from self.resilience.stream(open_stream)

    def _stream_once(self, handle: CallHandle, root: str, body: dict[str, Any], model: str, start: float,
                     timing: dict[str, float] | None) -> Iterator[str]:
        try:
            with self._client_ctx() as client:
                with client.stream("POST", f"{root}/api/chat", json=body, extensions=handle.extensions()) as response:
                    handle.attach(response)
                    if response.status_code >= 400:
                        response.read()
                        raise self._http_error(response, model)
                    for line in handle.lines(response):
                        if not line or not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(chunk, Mapping):
                            continue
                        if chunk.get("error"):
                            raise ProviderError("RUNTIME_ERROR", f"Ollama failed: {cc.redact(chunk['error'])[:300]}",
                                                provider_id=self.id, model_id=model)
                        message = chunk.get("message") or {}
                        text = message.get("content") if isinstance(message, Mapping) else None
                        if text:
                            if timing is not None and "ttft_ms" not in timing:
                                timing["ttft_ms"] = (time.perf_counter() - start) * 1000.0
                            yield str(text)
                        if chunk.get("done"):
                            self._metrics(chunk, (time.perf_counter() - start) * 1000.0, model)
                            break
        except httpx.TransportError as exc:
            raise self._transport_error(exc, root, model) from exc

    def embed(self, texts: list[str], *, model: str | None = None, **params: Any) -> list[list[float]]:
        vectors, _info = self._embed(list(texts), self._model(model))
        return vectors

    def _embed(self, texts: list[str], model: str) -> tuple[list[list[float]], dict[str, Any]]:
        start = time.perf_counter()
        try:
            data = self._send("POST", "/api/embed", body={"model": model, "input": texts}, model=model, retry=True)
            vectors = [list(map(float, v)) for v in data.get("embeddings") or []]
        except ProviderError as exc:
            # Servers before /api/embed answer 404 without a JSON "model not found" message.
            if exc.code != "MODEL_NOT_FOUND" or (exc.detail and "model" in exc.detail.lower()):
                raise
            vectors, data = [], {}
            for text in texts:
                item = self._send("POST", "/api/embeddings", body={"model": model, "prompt": text}, model=model,
                                  retry=True)
                vectors.append([float(x) for x in item.get("embedding") or []])
        if not vectors:
            raise ProviderError("UNSUPPORTED_TASK", f"Ollama model '{model}' returned no embeddings; choose an "
                                "embedding model (for example nomic-embed-text).", category="request",
                                recoverable=False, suggested_actions=("change_model",), provider_id=self.id,
                                model_id=model)
        latency_ms = (time.perf_counter() - start) * 1000.0
        info = self._metrics(data, latency_ms, model)
        return vectors, info

    def transcribe(self, audio_path: str, *, model: str | None = None, language: str | None = None,
                   **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Ollama does not provide speech recognition.", category="request",
                            recoverable=False, suggested_actions=("use_local_asr", "use_openai"), provider_id=self.id)

    def synthesize(self, text: str, *, model: str | None = None, voice: int | str = 0,
                   **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Ollama does not provide speech synthesis.", category="request",
                            recoverable=False, suggested_actions=("use_local_tts", "use_openai"), provider_id=self.id)

    def generate_image(self, prompt: str, *, model: str | None = None, **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "Ollama does not generate images here.", category="request",
                            recoverable=False, suggested_actions=("use_local_diffusion",), provider_id=self.id)

    def _require_vision(self, model: str) -> None:
        modalities, reported = self.model_modalities(model)
        if reported and Modality.VISION.value not in modalities:
            raise ProviderError("UNSUPPORTED_TASK", f"Ollama model '{model}' cannot read images. Choose a vision "
                                "model (for example llava or llama3.2-vision).", category="request",
                                recoverable=False, suggested_actions=("change_model",), provider_id=self.id,
                                model_id=model)

    def vision(self, image_path: str, prompt: str = "", *, model: str | None = None, **params: Any) -> str:
        model_id = self._model(model)
        self._require_vision(model_id)
        mime, data = cc.load_image(path=image_path)
        content = [{"type": "text", "text": prompt or "Describe this image."},
                   {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}]
        return self.chat([{"role": "user", "content": content}], model=model_id, **params)

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        from noelle.runtime.tools import execute_tool

        return execute_tool(name, arguments).to_dict()

    def health(self) -> dict[str, Any]:
        data: dict[str, Any] = {"provider_id": self.id, "is_local": True, "base_url": self.base_url,
                                "on_device": self.on_device, "configured": True, "reachable": False}
        try:
            models = self.list_models_detailed()
        except ProviderError as exc:
            data.update({"error": exc.to_dict(), "message": exc.info.message})
            return data
        data.update({"reachable": True, "models": len(models), "model_names": list(self._cached_models)})
        try:
            version = self._send("GET", "/api/version", timeout=PROBE_TIMEOUT).get("version")
            if version:
                data["version"] = str(version)
        except ProviderError:
            pass
        return data

    def cancel(self) -> None:
        """Stop this adapter's in-flight requests (a blocked stream read ends promptly)."""
        self.resilience.cancel()

    def test_connection(self) -> tuple[bool, str]:
        """``(ok, message)`` for Settings › AI Providers; never raises."""
        info = self.health()
        if not info.get("reachable"):
            return False, str(info.get("message") or "Ollama is not reachable.")
        count = int(info.get("models") or 0)
        version = f" {info['version']}" if info.get("version") else ""
        models = "1 model" if count == 1 else f"{count} models"
        return True, f"Ollama{version} is running ({models} installed)."

    def capabilities(self) -> StrictCapabilities:
        return StrictCapabilities(chat=True, streaming=True, vision=True, audio_input=False, audio_output=False,
                                  tools=False, embedding=True, image_generation=False, is_local=True,
                                  models=tuple(self._cached_models),
                                  extra={"model_dependent": ["vision"], "base_url": self.base_url})

    # ------------------------------------------------------------ workflow layer
    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider_id=self.id, display_name=self.name, is_local=True,
                                    modalities={Modality.LLM.value, Modality.VISION.value, Modality.EMBEDDING.value},
                                    supported_models=list(self._cached_models), supports_streaming=True,
                                    supports_json_schema=True, max_context_window=128_000)

    def estimate_cost(self, request: NodeRequest) -> float:
        return 0.0

    def execute(self, request: NodeRequest) -> NodeResponse:
        start = time.perf_counter()
        modality = request.modality_str
        model = (request.model or self.default_model or "").strip()
        try:
            model = self._model(model)
            if modality == Modality.EMBEDDING.value:
                texts = list(request.texts or [request.prompt])
                vectors, info = self._embed(texts, model)
                return self._response(vectors, info, start, model, raw={"dimension": len(vectors[0])})
            if modality not in (Modality.LLM.value, Modality.VISION.value):
                raise ProviderError("UNSUPPORTED_TASK", f"Ollama cannot run '{modality}' nodes.", category="request",
                                    recoverable=False, suggested_actions=("change_provider",), provider_id=self.id,
                                    model_id=model)
            content: list[dict[str, Any]] = [{"type": "text", "text": request.prompt or (
                "Describe this image." if request.image_bytes or request.image_path else "")}]
            if request.image_bytes or request.image_path:
                self._require_vision(model)
                mime, data = cc.load_image(data=request.image_bytes, path=request.image_path)
                content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
            messages = [{"role": "user", "content": content}]
            params: dict[str, Any] = {"temperature": request.temperature, "max_tokens": request.max_tokens}
            params.update({k: v for k, v in (request.extra or {}).items() if k in ("top_p", "context_limit", "seed")})
            body = self._chat_body(model, self._messages(messages, request.system_prompt), params,
                                   stream=bool(request.stream))
            if request.stream:
                timing: dict[str, float] = {}
                text = "".join(self._stream(body, model, timing))
                info = dict(self.last_metrics)
                raw = {"streamed": True, **({"ttft_ms": round(timing["ttft_ms"], 2)} if "ttft_ms" in timing else {})}
            else:
                data = self._send("POST", "/api/chat", body=body, model=model, retry=True)
                info = self._metrics(data, (time.perf_counter() - start) * 1000.0, model)
                message = data.get("message") or {}
                text = str(message.get("content") or "") if isinstance(message, Mapping) else ""
                raw = {"streamed": False}
            return self._response(text, info, start, model, raw=raw)
        except ProviderError as exc:
            log.info("ollama request failed: code=%s", exc.code)
            return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=(time.perf_counter() - start) * 1000),
                                provider_id=self.id, model_id=model, is_error=True, error_message=exc.info.message,
                                raw_payload={"error": exc.to_dict()})
        except Exception as exc:  # noqa: BLE001 - adapters report failures, they never raise from execute()
            log.warning("ollama execution failure: %s", type(exc).__name__)
            return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=(time.perf_counter() - start) * 1000),
                                provider_id=self.id, model_id=model, is_error=True,
                                error_message=f"Ollama request failed: {type(exc).__name__}")

    def _response(self, output: Any, info: Mapping[str, Any], start: float, model: str, *,
                  raw: dict[str, Any]) -> NodeResponse:
        latency_ms = (time.perf_counter() - start) * 1000.0
        compute_ms = float(info.get("compute_ms") or 0.0)
        telemetry = TelemetryRecord(latency_ms=latency_ms, cost_usd=0.0,
                                    input_tokens=int(info.get("input_tokens") or 0),
                                    output_tokens=int(info.get("output_tokens") or 0),
                                    tokens_per_second=float(info.get("tokens_per_second") or 0.0),
                                    compute_ms=compute_ms,
                                    network_transfer_ms=max(latency_ms - compute_ms, 0.0) if compute_ms else 0.0)
        return NodeResponse(output=output, telemetry=telemetry, provider_id=self.id,
                            model_id=str(info.get("model") or model),
                            raw_payload={**raw, "load_ms": info.get("load_ms"), "done_reason": info.get("done_reason")})
