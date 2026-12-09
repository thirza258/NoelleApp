"""Cloud and hybrid providers.

``CloudProvider`` presents OpenAI, OpenRouter, Anthropic and Google Gemini behind the
same contract as the local worker. ``HybridProvider`` routes per task and only falls back
to the cloud when the caller supplied a consent callback (or explicitly allowed it); it
never sends data silently and never mixes partial local output with a cloud answer.

Cloud routing is decided once, before any data is sent, from the model id and the keys
that exist: ``claude-*``/``anthropic/*`` go to Anthropic and ``gemini-*``/``google/gemini-*``
to Gemini when their keys are configured, otherwise to the OpenRouter spelling of the same
model. A provider never receives an id from another provider's catalogue, and a failed
cloud call is never retried on a different provider (consent names one destination).

No silent switching: when the requested model cannot be served as asked (another vendor's
model without its key, or a local Hugging Face repo id that OpenRouter does not list), the
route is a *substitution*. It is only used after the consent callback approved it, naming
the substitute (on the fallback path the fallback prompt already names it). Without a
consent callback the call fails with ``MODEL_NOT_FOUND``; a refusal fails with
``CONSENT_DENIED``. Nothing is sent before that decision. ``last_metrics`` records which
provider and model answered, plus any substitution (``substituted_from``,
``substituted_to``, ``reason``) or local->cloud fallback (``fallback_from``,
``fallback_reason``).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping

from noelle.providers.anthropic_provider import AnthropicProvider
from noelle.providers.credentials import has_api_key
from noelle.providers.gemini_provider import GeminiProvider
from noelle.providers.model_ids import (
    direct_model_id,
    is_gemini_model,
    is_openai_model,
    model_family,
    openrouter_model_id,
)
from noelle.providers.openai_provider import OpenAIProvider
from noelle.providers.openrouter_provider import OpenRouterProvider
from noelle.providers.provider import AsyncProviderMixin, ProviderCapabilities, ProviderError
from noelle.providers.resilience import cancelled_error, shared_health

log = logging.getLogger("noelle.providers.hybrid")

FALLBACK_CODES = frozenset({"MODEL_NOT_FOUND", "DEPENDENCY_MISSING", "UNSUPPORTED", "UNSUPPORTED_LIBRARY",
                            "NEEDS_NEWER_RUNTIME", "REMOTE_CODE_BLOCKED", "LOAD_FAILED", "INTERNAL", "OOM",
                            "WORKER_CRASHED", "WORKER_NOT_READY", "WORKER_UNAVAILABLE", "TIMEOUT",
                            "MODEL_REQUIRED", "WORKER_UNRESPONSIVE", "BUSY", "MODEL_INCOMPLETE"})

DEFAULT_POLICY: dict[str, str] = {
    "chat": "local", "vision": "local", "embedding": "local", "tts": "local", "stt": "local",
    "image_generation": "local", "fallback": "cloud",
}


DEFAULT_CLOUD_MODEL = "claude-opus-5-5"
DESTINATION_LABELS = {"openai": "OpenAI", "openrouter": "OpenRouter", "anthropic": "Anthropic",
                      "gemini": "Google Gemini"}
OPENAI_CHAT_DEFAULT = "gpt-4o-mini"
OPENAI_DEFAULTS = {"stt": "whisper-1", "tts": "tts-1", "embedding": "text-embedding-3-small"}

Consent = Callable[[str, str], bool]


def _openai_model(model: str | None) -> bool:
    return is_openai_model(model)


@dataclass(frozen=True)
class CloudRoute:
    """Where a cloud request goes, decided before any data is sent."""

    provider: Any
    model_id: str | None
    requested: str | None = None
    modality: str = "chat"
    substituted: bool = False
    reason: str = ""

    @property
    def provider_id(self) -> str:
        return str(getattr(self.provider, "id", "cloud"))

    @property
    def label(self) -> str:
        """``Anthropic (claude-opus-5-5)`` - the destination named in consent prompts."""
        name = DESTINATION_LABELS.get(self.provider_id, str(getattr(self.provider, "name", "cloud")))
        return f"{name} ({self.model_id})" if self.model_id else name

    def metrics(self) -> dict[str, Any]:
        data: dict[str, Any] = {"route": "cloud", "provider_id": self.provider_id, "model_id": self.model_id,
                                "requested_model": self.requested}
        if self.substituted:
            data.update({"substituted_from": self.requested, "substituted_to": self.model_id,
                         "reason": self.reason})
        return data


def confirm_substitution(route: CloudRoute, consent: Consent | None) -> None:
    """Allow a substituted route only with consent; raises when nobody can approve it or it was refused."""
    if not route.substituted:
        return
    if consent is None:
        raise ProviderError("MODEL_NOT_FOUND", f"{route.reason}. Noelle does not switch to {route.label} without "
                            "asking; choose a model a configured provider offers.", category="request",
                            recoverable=False, suggested_actions=("change_model", "configure_api_key"),
                            provider_id=route.provider_id, model_id=route.requested)
    if not consent(route.reason, route.label):
        raise ProviderError("CONSENT_DENIED", f"Nothing was sent: you declined to use {route.label} instead of "
                            f"'{route.requested}'.", category="privacy", recoverable=False,
                            suggested_actions=("change_model",), provider_id=route.provider_id,
                            model_id=route.requested)
    log.info("substitution approved: %s -> %s", route.requested, route.label)


def _discovered_openrouter_models() -> list[str] | None:
    """OpenRouter ids from the cached discovery matrix (never the network); None when not discovered."""
    try:
        from noelle.providers.discovery import current_matrix

        entry = current_matrix().entry("openrouter")
    except Exception:  # noqa: BLE001 - routing must work without a catalogue
        log.debug("OpenRouter catalogue unavailable", exc_info=True)
        return None
    if entry is None or not entry.live:
        return None
    return [str(info.id).strip() for info in entry.models]


def _catalogue_match(model: str, catalogue: list[str]) -> str | None:
    """The catalogue's spelling of ``model`` (ids compare case-insensitively)."""
    wanted = model.strip().lower()
    for item in catalogue:
        if str(item).strip().lower() == wanted:
            return str(item).strip()
    return None


class CloudProvider(AsyncProviderMixin):
    id = "cloud"
    name = "Cloud AI Gateway"
    is_local = False

    def __init__(self, *, openai: OpenAIProvider | None = None, openrouter: OpenRouterProvider | None = None,
                 anthropic: AnthropicProvider | None = None, gemini: GeminiProvider | None = None,
                 default_model: str = DEFAULT_CLOUD_MODEL, consent: Consent | None = None) -> None:
        # Default adapters share one breaker / rejected-key record per provider across the
        # app (a CloudProvider is created for every chat request).
        self.openai = openai or OpenAIProvider(health=shared_health("openai", "OpenAI"))
        self.openrouter = openrouter or OpenRouterProvider(health=shared_health("openrouter", "OpenRouter"))
        self.anthropic = anthropic or AnthropicProvider(health=shared_health("anthropic", "Anthropic"))
        self.gemini = gemini or GeminiProvider(health=shared_health("gemini", "Gemini"))
        self.default_model = default_model
        self.consent = consent
        self._last: CloudRoute | None = None
        self._extra_metrics: dict[str, Any] = {}

    # ------------------------------------------------------------------ routing
    def openrouter_match(self, model: str, *, strict: bool = False) -> str | None:
        """OpenRouter's id for ``model`` (its catalogue spelling), or None when it does not offer it.

        Checked against the adapter's live model list, then the cached discovery matrix
        (never the network), then the adapter's built-in list. ``strict`` (ids that come from
        the local model picker) requires a catalogue hit; otherwise a lowercase
        ``vendor/model`` id is accepted unverified (OpenRouter ids are lowercase, Hugging
        Face repo ids rarely are).
        """
        live = [str(item) for item in (getattr(self.openrouter, "_cached_models", None) or [])]
        if live:
            return _catalogue_match(model, live)
        discovered = _discovered_openrouter_models()
        if discovered is not None:
            return _catalogue_match(model, discovered)
        caps = getattr(self.openrouter, "get_capabilities", None)
        try:
            static = [str(item) for item in caps().supported_models] if callable(caps) else []
        except Exception:  # noqa: BLE001
            static = []
        found = _catalogue_match(model, static)
        if found is not None:
            return found
        clean = model.strip()
        return clean if not strict and "/" in clean and clean == clean.lower() else None

    def openrouter_offers(self, model: str, *, strict: bool = False) -> bool:
        """Whether OpenRouter serves ``model`` (see :meth:`openrouter_match`)."""
        return self.openrouter_match(model, strict=strict) is not None

    def _substitute(self) -> tuple[Any, str] | None:
        """A configured provider's own default model (never an id from another catalogue)."""
        if has_api_key("anthropic"):
            return self.anthropic, str(getattr(self.anthropic, "default_model", DEFAULT_CLOUD_MODEL))
        if has_api_key("gemini"):
            return self.gemini, str(getattr(self.gemini, "default_model", "gemini-4-hydrogen"))
        if has_api_key("openai"):
            return self.openai, OPENAI_CHAT_DEFAULT
        if has_api_key("openrouter"):
            return self.openrouter, openrouter_model_id(self.default_model)
        return None

    def plan(self, model: str | None, *, modality: str = "chat", strict_catalogue: bool = False) -> CloudRoute:
        """The route for ``model`` (a substitution is flagged, never applied here); no data is sent."""
        requested = str(model).strip() if model and str(model).strip() else None
        if modality in ("stt", "tts") or (modality == "embedding" and not is_gemini_model(model)):
            if not has_api_key("openai"):
                raise ProviderError("MISSING_API_KEY", "OpenAI is required for this modality.",
                                    category="auth", recoverable=False,
                                    suggested_actions=("configure_api_key",), provider_id="openai")
            if requested is None or is_openai_model(requested):
                return CloudRoute(self.openai, requested, requested, modality)
            return CloudRoute(self.openai, OPENAI_DEFAULTS.get(modality, OPENAI_CHAT_DEFAULT), requested, modality,
                              substituted=True, reason=f"OpenAI does not offer '{requested}' for {modality}")
        if modality == "embedding":  # an explicit Gemini embedding model
            if not has_api_key("gemini"):
                raise ProviderError("MISSING_API_KEY", "A Gemini API key is required for this embedding model.",
                                    category="auth", recoverable=False,
                                    suggested_actions=("configure_api_key",), provider_id="gemini")
            return CloudRoute(self.gemini, direct_model_id(str(model)), requested, modality)

        target = requested or self.default_model
        family = model_family(target)
        if family == "openai":
            return CloudRoute(self.openai, target, requested, modality)
        if family == "anthropic":
            if has_api_key("anthropic"):
                return CloudRoute(self.anthropic, direct_model_id(target), requested, modality)
            if has_api_key("openrouter"):
                return CloudRoute(self.openrouter, openrouter_model_id(target), requested, modality)
            why = f"'{target}' needs an Anthropic or OpenRouter API key"
        elif family == "gemini":
            if has_api_key("gemini"):
                return CloudRoute(self.gemini, direct_model_id(target), requested, modality)
            if has_api_key("openrouter"):
                return CloudRoute(self.openrouter, openrouter_model_id(target), requested, modality)
            why = f"'{target}' needs a Gemini or OpenRouter API key"
        elif has_api_key("openrouter"):
            listed = self.openrouter_match(target, strict=strict_catalogue)
            if listed is not None:
                return CloudRoute(self.openrouter, listed, requested, modality)
            why = f"OpenRouter does not list '{target}' (a local model id is not sent to the cloud)"
        else:
            why = f"No configured cloud provider offers '{target}'"
        substitute = self._substitute()
        if substitute is None:
            raise ProviderError("NO_CLOUD_PROVIDER", "No cloud API key is configured.", category="auth",
                                recoverable=False, suggested_actions=("configure_api_key",))
        provider, model_id = substitute
        # Without an explicit model the provider's default is not a substitution.
        return CloudRoute(provider, model_id, requested, modality, substituted=requested is not None, reason=why)

    def _route(self, model: str | None, *, modality: str = "chat") -> tuple[Any, str | None]:
        """``(provider, model id from that provider's catalogue)``, decided before any data is sent."""
        route = self.plan(model, modality=modality)
        return route.provider, route.model_id

    def _pick(self, model: str | None, *, modality: str = "chat") -> Any:
        return self._route(model, modality=modality)[0]

    def destination(self, model: str | None = None, *, modality: str = "chat") -> str:
        """Human-readable destination for the consent prompt, e.g. ``Anthropic (claude-opus-5-5)``."""
        try:
            return self.plan(model, modality=modality).label
        except ProviderError:
            return "a cloud provider (none is configured)"

    def _approved(self, model: str | None, modality: str) -> CloudRoute:
        route = self.plan(model, modality=modality)
        confirm_substitution(route, self.consent)
        return route

    def _use(self, route: CloudRoute | None, model: str | None, modality: str) -> CloudRoute:
        route = route if route is not None else self._approved(model, modality)
        self._last = route
        self._extra_metrics = {}
        return route

    # ------------------------------------------------------------------ calls
    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, route: CloudRoute | None = None,
             **params: Any) -> str:
        """``route`` is an already approved :meth:`plan` result (used by :class:`HybridProvider`)."""
        route = self._use(route, model, "chat")
        return route.provider.chat(messages, model=route.model_id, **params)

    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
                    route: CloudRoute | None = None, **params: Any) -> Iterator[str]:
        route = self._use(route, model, "chat")
        yield from route.provider.stream_chat(messages, model=route.model_id, **params)

    def embed(self, texts: list[str], *, model: str | None = None, route: CloudRoute | None = None,
              **params: Any) -> list[list[float]]:
        route = self._use(route, model, "embedding")
        return route.provider.embed(texts, model=route.model_id, **params)

    def transcribe(self, audio_path: str, *, model: str | None = None, language: str | None = None,
                   route: CloudRoute | None = None, **params: Any) -> dict[str, Any]:
        route = self._use(route, model, "stt")
        return route.provider.transcribe(audio_path, model=route.model_id, language=language, **params)

    def synthesize(self, text: str, *, model: str | None = None, voice: int | str = "alloy",
                   route: CloudRoute | None = None, **params: Any) -> dict[str, Any]:
        route = self._use(route, model, "tts")
        return route.provider.synthesize(text, model=route.model_id, voice=voice, **params)

    def generate_image(self, prompt: str, *, model: str | None = None, **params: Any) -> dict[str, Any]:
        raise ProviderError("UNSUPPORTED_TASK", "No cloud image provider is configured.", category="request",
                            suggested_actions=("use_local_diffusion",))

    def vision(self, image_path: str, prompt: str = "", *, model: str | None = None,
               route: CloudRoute | None = None, **params: Any) -> str:
        route = self._use(route, model, "vision")
        return route.provider.vision(image_path, prompt, model=route.model_id, **params)

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        from noelle.runtime.tools import execute_tool

        return execute_tool(name, arguments).to_dict()

    def cancel(self) -> None:
        """Stop the in-flight call of the adapter last routed to (all adapters when none was)."""
        targets = [self._last.provider] if self._last is not None else \
            [self.openai, self.openrouter, self.anthropic, self.gemini]
        for target in targets:
            cancel = getattr(target, "cancel", None)
            if callable(cancel):
                try:
                    cancel()
                except Exception:  # noqa: BLE001 - cancellation is best effort
                    log.debug("cloud cancel failed", exc_info=True)

    @property
    def last_metrics(self) -> dict[str, Any]:
        """The answering adapter's metrics plus the route (provider, model, any substitution)."""
        route = self._last
        if route is None:
            return dict(self._extra_metrics)
        base = getattr(route.provider, "last_metrics", None)
        data = dict(base) if isinstance(base, Mapping) else {}
        data.update(route.metrics())
        data.update(self._extra_metrics)
        return data

    @last_metrics.setter
    def last_metrics(self, value: Mapping[str, Any] | None) -> None:
        self._last = None
        self._extra_metrics = dict(value or {})

    def health(self) -> dict[str, Any]:
        circuits: dict[str, Any] = {}
        for adapter in (self.openai, self.openrouter, self.anthropic, self.gemini):
            resilience = getattr(adapter, "resilience", None)
            if resilience is not None:
                circuits[str(getattr(adapter, "id", ""))] = resilience.snapshot()
        return {"provider_id": self.id, "is_local": False,
                "openai": has_api_key("openai"), "openrouter": has_api_key("openrouter"),
                "anthropic": has_api_key("anthropic"), "gemini": has_api_key("gemini"), "circuits": circuits}

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(chat=True, streaming=True, vision=True, audio_input=has_api_key("openai"),
                                    audio_output=has_api_key("openai"), tools=True,
                                    embedding=has_api_key("openai") or has_api_key("gemini"),
                                    image_generation=False, is_local=False,
                                    models=(self.default_model, "gpt-4o-mini", "deepseek/deepseek-chat"))


class HybridProvider(AsyncProviderMixin):
    """Local-first router with explicit, consented cloud fallback."""

    id = "hybrid"
    name = "Hybrid (Local + Cloud)"
    is_local = False

    def __init__(self, local: Any, cloud: CloudProvider | None = None, *,
                 policy: Mapping[str, str] | None = None, local_only: bool = False,
                 consent: Callable[[str, str], bool] | None = None) -> None:
        self.local = local
        self.cloud = cloud or CloudProvider()
        self.policy = {**DEFAULT_POLICY, **dict(policy or {})}
        self.local_only = bool(local_only)
        self.consent = consent
        self.last_route = "local"
        self.last_reason = ""
        self.last_error: ProviderError | None = None
        self._active: Any = None
        self._cancel = threading.Event()
        self._route_metrics: dict[str, Any] = {}

    @property
    def indicator(self) -> str:
        return "local" if self.last_route == "local" else "cloud"

    def _destination(self, model: str | None, modality: str) -> str:
        describe = getattr(self.cloud, "destination", None)
        if callable(describe):
            try:
                return str(describe(model, modality=modality))
            except Exception:  # noqa: BLE001 - the consent prompt must still be shown
                log.debug("could not resolve the cloud destination", exc_info=True)
        return "OpenAI / OpenRouter"  # custom cloud objects without destination()

    def _plan(self, model: str | None, modality: str) -> CloudRoute | None:
        """The cloud route for a model id from the local picker (strict catalogue check)."""
        plan = getattr(self.cloud, "plan", None)
        if not callable(plan):
            return None  # a custom cloud object routes by itself
        return plan(model, modality=modality, strict_catalogue=True)

    def _direct_route(self, model: str | None, task: str) -> CloudRoute | None:
        """Policy sends ``task`` straight to the cloud: a substitute needs consent (nothing is sent before)."""
        route = self._plan(model, task)
        if route is not None:
            confirm_substitution(route, self.consent)
        return route

    def _fallback_route(self, error: ProviderError, model: str | None,
                        modality: str) -> tuple[bool, CloudRoute | None]:
        """``(allowed, route)`` for a local failure; one consent prompt names the actual destination."""
        if self.local_only or self.policy.get("fallback") == "none":
            return False, None
        if error.code not in FALLBACK_CODES:
            return False, None
        if self.consent is None:
            return False, None
        route: CloudRoute | None = None
        try:
            route = self._plan(model, modality)
        except ProviderError:
            log.debug("no cloud route for the fallback", exc_info=True)  # the cloud call reports it
        destination = route.label if route is not None else self._destination(model, modality)
        return bool(self.consent(error.info.message, destination)), route

    def _may_fallback(self, error: ProviderError, model: str | None = None, modality: str = "chat") -> bool:
        return self._fallback_route(error, model, modality)[0]

    def _note(self, route: str, reason: str, error: ProviderError | None = None, *,
              cloud_route: CloudRoute | None = None) -> None:
        self.last_route = route
        self.last_reason = reason
        self.last_error = error
        metrics: dict[str, Any] = {"route": route, "route_reason": reason}
        if route == "cloud" and error is not None:
            metrics.update({"fallback_from": "local", "fallback_reason": error.code})
        if cloud_route is not None:
            metrics.update(cloud_route.metrics())
        self._route_metrics = metrics

    def _begin(self) -> None:
        self._cancel.clear()
        self._active = None
        self._route_metrics = {}

    def _prefers_cloud(self, task: str) -> bool:
        return self.policy.get(task, "local") == "cloud" and not self.local_only

    def _cloud_kwargs(self, route: CloudRoute | None, kwargs: dict[str, Any]) -> dict[str, Any]:
        if self._cancel.is_set():
            raise cancelled_error("cloud")
        self._active = self.cloud
        return {**kwargs, "route": route} if route is not None else kwargs

    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> str:
        self._begin()
        if self._prefers_cloud("chat"):
            route = self._direct_route(model, "chat")
            self._note("cloud", "policy: cloud preferred", cloud_route=route)
            return self.cloud.chat(messages, **self._cloud_kwargs(route, {"model": model, **params}))
        try:
            self._active = self.local
            text = self.local.chat(messages, model=model, **params)
            self._note("local", "local runtime")
            return text
        except ProviderError as error:
            allowed, route = self._fallback_route(error, model, "chat")
            if not allowed:
                self._note("local", "local failed; fallback denied", error)
                raise
            self._note("cloud", f"cloud fallback: {error.code}", error, cloud_route=route)
        return self.cloud.chat(messages, **self._cloud_kwargs(route, {"model": model, **params}))

    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
                    **params: Any) -> Iterator[str]:
        self._begin()
        if self._prefers_cloud("chat"):
            route = self._direct_route(model, "chat")
            self._note("cloud", "policy: cloud preferred", cloud_route=route)
            yield from self.cloud.stream_chat(messages, **self._cloud_kwargs(route, {"model": model, **params}))
            return
        yielded = False
        try:
            self._active = self.local
            for token in self.local.stream_chat(messages, model=model, **params):
                yielded = True
                yield token
            self._note("local", "local runtime")
            return
        except ProviderError as error:
            allowed, route = (False, None) if yielded else self._fallback_route(error, model, "chat")
            if not allowed:
                self._note("local", "local failed after streaming; fallback denied", error)
                raise
            self._note("cloud", f"cloud fallback: {error.code}", error, cloud_route=route)
        yield from self.cloud.stream_chat(messages, **self._cloud_kwargs(route, {"model": model, **params}))

    def _route(self, task: str, method: str, *args: Any, **kwargs: Any) -> Any:
        self._begin()
        model = kwargs.get("model")
        if self._prefers_cloud(task):
            route = self._direct_route(model, task)
            self._note("cloud", f"policy: {task} on cloud", cloud_route=route)
            return getattr(self.cloud, method)(*args, **self._cloud_kwargs(route, kwargs))
        try:
            self._active = self.local
            result = getattr(self.local, method)(*args, **kwargs)
            self._note("local", f"{task} on local runtime")
            return result
        except ProviderError as error:
            allowed, route = self._fallback_route(error, model, task)
            if not allowed:
                self._note("local", f"{task} failed; fallback denied", error)
                raise
            self._note("cloud", f"cloud fallback: {error.code}", error, cloud_route=route)
        return getattr(self.cloud, method)(*args, **self._cloud_kwargs(route, kwargs))

    def embed(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return self._route("embedding", "embed", texts, **kwargs)

    def transcribe(self, audio_path: str, **kwargs: Any) -> dict[str, Any]:
        return self._route("stt", "transcribe", audio_path, **kwargs)

    def synthesize(self, text: str, **kwargs: Any) -> dict[str, Any]:
        return self._route("tts", "synthesize", text, **kwargs)

    def vision(self, image_path: str, prompt: str = "", **kwargs: Any) -> str:
        return self._route("vision", "vision", image_path, prompt, **kwargs)

    def generate_image(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        self._note("local", "image generation is local-only")
        return self.local.generate_image(prompt, **kwargs)

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        return self.local.execute_tool(name, arguments)

    def cancel(self) -> None:
        """Stop the active request: the local runtime's, or the cloud stream's (its response is closed)."""
        self._cancel.set()
        target = self._active if self._active is not None else (
            self.cloud if self.last_route == "cloud" else self.local)
        cancel = getattr(target, "cancel", None)
        if callable(cancel):
            try:
                cancel()
            except Exception:  # noqa: BLE001 - cancellation is best effort
                log.debug("hybrid cancel failed", exc_info=True)

    @property
    def last_metrics(self) -> dict[str, Any]:
        """Metrics of the backend that answered plus the route, fallback and substitution details."""
        target = self.cloud if self.last_route == "cloud" else self.local
        base = getattr(target, "last_metrics", None)
        data = dict(base) if isinstance(base, Mapping) else {}
        data.update(self._route_metrics)
        return data

    @last_metrics.setter
    def last_metrics(self, value: Mapping[str, Any] | None) -> None:
        self._route_metrics = dict(value or {})

    def health(self) -> dict[str, Any]:
        local = self.local.health() if hasattr(self.local, "health") else {}
        return {"provider_id": self.id, "local": local, "cloud": self.cloud.health(),
                "route": self.last_route, "reason": self.last_reason, "local_only": self.local_only}

    def capabilities(self) -> ProviderCapabilities:
        local = self.local.capabilities()
        return ProviderCapabilities(chat=True, streaming=True, vision=local.vision, audio_input=local.audio_input,
                                    audio_output=local.audio_output, tools=local.tools,
                                    embedding=local.embedding, image_generation=local.image_generation,
                                    speculative_decoding=local.speculative_decoding, is_local=False,
                                    models=local.models)


def hybrid_from_settings(settings: Any, local: Any, *, consent: Callable[[str, str], bool] | None = None,
                         cloud: CloudProvider | None = None) -> HybridProvider:
    policy = {
        "chat": str(settings.get("providers.chat", "local")),
        "vision": str(settings.get("providers.vision", "local")),
        "embedding": str(settings.get("providers.embedding", "local")),
        "tts": str(settings.get("providers.tts", "local")),
        "stt": str(settings.get("providers.stt", "local")),
        "image_generation": str(settings.get("providers.image_generation", "local")),
        "fallback": "none" if settings.get("privacy.local_only", False) else
                    ("cloud" if settings.get("cloud_fallback.enabled", False) else "none"),
    }
    return HybridProvider(local, cloud, policy=policy, local_only=bool(settings.get("privacy.local_only", False)),
                          consent=consent)
