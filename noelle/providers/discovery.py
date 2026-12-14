"""Dynamic provider capability discovery (PRD §3).

Builds the live Provider x Modality matrix the workflow canvas, the inspector and the runner
validate against:

* **Static base** -- what each adapter in this app can execute (the PRD §3 table, narrowed to
  what Noelle's adapters implement: e.g. OpenRouter embeddings and OpenAI image generation are
  not wired, so those cells are *unsupported*). Unknown providers (plugins, test fakes) are
  derived from their declared ``get_capabilities().modalities``. No I/O.
* **Local environment scan** -- engines the model runtime can use (the worker's reported
  runtime facts when available, otherwise a scan of this Python environment). Only the worker's
  own facts can mark a local cell unsupported; a shell scan is informational, because the
  worker may run in a separate environment.
* **Live model lists** -- Ollama ``/api/tags`` (+ ``/api/show`` capabilities), OpenRouter
  ``/models`` (with input/output modalities), OpenAI ``/models``, Anthropic and Gemini model
  lists. Cloud providers are queried only when an API key exists **and** ``privacy.local_only``
  is off; a LAN Ollama server is skipped in Local-only mode too.

Results are cached as JSON under ``NOELLE_HOME/cache`` with a TTL (``discovery.cache_ttl_s``).
Any failure degrades that provider to its static capabilities. Nothing here runs on the GUI
thread by itself: callers submit :meth:`DiscoveryService.refresh` to a task thread. API keys and
prompts are never logged or cached.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import httpx

from noelle.app.i18n import tr
from noelle.providers.provider import ProviderError

log = logging.getLogger("noelle.providers.discovery")

SUPPORTED = "supported"
MODEL_DEPENDENT = "model-dependent"
UNSUPPORTED = "unsupported"

MODALITIES: tuple[str, ...] = ("llm", "vision", "embedding", "stt", "tts", "diffusion")
MODALITY_LABELS: dict[str, str] = {
    "llm": "text generation", "vision": "vision", "embedding": "embeddings", "stt": "speech to text",
    "tts": "text to speech", "diffusion": "image generation", "rag": "retrieval",
}
CELL_LABELS: dict[str, str] = {SUPPORTED: "Supported", MODEL_DEPENDENT: "Depends on the model",
                               UNSUPPORTED: "Not supported"}

#: ``Alternative.note`` of a provider that still needs an API key (data; ``Alternative.label`` translates it).
_NEEDS_KEY = "needs an API key"

CACHE_VERSION = 1
DEFAULT_TTL_S = 3600.0
FETCH_TIMEOUT = httpx.Timeout(15.0, connect=3.0)

_S, _M, _U = SUPPORTED, MODEL_DEPENDENT, UNSUPPORTED
#: What each adapter in this app can execute (PRD §3, narrowed to the implemented adapters).
STATIC_MATRIX: dict[str, dict[str, str]] = {
    "local": {"llm": _S, "vision": _S, "embedding": _S, "stt": _S, "tts": _S, "diffusion": _S},
    "ollama": {"llm": _S, "vision": _M, "embedding": _S, "stt": _U, "tts": _U, "diffusion": _U},
    "openai": {"llm": _S, "vision": _S, "embedding": _S, "stt": _S, "tts": _S, "diffusion": _U},
    "openrouter": {"llm": _S, "vision": _M, "embedding": _U, "stt": _U, "tts": _U, "diffusion": _U},
    "anthropic": {"llm": _S, "vision": _S, "embedding": _U, "stt": _U, "tts": _U, "diffusion": _U},
    "gemini": {"llm": _S, "vision": _S, "embedding": _S, "stt": _U, "tts": _U, "diffusion": _U},
}
#: Why an otherwise plausible cell is unsupported here.
ADAPTER_NOTES: dict[tuple[str, str], str] = {
    ("openai", "diffusion"): "Image generation is not available through Noelle's OpenAI connection yet.",
    ("openrouter", "embedding"): "Embeddings are not available through Noelle's OpenRouter connection.",
    ("openrouter", "diffusion"): "Image generation is not available through Noelle's OpenRouter connection.",
    ("ollama", "stt"): "Ollama does not provide speech recognition.",
    ("ollama", "tts"): "Ollama does not provide speech synthesis.",
    ("anthropic", "embedding"): "Anthropic does not offer an embeddings API.",
}
#: Engines (runtime backend keys) that serve each modality on the local runtime.
LOCAL_ENGINES: dict[str, tuple[str, ...]] = {
    "llm": ("transformers", "mlx", "llama.cpp"),
    "vision": ("transformers",),
    "embedding": ("transformers", "sentence-transformers", "model2vec", "llama.cpp"),
    "stt": ("transformers", "faster-whisper"),
    "tts": ("transformers", "kokoro", "omnivoice", "stable-audio"),
    "diffusion": ("diffusers", "diffusion-single-file"),
}
ON_DEVICE_IDS = ("local", "ollama")

# The tables above are data (written to the capability cache, compared in code) and stay English.
# What a user reads -- compatibility reasons and alternative labels -- is translated when it is built,
# through these lookups (called on use, never at import: the CLI and the worker import this module).
_MODALITY_TEXT: dict[str, Callable[[], str]] = {
    "llm": lambda: tr("provider_discovery.modality_llm", "text generation"),
    "vision": lambda: tr("provider_discovery.modality_vision", "vision"),
    "embedding": lambda: tr("provider_discovery.modality_embedding", "embeddings"),
    "stt": lambda: tr("provider_discovery.modality_stt", "speech to text"),
    "tts": lambda: tr("provider_discovery.modality_tts", "text to speech"),
    "diffusion": lambda: tr("provider_discovery.modality_diffusion", "image generation"),
    "rag": lambda: tr("provider_discovery.modality_rag", "retrieval"),
}
_ADAPTER_NOTE_TEXT: dict[tuple[str, str], Callable[[], str]] = {
    ("openai", "diffusion"): lambda: tr("provider_discovery.note_openai_diffusion",
                                        "Image generation is not available through Noelle's OpenAI connection yet."),
    ("openrouter", "embedding"): lambda: tr("provider_discovery.note_openrouter_embedding",
                                            "Embeddings are not available through Noelle's OpenRouter connection."),
    ("openrouter", "diffusion"): lambda: tr("provider_discovery.note_openrouter_diffusion",
                                            "Image generation is not available through Noelle's OpenRouter "
                                            "connection."),
    ("ollama", "stt"): lambda: tr("provider_discovery.note_ollama_stt", "Ollama does not provide speech recognition."),
    ("ollama", "tts"): lambda: tr("provider_discovery.note_ollama_tts", "Ollama does not provide speech synthesis."),
    ("anthropic", "embedding"): lambda: tr("provider_discovery.note_anthropic_embedding",
                                           "Anthropic does not offer an embeddings API."),
}


def modality_label(modality: str) -> str:
    """A modality's name in the UI language (``MODALITY_LABELS`` keeps the English one)."""
    translate = _MODALITY_TEXT.get(modality)
    return translate() if translate is not None else MODALITY_LABELS.get(modality, modality)


def _no_engine_note(modality: str) -> str:
    """The (English, cached) note for a local modality the runtime has no engine for."""
    return (f"The model runtime has no engine for {MODALITY_LABELS[modality]}. Install one "
            "in Settings › Components.")


def _display_note(provider_id: str, modality: str, note: str) -> str:
    """A cell note in the UI language; notes this module did not write are returned unchanged."""
    if note and note == ADAPTER_NOTES.get((provider_id, modality)):
        translate = _ADAPTER_NOTE_TEXT.get((provider_id, modality))
        return translate() if translate is not None else note
    if note and modality in MODALITY_LABELS and note == _no_engine_note(modality):
        return tr("provider_discovery.note_no_local_engine", "The model runtime has no engine for {modality}. "
                  "Install one in Settings › Components.", modality=modality_label(modality))
    return note


# =========================================================================== data model
@dataclass
class ModelInfo:
    """One model a provider offers. ``reported``: modalities came from the provider itself."""

    id: str
    modalities: tuple[str, ...] = ()
    context_length: int | None = None
    reported: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "modalities": list(self.modalities), "context_length": self.context_length,
                "reported": self.reported}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelInfo:
        context = data.get("context_length")
        return cls(id=str(data.get("id") or ""), modalities=tuple(str(m) for m in data.get("modalities") or ()),
                   context_length=int(context) if isinstance(context, (int, float)) and context > 0 else None,
                   reported=bool(data.get("reported")))


@dataclass
class ProviderEntry:
    """One provider's row: a status per modality plus its models."""

    provider_id: str
    name: str
    is_local: bool
    cells: dict[str, str]
    models: list[ModelInfo] = field(default_factory=list)
    source: str = "static"   # static | live | cached
    status: str = "ok"       # ok | skipped | unavailable | error
    detail: str = ""         # user-facing reason for the status
    fetched_at: float = 0.0
    notes: dict[str, str] = field(default_factory=dict)  # per-modality explanation

    @property
    def live(self) -> bool:
        return self.source in ("live", "cached") and self.status == "ok"

    def cell(self, modality: str) -> str:
        return self.cells.get(modality, UNSUPPORTED)

    def model(self, model_id: str) -> ModelInfo | None:
        wanted = (model_id or "").strip()
        if not wanted:
            return None
        for info in self.models:
            if info.id == wanted:
                return info
        if self.provider_id == "ollama":
            from noelle.providers.ollama_provider import _same_model

            for info in self.models:
                if _same_model(info.id, wanted):
                    return info
        return None

    def models_for(self, modality: str | None = None) -> list[str]:
        if modality and self.cell(modality) == UNSUPPORTED:
            return []
        return [m.id for m in self.models if not modality or modality in m.modalities]

    def to_dict(self) -> dict[str, Any]:
        return {"provider_id": self.provider_id, "name": self.name, "is_local": self.is_local,
                "cells": dict(self.cells), "models": [m.to_dict() for m in self.models], "source": self.source,
                "status": self.status, "detail": self.detail, "fetched_at": self.fetched_at,
                "notes": dict(self.notes)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProviderEntry:
        return cls(provider_id=str(data.get("provider_id") or ""), name=str(data.get("name") or ""),
                   is_local=bool(data.get("is_local")),
                   cells={str(k): str(v) for k, v in (data.get("cells") or {}).items()},
                   models=[ModelInfo.from_dict(m) for m in data.get("models") or [] if isinstance(m, Mapping)],
                   source=str(data.get("source") or "static"), status=str(data.get("status") or "ok"),
                   detail=str(data.get("detail") or ""), fetched_at=float(data.get("fetched_at") or 0.0),
                   notes={str(k): str(v) for k, v in (data.get("notes") or {}).items()})


@dataclass(frozen=True)
class Compatibility:
    """Whether a provider/model can serve a modality. Only ``severity == "error"`` blocks a run."""

    severity: str  # ok | warning | error
    status: str    # the provider's cell for the modality
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.severity != "error"

    @property
    def blocking(self) -> bool:
        return self.severity == "error"


@dataclass(frozen=True)
class Alternative:
    """A compatible provider (and model) the inspector can switch a node to in one click."""

    provider_id: str
    provider_name: str
    model_id: str
    on_device: bool
    note: str = ""

    def label(self) -> str:
        """The option's text in the UI language (``note`` itself stays English: it is data)."""
        where = (tr("provider_discovery.on_this_device", "on this device") if self.on_device
                 else tr("provider_discovery.cloud", "cloud"))
        model = self.model_id or tr("provider_discovery.choose_a_model", "choose a model")
        text = f"{self.provider_name} ({where}) · {model}"
        if not self.note:
            return text
        note = tr("provider_discovery.needs_an_api_key", "needs an API key") if self.note == _NEEDS_KEY else self.note
        return f"{text} — {note}"


@dataclass
class CapabilityMatrix:
    providers: dict[str, ProviderEntry]
    created_at: float = 0.0
    environment: dict[str, Any] = field(default_factory=dict)

    def entry(self, provider_id: str) -> ProviderEntry | None:
        return self.providers.get(provider_id)

    def cell(self, provider_id: str, modality: str) -> str:
        entry = self.providers.get(provider_id)
        return entry.cell(modality) if entry is not None else UNSUPPORTED

    def models(self, provider_id: str, modality: str | None = None) -> list[str]:
        entry = self.providers.get(provider_id)
        return entry.models_for(modality) if entry is not None else []

    def check(self, provider_id: str, modality: str, model_id: str = "") -> Compatibility:
        """Can ``provider_id`` (with ``model_id``) run a ``modality`` node?

        Blocks (``error``) only when the provider is missing, the cell is unsupported, or the
        provider itself reported that this model lacks the modality. Heuristic knowledge and
        unknown models produce warnings, never blocks.
        """
        # ``reason`` is shown to the user and never stored, so it is in the UI language.
        label = modality_label(modality)
        entry = self.providers.get(provider_id)
        if entry is None:
            return Compatibility("error", UNSUPPORTED, tr("provider_discovery.provider_not_available",
                                                          "Provider '{provider}' is not available in this app.",
                                                          provider=provider_id))
        cell = entry.cell(modality)
        if cell == UNSUPPORTED:
            note = entry.notes.get(modality) or ADAPTER_NOTES.get((provider_id, modality), "")
            reason = tr("provider_discovery.cannot_run_nodes", "{provider} cannot run {modality} nodes.",
                        provider=entry.name, modality=label)
            return Compatibility("error", cell, f"{reason} {_display_note(provider_id, modality, note)}".strip())
        model = (model_id or "").strip()
        info = entry.model(model) if model else None
        if info is not None and info.modalities and modality not in info.modalities:
            supported = ", ".join(modality_label(m) for m in info.modalities)
            reason = tr("provider_discovery.model_lacks_modality", "Model '{model}' on {provider} does not support "
                        "{modality} (it supports: {supported}).", model=model, provider=entry.name, modality=label,
                        supported=supported)
            return Compatibility("error" if info.reported else "warning", cell, reason)
        if model and info is None and entry.live and entry.models:
            if provider_id == "ollama":
                return Compatibility("warning", cell, tr("provider_discovery.ollama_model_not_installed",
                                                         "'{model}' is not installed in Ollama. Download it with: "
                                                         "ollama pull {model}", model=model))
            return Compatibility("warning", cell, tr("provider_discovery.model_not_listed",
                                                     "'{model}' is not in {provider}'s model list.", model=model,
                                                     provider=entry.name))
        if cell == MODEL_DEPENDENT and info is None:
            return Compatibility("warning", cell, tr("provider_discovery.depends_on_model",
                                                     "{modality} on {provider} depends on the model; Noelle could "
                                                     "not confirm this one.", modality=label[:1].upper() + label[1:],
                                                     provider=entry.name))
        if entry.status in ("unavailable", "error") and entry.detail:
            return Compatibility("warning", cell, entry.detail)
        return Compatibility("ok", cell, "")

    def alternatives(self, modality: str, *, exclude: str | None = None, allow_cloud: bool = True,
                     limit: int = 6, settings: Any = None) -> list[Alternative]:
        """Compatible providers for ``modality``: on-device first, then cloud; ready ones before
        ones that still need an API key."""
        ready: list[Alternative] = []
        later: list[Alternative] = []
        ordered = sorted(self.providers.values(), key=lambda e: (e.provider_id not in ON_DEVICE_IDS,
                                                                 ON_DEVICE_IDS.index(e.provider_id)
                                                                 if e.provider_id in ON_DEVICE_IDS else 0))
        for entry in ordered:
            if entry.provider_id == exclude or entry.cell(modality) == UNSUPPORTED:
                continue
            on_device = provider_on_device(entry.provider_id)
            if not on_device and not allow_cloud:
                continue
            if entry.status == "unavailable":
                continue
            listed = entry.models_for(modality) if entry.models else []
            if entry.live and entry.models and not listed:
                continue  # the provider's own list shows no model for this modality
            model = listed[0] if listed else default_model(entry.provider_id, modality, settings)
            if entry.cell(modality) == MODEL_DEPENDENT and not model:
                continue
            note = ""
            if entry.status == "skipped" and "API key" in entry.detail:
                note = _NEEDS_KEY
            alternative = Alternative(entry.provider_id, entry.name, model, on_device, note)
            (later if note else ready).append(alternative)
        return (ready + later)[:limit]

    def to_dict(self) -> dict[str, Any]:
        return {"version": CACHE_VERSION, "created_at": self.created_at, "environment": dict(self.environment),
                "providers": {pid: entry.to_dict() for pid, entry in self.providers.items()}}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CapabilityMatrix:
        providers = {str(pid): ProviderEntry.from_dict(entry) for pid, entry in (data.get("providers") or {}).items()
                     if isinstance(entry, Mapping)}
        return cls(providers=providers, created_at=float(data.get("created_at") or 0.0),
                   environment=dict(data.get("environment") or {}))


# =========================================================================== helpers
def _get_settings(settings: Any = None) -> Any:
    if settings is not None:
        return settings
    from noelle.config.settings import get_settings

    return get_settings()


def _setting(settings: Any, key: str, default: Any) -> Any:
    try:
        value = _get_settings(settings).get(key, default)
    except Exception:  # noqa: BLE001 - unreadable settings use the default
        return default
    return default if value is None else value


def local_only(settings: Any = None) -> bool:
    """``privacy.local_only``; fails closed when settings cannot be read."""
    try:
        return bool(_get_settings(settings).get("privacy.local_only", False))
    except Exception:  # noqa: BLE001 - a privacy check must never let traffic through by accident
        return True


def automatic_refresh_enabled(settings: Any = None) -> bool:
    """``discovery.auto_refresh`` (default on): refresh the matrix automatically at startup."""
    return _setting(settings, "discovery.auto_refresh", True) is not False


def cache_ttl_s(settings: Any = None) -> float:
    try:
        return max(float(_setting(settings, "discovery.cache_ttl_s", DEFAULT_TTL_S)), 0.0)
    except (TypeError, ValueError):
        return DEFAULT_TTL_S


def provider_on_device(provider_id: str) -> bool:
    """True when ``provider_id`` processes data on this machine (fails closed to False).

    The local engine always does; Ollama only while its server address is a loopback address.
    """
    if provider_id == "local":
        return True
    if provider_id != "ollama":
        return False
    try:
        from noelle.providers.ollama_provider import configured_base_url, is_loopback_url
        from noelle.providers.registry import _registry

        provider = _registry.get("ollama")
        url = getattr(provider, "base_url", None) if provider is not None else None
        return is_loopback_url(url if isinstance(url, str) and url else configured_base_url())
    except Exception:  # noqa: BLE001 - unknown means "treat as egress"
        return False


def default_model(provider_id: str, modality: str, settings: Any = None) -> str:
    """A sensible model to suggest when no live list is available ("" when none is known)."""
    if provider_id == "local":
        key = {"embedding": "rag.embedding_model", "stt": "voice.asr_model", "tts": "voice.tts_model"}.get(modality)
        value = _setting(settings, key, "") if key else ""
        return str(value or "")
    if provider_id == "anthropic":
        from noelle.providers.anthropic_provider import DEFAULT_MODEL as claude

        return claude if modality in ("llm", "vision") else ""
    if provider_id == "gemini":
        from noelle.providers.gemini_provider import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL as gemini

        return {"llm": gemini, "vision": gemini, "embedding": DEFAULT_EMBEDDING_MODEL}.get(modality, "")
    return {
        "openai": {"llm": "gpt-4o-mini", "vision": "gpt-4o-mini", "embedding": "text-embedding-3-small",
                   "stt": "whisper-1", "tts": "tts-1"},
        "openrouter": {"llm": "deepseek/deepseek-chat", "vision": "anthropic/claude-3.5-sonnet"},
    }.get(provider_id, {}).get(modality, "")


def classify_openai_model(model_id: str) -> tuple[str, ...]:
    """Modalities of an OpenAI model id (heuristic: the list endpoint reports ids only)."""
    name = model_id.lower()
    if "embedding" in name:
        return ("embedding",)
    if "whisper" in name or "transcribe" in name:
        return ("stt",)
    if name.startswith("tts") or "-tts" in name:
        return ("tts",)
    if name.startswith(("dall-e", "gpt-image")):
        return ("diffusion",)
    if any(skip in name for skip in ("moderation", "realtime", "audio", "search", "computer-use")):
        return ()
    if name.startswith(("gpt-4o", "gpt-4.1", "gpt-4.5", "gpt-5", "o1", "o3", "o4", "chatgpt-4o", "gpt-4-turbo")):
        return ("llm", "vision")
    if name.startswith(("gpt-", "o", "davinci", "babbage")):
        return ("llm",)
    return ()


def classify_gemini_model(model_id: str) -> tuple[str, ...]:
    name = model_id.lower()
    if "embedding" in name:
        return ("embedding",)
    if "imagen" in name or "image-generation" in name:
        return ("diffusion",)
    if "tts" in name:
        return ("tts",)
    if name.startswith(("gemini", "gemma", "learnlm")):
        return ("llm", "vision")
    if name.startswith("aqa"):
        return ("llm",)
    return ()


def openrouter_modalities(item: Mapping[str, Any]) -> tuple[str, ...]:
    """Modalities from OpenRouter's ``architecture`` block (input/output modality lists)."""
    arch = item.get("architecture") if isinstance(item.get("architecture"), Mapping) else {}
    inputs = {str(m).lower() for m in arch.get("input_modalities") or []}
    outputs = {str(m).lower() for m in arch.get("output_modalities") or []}
    if not inputs and not outputs and isinstance(arch.get("modality"), str):
        left, _, right = arch["modality"].partition("->")
        inputs = {p.strip().lower() for p in left.split("+") if p.strip()}
        outputs = {p.strip().lower() for p in right.split("+") if p.strip()}
    if not inputs and not outputs:
        return ("llm",)
    out: list[str] = []
    if "text" in outputs:
        out.append("llm")
        if "image" in inputs:
            out.append("vision")
    if "image" in outputs:
        out.append("diffusion")
    if outputs & {"embedding", "embeddings"}:
        out.append("embedding")
    return tuple(out)


def _static_models(provider_id: str, supported: Iterable[str]) -> list[ModelInfo]:
    out = []
    for model_id in supported:
        if provider_id == "openai":
            modalities = classify_openai_model(model_id)
        elif provider_id == "gemini":
            modalities = classify_gemini_model(model_id)
        elif provider_id in ("anthropic",):
            modalities = ("llm", "vision")
        elif provider_id == "openrouter":
            modalities = ("llm",)
        else:
            modalities = ()
        out.append(ModelInfo(str(model_id), modalities, None, reported=False))
    return out


def static_entry(provider: Any) -> ProviderEntry:
    """A provider's row without any network: the static table or its declared modalities."""
    pid = str(getattr(provider, "id", "") or "")
    name = str(getattr(provider, "name", "") or pid)
    cells = dict(STATIC_MATRIX.get(pid, {}))
    supported: list[str] = []
    try:
        caps = provider.get_capabilities()
        supported = list(getattr(caps, "supported_models", []) or [])
        if not cells:
            declared = {m.value if hasattr(m, "value") else str(m) for m in getattr(caps, "modalities", set())}
            cells = {m: (SUPPORTED if m in declared else UNSUPPORTED) for m in MODALITIES}
    except Exception as exc:  # noqa: BLE001 - a broken plugin provider gets an empty row
        log.debug("capabilities unavailable for provider %s: %s", pid, type(exc).__name__)
        cells = cells or {m: UNSUPPORTED for m in MODALITIES}
    notes = {mod: text for (p, mod), text in ADAPTER_NOTES.items() if p == pid}
    return ProviderEntry(provider_id=pid, name=name, is_local=bool(getattr(provider, "is_local", False)),
                         cells=cells, models=_static_models(pid, supported), notes=notes)


def scan_local_environment(runtime_facts: Any = None) -> dict[str, Any]:
    """Engines available to the local runtime.

    ``runtime_facts`` (the worker's HELLO payload / :class:`RuntimeFacts`) is authoritative;
    without it this Python environment is scanned (informational only).
    """
    backends: dict[str, bool] = {}
    source = "shell"
    try:
        from noelle.runtime.runnability import RuntimeFacts

        facts = RuntimeFacts.from_payload(runtime_facts) if runtime_facts else None
    except Exception:  # noqa: BLE001
        facts = None
    if facts is not None and facts.backends:
        backends = dict(facts.backends)
        source = "worker"
    else:
        try:
            from noelle.runtime.capabilities import detect_backends_cached

            backends.update(detect_backends_cached())
        except Exception as exc:  # noqa: BLE001 - a failing scan just means "unknown"
            log.debug("backend scan failed: %s", type(exc).__name__)
        try:
            from noelle.runtime.native.registry import native_backends

            for key, value in native_backends().items():
                backends.setdefault(key, value)
        except Exception as exc:  # noqa: BLE001
            log.debug("native engine scan failed: %s", type(exc).__name__)
    engines = {mod: [name for name in names if backends.get(name)] for mod, names in LOCAL_ENGINES.items()}
    return {"source": source, "backends": backends, "engines": engines}


def _apply_environment(entry: ProviderEntry, environment: Mapping[str, Any]) -> None:
    """Adjust the local engine's cells from the worker's own facts (never from a shell scan)."""
    if environment.get("source") != "worker":
        return
    engines = environment.get("engines") or {}
    backends = environment.get("backends") or {}
    for modality in MODALITIES:
        available = list(engines.get(modality) or [])
        if available:
            entry.cells[modality] = SUPPORTED
        elif modality == "vision" and backends.get("llama.cpp"):
            entry.cells[modality] = MODEL_DEPENDENT
        else:
            entry.cells[modality] = UNSUPPORTED
            entry.notes[modality] = _no_engine_note(modality)


# =========================================================================== fetchers
Fetcher = Callable[["DiscoveryService", Any, httpx.Client, "str | None"], list[ModelInfo]]


def _http_failure(name: str, response: httpx.Response, key: str | None) -> ProviderError:
    from noelle.providers.cloud_common import redact

    code = {401: "UNAUTHORIZED", 403: "FORBIDDEN", 429: "RATE_LIMITED"}.get(response.status_code, "CLOUD_ERROR")
    detail = redact(response.text or "", key)[:200]
    return ProviderError(code, f"{name} returned HTTP {response.status_code} while listing models.",
                         category="cloud", detail=detail or None)


def fetch_ollama(svc: DiscoveryService, provider: Any, client: httpx.Client, _key: str | None) -> list[ModelInfo]:
    from noelle.providers.ollama_provider import OllamaProvider, configured_base_url

    url = getattr(provider, "base_url", None) or configured_base_url(svc.settings)
    probe = OllamaProvider(base_url=url, client=client, settings=svc.settings,
                           local_only=lambda: local_only(svc.settings))
    models = [ModelInfo(m["id"], tuple(m["modalities"]), m.get("context_length"), bool(m.get("reported")))
              for m in probe.classify_models()]
    if isinstance(provider, OllamaProvider):  # share what we learned with the registered adapter
        provider._cached_models = [m.id for m in models]
        provider._capabilities.update(probe._capabilities)
        provider._context.update(probe._context)
    return models


def fetch_openrouter(svc: DiscoveryService, provider: Any, client: httpx.Client, key: str | None) -> list[ModelInfo]:
    from noelle.providers.openrouter_provider import OPENROUTER_BASE_URL

    base = str(getattr(provider, "base_url", "") or OPENROUTER_BASE_URL).rstrip("/")
    response = client.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"})
    if response.status_code >= 400:
        raise _http_failure("OpenRouter", response, key)
    data = response.json()
    models = []
    for item in data.get("data") or []:
        if not isinstance(item, Mapping) or not item.get("id"):
            continue
        context = item.get("context_length")
        models.append(ModelInfo(str(item["id"]), openrouter_modalities(item),
                                int(context) if isinstance(context, (int, float)) and context > 0 else None,
                                reported=True))
    if hasattr(provider, "_cached_models"):
        provider._cached_models = [m.id for m in models if "llm" in m.modalities]
    return models


def fetch_openai(svc: DiscoveryService, provider: Any, client: httpx.Client, key: str | None) -> list[ModelInfo]:
    from noelle.providers.openai_provider import OPENAI_BASE_URL

    base = str(getattr(provider, "base_url", "") or OPENAI_BASE_URL).rstrip("/")
    response = client.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"})
    if response.status_code >= 400:
        raise _http_failure("OpenAI", response, key)
    data = response.json()
    ids = sorted(str(item.get("id")) for item in data.get("data") or [] if isinstance(item, Mapping) and item.get("id"))
    return [ModelInfo(model_id, classify_openai_model(model_id)) for model_id in ids
            if classify_openai_model(model_id)]


def fetch_anthropic(svc: DiscoveryService, provider: Any, client: httpx.Client, key: str | None) -> list[ModelInfo]:
    from noelle.providers.anthropic_provider import ANTHROPIC_BASE_URL, AnthropicProvider

    base = str(getattr(provider, "base_url", "") or ANTHROPIC_BASE_URL)
    adapter = AnthropicProvider(api_key=key, base_url=base, client=client, local_only=lambda: False)
    return [ModelInfo(model_id, ("llm", "vision")) for model_id in adapter.list_models()]


def fetch_gemini(svc: DiscoveryService, provider: Any, client: httpx.Client, key: str | None) -> list[ModelInfo]:
    from noelle.providers.gemini_provider import GEMINI_BASE_URL, GeminiProvider

    base = str(getattr(provider, "base_url", "") or GEMINI_BASE_URL)
    adapter = GeminiProvider(api_key=key, base_url=base, client=client, local_only=lambda: False)
    return [ModelInfo(model_id, classify_gemini_model(model_id)) for model_id in adapter.list_models()
            if classify_gemini_model(model_id)]


DEFAULT_FETCHERS: dict[str, Fetcher] = {
    "ollama": fetch_ollama, "openrouter": fetch_openrouter, "openai": fetch_openai,
    "anthropic": fetch_anthropic, "gemini": fetch_gemini,
}


# =========================================================================== service
def _default_key_lookup(provider_id: str) -> str | None:
    from noelle.providers.credentials import get_api_key

    return get_api_key(provider_id)


class DiscoveryService:
    """Builds, caches and serves the capability matrix (thread-safe)."""

    def __init__(self, *, settings: Any = None, transport: httpx.BaseTransport | None = None,
                 key_lookup: Callable[[str], str | None] | None = None, clock: Callable[[], float] = time.time,
                 cache_path: Path | None = None, fetchers: Mapping[str, Fetcher] | None = None,
                 environment_scan: Callable[[Any], dict[str, Any]] | None = None,
                 providers: Callable[[], list[Any]] | None = None) -> None:
        self._settings = settings
        self._transport = transport
        self._key_lookup = key_lookup or _default_key_lookup
        self._clock = clock
        self._cache_path = cache_path
        self._fetchers = dict(DEFAULT_FETCHERS if fetchers is None else fetchers)
        self._environment_scan = environment_scan or scan_local_environment
        self._providers = providers
        self._lock = threading.RLock()
        self._snapshot: CapabilityMatrix | None = None
        self._loaded = False

    # ------------------------------------------------------------ plumbing
    @property
    def settings(self) -> Any:
        return self._settings

    @property
    def cache_path(self) -> Path:
        if self._cache_path is not None:
            return self._cache_path
        from noelle import paths

        return paths.home() / "cache" / "provider_capabilities.json"

    def _registered(self) -> list[Any]:
        if self._providers is not None:
            return list(self._providers())
        from noelle.providers.registry import list_providers

        return list_providers()

    def _client(self) -> httpx.Client:
        return httpx.Client(transport=self._transport, timeout=FETCH_TIMEOUT, follow_redirects=False)

    def _load_cache(self) -> CapabilityMatrix | None:
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            log.info("ignoring unreadable capability cache: %s", type(exc).__name__)
            return None
        if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
            return None
        try:
            matrix = CapabilityMatrix.from_dict(data)
        except (TypeError, ValueError):
            return None
        for entry in matrix.providers.values():
            if entry.source == "live":
                entry.source = "cached"
        # Only facts reported to this process may mark local modalities unsupported: an engine
        # installed since the cache was written must never be refused because of an old snapshot.
        if matrix.environment.get("source") == "worker":
            matrix.environment["source"] = "cached"
        return matrix

    def _write_cache(self, matrix: CapabilityMatrix) -> None:
        target = self.cache_path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".capabilities.", suffix=".tmp", dir=str(target.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(matrix.to_dict(), handle, indent=1)
                os.replace(tmp, target)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError as exc:
            log.info("could not write the capability cache: %s", type(exc).__name__)

    def _discovered(self) -> CapabilityMatrix | None:
        with self._lock:
            if not self._loaded:
                self._snapshot = self._snapshot or self._load_cache()
                self._loaded = True
            return self._snapshot

    # ------------------------------------------------------------ public API
    def age_s(self) -> float | None:
        snapshot = self._discovered()
        return None if snapshot is None else max(self._clock() - snapshot.created_at, 0.0)

    def is_stale(self) -> bool:
        age = self.age_s()
        return age is None or age > cache_ttl_s(self._settings)

    def current(self) -> CapabilityMatrix:
        """The matrix for the currently registered providers: static base plus the last
        discovery (memory or cache, even if stale). Never touches the network."""
        snapshot = self._discovered()
        environment = dict(snapshot.environment) if snapshot is not None else {}
        providers: dict[str, ProviderEntry] = {}
        for provider in self._registered():
            entry = static_entry(provider)
            found = snapshot.providers.get(entry.provider_id) if snapshot is not None else None
            if found is not None:
                entry.models = list(found.models) if found.models or found.status == "ok" else entry.models
                entry.source, entry.status = found.source, found.status
                entry.detail, entry.fetched_at = found.detail, found.fetched_at
            if entry.provider_id == "local":
                _apply_environment(entry, environment)
            providers[entry.provider_id] = entry
        return CapabilityMatrix(providers=providers, created_at=snapshot.created_at if snapshot else 0.0,
                                environment=environment)

    def refresh(self, *, force: bool = False, runtime_facts: Any = None) -> CapabilityMatrix:
        """Query live sources (see module docstring) and return the new matrix.

        Without ``force`` a fresh cache (younger than ``discovery.cache_ttl_s``) is reused and
        nothing is fetched. Blocking: run it on a task thread.
        """
        if not force and not self.is_stale():
            return self.current()
        now = self._clock()
        settings = self._settings
        blocked = local_only(settings)
        try:
            environment = self._environment_scan(runtime_facts)
        except Exception as exc:  # noqa: BLE001 - degrade to "unknown environment"
            log.info("local environment scan failed: %s", type(exc).__name__)
            environment = {}
        discovered: dict[str, ProviderEntry] = {}
        with self._client() as client:
            for provider in self._registered():
                pid = str(getattr(provider, "id", "") or "")
                fetcher = self._fetchers.get(pid)
                if fetcher is None:
                    continue
                discovered[pid] = self._fetch(provider, fetcher, client, blocked, now)
        snapshot = CapabilityMatrix(providers=discovered, created_at=now, environment=environment)
        with self._lock:
            self._snapshot = snapshot
            self._loaded = True
        self._write_cache(snapshot)
        return self.current()

    def invalidate(self) -> None:
        """Forget the in-memory snapshot and the cache file (the next refresh fetches)."""
        with self._lock:
            self._snapshot = None
            self._loaded = True
        try:
            self.cache_path.unlink()
        except OSError:
            pass

    def _fetch(self, provider: Any, fetcher: Fetcher, client: httpx.Client, blocked: bool,
               now: float) -> ProviderEntry:
        entry = static_entry(provider)
        entry.fetched_at = now
        pid, name = entry.provider_id, entry.name
        key: str | None = None
        if pid == "ollama":
            from noelle.providers.ollama_provider import configured_base_url, is_loopback_url

            url = getattr(provider, "base_url", None)
            on_device = is_loopback_url(url if isinstance(url, str) and url else configured_base_url(self._settings))
            if blocked and not on_device:
                entry.status, entry.detail = "skipped", ("Local-only mode is on and the Ollama server is on another "
                                                         "computer, so it was not contacted.")
                return entry
        else:
            if blocked:
                entry.status, entry.detail = "skipped", f"Local-only mode is on, so {name} was not contacted."
                return entry
            key = self._key_lookup(pid)
            if not key:
                entry.status, entry.detail = "skipped", f"No API key for {name}; add one in Settings › AI Providers."
                return entry
        try:
            entry.models = fetcher(self, provider, client, key)
            entry.source, entry.status = "live", "ok"
            count = len(entry.models)
            entry.detail = f"{count} model{'s' if count != 1 else ''} found."
        except ProviderError as exc:
            entry.status = "unavailable" if exc.code == "OLLAMA_NOT_RUNNING" else "error"
            entry.detail = exc.info.message
            log.info("discovery for %s failed: %s", pid, exc.code)
        except Exception as exc:  # noqa: BLE001 - any failure degrades to the static capabilities
            entry.status = "error"
            entry.detail = f"Could not list {name} models ({type(exc).__name__})."
            log.info("discovery for %s failed: %s", pid, type(exc).__name__)
        return entry


# =========================================================================== module-level access
_service: DiscoveryService | None = None
_service_home: str | None = None
_service_lock = threading.Lock()


def service() -> DiscoveryService:
    """The process-wide service (recreated when ``NOELLE_HOME`` changes)."""
    global _service, _service_home
    from noelle import paths

    home = str(paths.home())
    with _service_lock:
        if _service is None or _service_home != home:
            # The cache path is fixed now: a refresh still running on a task thread after
            # NOELLE_HOME changed must keep writing to the home it was started for.
            _service = DiscoveryService(cache_path=Path(home) / "cache" / "provider_capabilities.json")
            _service_home = home
        return _service


def set_service(instance: DiscoveryService | None) -> None:
    """Install a specific service (tests, embedding); ``None`` restores the default."""
    global _service, _service_home
    from noelle import paths

    with _service_lock:
        _service = instance
        _service_home = str(paths.home()) if instance is not None else None


def current_matrix() -> CapabilityMatrix:
    """The current matrix without network access (cached discovery over the static base)."""
    try:
        return service().current()
    except Exception as exc:  # noqa: BLE001 - validation must keep working with a broken cache
        log.info("capability matrix unavailable, using the static table: %s", type(exc).__name__)
        from noelle.providers.registry import list_providers

        return CapabilityMatrix(providers={p.id: static_entry(p) for p in list_providers()})


def refresh(*, force: bool = False, runtime_facts: Any = None) -> CapabilityMatrix:
    return service().refresh(force=force, runtime_facts=runtime_facts)
