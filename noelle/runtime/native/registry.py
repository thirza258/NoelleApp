"""Native engine registry: what is installed, what it can do, and why it is unavailable."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass


@dataclass(frozen=True)
class NativeEngineStatus:
    engine_id: str
    name: str
    capabilities: tuple[str, ...]
    module: str
    component: str
    installed: bool
    reason: str | None = None
    #: Environment profile of an engine that runs out of process (None: imported by the worker).
    environment: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {"id": self.engine_id, "name": self.name, "capabilities": list(self.capabilities),
                "module": self.module, "component": self.component, "installed": self.installed,
                "reason": self.reason, "environment": self.environment}


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _environment_ready(profile: str) -> bool:
    try:
        from noelle.runtime.environment_manager import find_profile_environment

        return find_profile_environment(profile) is not None
    except Exception:  # noqa: BLE001 - an unreadable environments folder means "not installed"
        return False


# engine id, label, capabilities, import name, component (environment profile), dedicated environment
_DEFINITIONS: tuple[tuple[str, str, tuple[str, ...], str, str, str | None], ...] = (
    ("kokoro", "Kokoro TTS", ("tts",), "kokoro", "kokoro", None),
    ("faster-whisper", "faster-whisper ASR", ("asr",), "faster_whisper", "faster-whisper", None),
    ("model2vec", "Model2Vec embeddings", ("embedding",), "model2vec", "model2vec", None),
    ("diffusion-single-file", "Single-file diffusion", ("diffusion",), "diffusers", "diffusion", None),
    # OmniVoice pins torch 2.8.0, so it only ever runs from its own environment through a bridge process.
    ("omnivoice", "OmniVoice TTS (own environment)", ("tts",), "omnivoice", "omnivoice", "omnivoice"),
    ("stable-audio", "Stable Audio 3 sound effects", ("tts",), "stable_audio_3", "stable-audio", None),
)


def detect_native_engines() -> list[NativeEngineStatus]:
    out = []
    for engine_id, name, capabilities, module, component, environment in _DEFINITIONS:
        if environment:
            installed = _environment_ready(environment)
            reason = None if installed else (
                f"No '{environment}' runtime environment yet; this engine never runs in Noelle's own Python.")
        else:
            installed = _installed(module)
            reason = None if installed else f"Python package '{module}' is not installed."
        out.append(NativeEngineStatus(engine_id, name, capabilities, module, component, installed, reason,
                                      environment))
    return out


def native_backends() -> dict[str, bool]:
    return {status.engine_id: status.installed for status in detect_native_engines()}
