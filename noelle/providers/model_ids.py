"""Model-id families and the direct <-> OpenRouter spelling of the same model.

Direct APIs and OpenRouter name the same model differently:

=====================  ==============================
Direct API             OpenRouter
=====================  ==============================
``claude-opus-5-5``    ``anthropic/claude-opus-5.5``
``gemini-4-hydrogen``  ``google/gemini-4-hydrogen``
=====================  ==============================

Routing code uses these helpers so a provider never receives an id from another
provider's catalogue.
"""

from __future__ import annotations

import re

from noelle.providers.pricing import normalize_model_id

OPENAI_PREFIXES = ("gpt-", "o1", "o3", "text-embedding", "whisper", "tts-")
_CLAUDE_VERSION = re.compile(r"(?<=-)(\d{1,2})-(\d{1,2})(?=$|-[a-z])")
_SAFE_GEMINI_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]{0,127}")


def is_openai_model(model: str | None) -> bool:
    return bool(model and (model.startswith(OPENAI_PREFIXES) or model in ("gpt-4o",)))


def is_claude_model(model: str | None) -> bool:
    """``claude-*`` (direct) or ``anthropic/claude-*`` (OpenRouter)."""
    if not model:
        return False
    raw = model.strip().lower()
    if "/" in raw and not raw.startswith("anthropic/"):
        return False
    return normalize_model_id(raw).startswith("claude-")


def is_gemini_model(model: str | None) -> bool:
    """``gemini-*`` (direct), ``models/gemini-*`` (REST name) or ``google/gemini-*`` (OpenRouter)."""
    if not model:
        return False
    raw = model.strip().lower()
    if "/" in raw and not raw.startswith(("google/", "models/")):
        return False
    return normalize_model_id(raw).startswith("gemini-")


def model_family(model: str | None) -> str:
    """``"openai"``, ``"anthropic"``, ``"gemini"`` or ``"other"``."""
    if is_openai_model(model):
        return "openai"
    if is_claude_model(model):
        return "anthropic"
    if is_gemini_model(model):
        return "gemini"
    return "other"


def is_openrouter_spelling(model: str | None) -> bool:
    return bool(model and model.strip().lower().startswith(("anthropic/", "google/")))


def direct_model_id(model: str) -> str:
    """The direct-API id: ``anthropic/claude-opus-5.5`` -> ``claude-opus-5-5``,
    ``google/gemini-4-hydrogen`` -> ``gemini-4-hydrogen``. Other ids are returned unchanged."""
    raw = model.strip()
    if is_claude_model(raw):
        return normalize_model_id(raw)
    if is_gemini_model(raw):
        lowered = raw.lower()
        for prefix in ("google/", "models/"):
            if lowered.startswith(prefix):
                return raw[len(prefix):]
        return raw
    return raw


def openrouter_model_id(model: str) -> str:
    """The OpenRouter id: ``claude-opus-5-5`` -> ``anthropic/claude-opus-5.5``,
    ``gemini-4-hydrogen`` -> ``google/gemini-4-hydrogen``. Other ids are returned unchanged."""
    raw = model.strip()
    if is_claude_model(raw):
        return "anthropic/" + _CLAUDE_VERSION.sub(r"\1.\2", normalize_model_id(raw))
    if is_gemini_model(raw):
        return "google/" + direct_model_id(raw)
    return raw


def safe_gemini_id(model: str) -> bool:
    """A Gemini id that is safe to place in a URL path segment (no ``/``, ``?``, ``:`` or ``..``)."""
    return bool(_SAFE_GEMINI_ID.fullmatch(model)) and ".." not in model
