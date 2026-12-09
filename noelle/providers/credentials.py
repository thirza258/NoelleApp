"""Secure credential store for AI providers (OpenAI, OpenRouter, Anthropic, Gemini, etc.).

Stores keys in the operating system credential manager (Keychain on macOS,
Windows Credential Manager on Windows, Secret Service/DBus on Linux) via ``keyring``.
Keys are never saved in workflow files, logs, git repositories, or exported artifacts.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("noelle.providers.credentials")

KEYRING_SERVICE = "noelle.providers"

# In-memory storage fallback for headless CI runs or when OS keyring is absent
_memory_keys: dict[str, str] = {}
# Providers whose last saved key could not be written to the OS vault (kept for this session only).
_unsaved: set[str] = set()


# Providers whose keys are also commonly exported under another name (checked in order).
_ENV_VAR_ALIASES: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


def _env_var_name(provider_id: str) -> str:
    cleaned = provider_id.upper().replace("-", "_").replace(".", "_")
    return f"{cleaned}_API_KEY"


def env_var_names(provider_id: str) -> tuple[str, ...]:
    """Environment variables consulted for ``provider_id``, highest priority first.

    ``anthropic`` reads ``ANTHROPIC_API_KEY``; ``gemini`` reads ``GEMINI_API_KEY`` and then
    ``GOOGLE_API_KEY``; every other provider reads ``<PROVIDER>_API_KEY``.
    """
    return _ENV_VAR_ALIASES.get(provider_id, (_env_var_name(provider_id),))


def get_api_key(provider_id: str) -> str | None:
    """Retrieve an API key for the specified provider.

    Checks, in this order (the first non-blank value wins):
    1. The in-memory copy of a key saved in this session with :func:`set_api_key`
       (a blank saved key means "no key" and stops the lookup)
    2. Environment variable (e.g. ``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ``GEMINI_API_KEY``
       with ``GOOGLE_API_KEY`` as fallback; see :func:`env_var_names`)
    3. OS credential store via keyring
    """
    if provider_id in _memory_keys:
        return _memory_keys[provider_id].strip() or None

    # Check environment variable first for rapid headless execution / CI
    for env_name in env_var_names(provider_id):
        env_val = os.environ.get(env_name)
        if env_val and env_val.strip():
            return env_val.strip()

    try:
        import keyring
        val = keyring.get_password(KEYRING_SERVICE, provider_id)
        if val and val.strip():
            return val.strip()
    except Exception as exc:  # noqa: BLE001
        log.debug("Keyring access failed for %s: %s", provider_id, exc)

    return None


def set_api_key(provider_id: str, key: str) -> bool:
    """Save an API key in the OS credential vault.

    The key is usable at once either way. Returns False when the vault refused it: the key
    is then kept in memory for this session only (see :func:`key_storage`) and a WARNING
    is logged, so callers can tell the user it will be lost when Noelle restarts.
    """
    clean = key.strip()
    _memory_keys[provider_id] = clean
    try:
        import keyring
        keyring.set_password(KEYRING_SERVICE, provider_id, clean)
    except Exception as exc:  # noqa: BLE001
        _unsaved.add(provider_id)
        log.warning("Could not save the %s API key in the OS credential vault (%s); it is kept in memory for this "
                    "session only and will be lost when Noelle restarts", provider_id, type(exc).__name__)
        return False
    _unsaved.discard(provider_id)
    return True


def delete_api_key(provider_id: str) -> bool:
    """Remove an API key from the OS credential vault and memory."""
    _memory_keys.pop(provider_id, None)
    _unsaved.discard(provider_id)
    try:
        import keyring
        keyring.delete_password(KEYRING_SERVICE, provider_id)
        return True
    except Exception:  # noqa: BLE001
        return False


def has_api_key(provider_id: str) -> bool:
    """Check if a non-blank API key is available for the given provider."""
    return bool(get_api_key(provider_id))


def key_storage(provider_id: str) -> str | None:
    """Where the active key comes from: ``"keyring"``, ``"session"`` (the vault refused it, so it
    lives in memory until Noelle exits), ``"environment"`` or ``None`` (no key)."""
    if provider_id in _memory_keys:
        if not _memory_keys[provider_id].strip():
            return None
        return "session" if provider_id in _unsaved else "keyring"
    if any(os.environ.get(name, "").strip() for name in env_var_names(provider_id)):
        return "environment"
    return "keyring" if get_api_key(provider_id) else None
