"""Cloud provider credential manager (Qt facade over :mod:`noelle.providers.credentials`).

Keys live in the OS credential vault (Keychain / Windows Credential Manager / Secret
Service). Workflows store only provider ids, never the key. ``keyring`` access is
synchronous and fast; callers may still run :meth:`test_connection` off the GUI thread.
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QObject, Signal

from noelle.providers import credentials

log = logging.getLogger("noelle.providers.manager")

PROVIDERS = {
    "openai": {"name": "OpenAI", "base_url": "https://api.openai.com/v1"},
    "openrouter": {"name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1"},
    "anthropic": {"name": "Anthropic", "base_url": "https://api.anthropic.com/v1"},
    "gemini": {"name": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta"},
    "local": {"name": "Noelle Local", "base_url": ""},
}


def check_connection(provider_id: str, *, timeout: float = 10.0, client: Any = None) -> tuple[bool, str]:
    """Cheap authenticated call (list models; no tokens billed). Never logs or returns the key.

    Blocked while ``privacy.local_only`` is on. ``client`` (an ``httpx.Client``) is injectable
    for tests; by default a short-lived client with ``timeout`` is used.
    """
    from noelle.providers.cloud_common import local_only_enabled, redact

    if local_only_enabled():
        return False, "Local-only mode is on; connection tests are disabled."
    key = credentials.get_api_key(provider_id)
    if not key:
        return False, "No API key configured."
    base = PROVIDERS.get(provider_id, {}).get("base_url")
    if not base:
        return False, f"Provider '{provider_id}' has no HTTP endpoint."
    import httpx

    if provider_id in ("anthropic", "gemini"):
        from noelle.providers.anthropic_provider import AnthropicProvider
        from noelle.providers.gemini_provider import GeminiProvider
        from noelle.providers.provider import ProviderError

        adapter_cls = AnthropicProvider if provider_id == "anthropic" else GeminiProvider
        owned = client is None
        http = client or httpx.Client(timeout=timeout, follow_redirects=False)
        try:
            # Local-only was checked above; the adapter re-checks it before any request.
            models = adapter_cls(api_key=key, base_url=base, client=http).list_models()
        except ProviderError as exc:
            log.warning("Provider %s connection test failed: %s", provider_id, exc.code)
            return False, exc.info.message
        finally:
            if owned:
                http.close()
        return True, f"Authenticated ({len(models)} models available)" if models else "Authenticated"

    try:
        getter = client.get if client is not None else httpx.get
        kwargs: dict[str, Any] = {} if client is not None else {"timeout": timeout}
        response = getter(f"{base.rstrip('/')}/models", headers={"Authorization": f"Bearer {key}"}, **kwargs)
    except Exception as exc:  # noqa: BLE001 - network errors are reported, not raised
        message = redact(exc, key)
        log.warning("Provider %s connection test failed: %s", provider_id, message)
        return False, message
    if response.status_code == 200:
        return True, "Authenticated"
    return False, redact(f"HTTP {response.status_code}: {response.text[:200]}", key)


class ProviderManager(QObject):
    credentials_updated = Signal(str, bool)
    provider_status_changed = Signal(str, str)  # provider_id, status

    def set_api_key(self, provider_id: str, api_key: str) -> bool:
        ok = credentials.set_api_key(provider_id, api_key)
        self.credentials_updated.emit(provider_id, bool(api_key.strip()))
        self.provider_status_changed.emit(provider_id, "configured" if ok else "unavailable")
        return ok

    def get_api_key(self, provider_id: str) -> str | None:
        return credentials.get_api_key(provider_id)

    def has_valid_key(self, provider_id: str) -> bool:
        return credentials.has_api_key(provider_id)

    def delete_api_key(self, provider_id: str) -> bool:
        ok = credentials.delete_api_key(provider_id)
        self.credentials_updated.emit(provider_id, False)
        self.provider_status_changed.emit(provider_id, "not_configured")
        return ok

    def configured(self) -> dict[str, bool]:
        return {provider_id: self.has_valid_key(provider_id) for provider_id in PROVIDERS}

    def test_connection(self, provider_id: str, *, timeout: float = 10.0, client: Any = None) -> tuple[bool, str]:
        """List models with the stored key (OpenAI-compatible ``GET /models`` for OpenAI/OpenRouter,
        ``GET /v1/models`` for Anthropic, ``GET /v1beta/models`` for Gemini). Never logs the key."""
        return check_connection(provider_id, timeout=timeout, client=client)

    def status(self, provider_id: str) -> dict[str, Any]:
        return {"provider_id": provider_id, **PROVIDERS.get(provider_id, {}),
                "configured": self.has_valid_key(provider_id)}
