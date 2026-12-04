"""Provider Registry and Dynamic Capability Matrix.

Coordinates registered cloud and local backends and validates node configurations.
"""

from __future__ import annotations

import logging

from noelle.providers.anthropic_provider import AnthropicProvider
from noelle.providers.base import AIProvider, Modality
from noelle.providers.gemini_provider import GeminiProvider
from noelle.providers.local_provider import LocalProvider
from noelle.providers.ollama_provider import OllamaProvider
from noelle.providers.openai_provider import OpenAIProvider
from noelle.providers.openrouter_provider import OpenRouterProvider

log = logging.getLogger("noelle.providers.registry")

_registry: dict[str, AIProvider] = {}


def register_provider(provider: AIProvider) -> None:
    """Register a provider instance."""
    _registry[provider.id] = provider


def get_provider(provider_id: str) -> AIProvider | None:
    """Look up a provider by id."""
    ensure_default_providers()
    return _registry.get(provider_id)


def list_providers() -> list[AIProvider]:
    """Return all currently registered providers."""
    ensure_default_providers()
    return list(_registry.values())


def ensure_default_providers() -> None:
    """Initialize standard providers if not already registered."""
    if "local" not in _registry:
        register_provider(LocalProvider())
    if "ollama" not in _registry:
        register_provider(OllamaProvider())
    if "openai" not in _registry:
        register_provider(OpenAIProvider())
    if "openrouter" not in _registry:
        register_provider(OpenRouterProvider())
    if "anthropic" not in _registry:
        register_provider(AnthropicProvider())
    if "gemini" not in _registry:
        register_provider(GeminiProvider())


def get_capability_matrix() -> dict[str, dict[str, bool]]:
    """Return the declared Provider x Modality matrix (adapter declarations, no network).

    The live matrix with per-model detail and "model dependent" cells is built by
    :mod:`noelle.providers.discovery`.
    """
    ensure_default_providers()
    matrix: dict[str, dict[str, bool]] = {}
    modalities = [m.value for m in Modality]

    for pid, provider in _registry.items():
        caps = provider.get_capabilities()
        matrix[pid] = {mod: caps.supports_modality(mod) for mod in modalities}

    return matrix


def validate_node_target(provider_id: str, modality: str, model_id: str | None = None) -> tuple[bool, str]:
    """Validate if a provider can execute a given modality.

    Returns (is_valid, error_reason). With ``model_id`` the live capability matrix
    (:mod:`noelle.providers.discovery`, cached snapshot only, never the network) is also
    consulted, so a model known to lack the modality is refused too.
    """
    provider = get_provider(provider_id)
    if provider is None:
        return False, f"Provider '{provider_id}' is not registered."

    caps = provider.get_capabilities()
    if not caps.supports_modality(modality):
        return False, f"Provider '{provider.name}' does not support modality '{modality}'."

    if model_id:
        from noelle.providers.discovery import current_matrix

        result = current_matrix().check(provider_id, modality, model_id)
        if result.blocking:
            return False, result.reason

    return True, ""
