"""Noelle AI Providers package.

Provides unified abstractions and adapters for local models (Hugging Face,
llama.cpp, Whisper, a local Ollama server) and cloud APIs (OpenAI, OpenRouter, Anthropic, Google Gemini).
"""

from __future__ import annotations

from noelle.providers.anthropic_provider import AnthropicProvider
from noelle.providers.base import (
    AIProvider,
    Modality,
    NodeRequest,
    NodeResponse,
    ProviderCapabilities,
    TelemetryRecord,
)
from noelle.providers.credentials import delete_api_key, get_api_key, has_api_key, set_api_key
from noelle.providers.gemini_provider import GeminiProvider
from noelle.providers.hybrid import CloudProvider, HybridProvider, hybrid_from_settings
from noelle.providers.local_provider import LocalProvider
from noelle.providers.ollama_provider import OllamaProvider
from noelle.providers.openai_provider import OpenAIProvider
from noelle.providers.openrouter_provider import OpenRouterProvider
from noelle.providers.pricing import calculate_cost, known_cost, lookup_price, published_price
from noelle.providers.provider import (
    AsyncProviderMixin,
    Provider,
    ProviderCapabilities as RuntimeCapabilities,
    ProviderError,
    ProviderErrorInfo,
)
from noelle.providers.registry import (
    get_capability_matrix,
    get_provider,
    list_providers,
    register_provider,
    validate_node_target,
)

__all__ = [
    "AIProvider",
    "Modality",
    "NodeRequest",
    "NodeResponse",
    "ProviderCapabilities",
    "TelemetryRecord",
    "get_api_key",
    "set_api_key",
    "delete_api_key",
    "has_api_key",
    "LocalProvider",
    "OllamaProvider",
    "CloudProvider",
    "HybridProvider",
    "hybrid_from_settings",
    "OpenAIProvider",
    "OpenRouterProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "Provider",
    "ProviderError",
    "ProviderErrorInfo",
    "AsyncProviderMixin",
    "RuntimeCapabilities",
    "calculate_cost",
    "lookup_price",
    "known_cost",
    "published_price",
    "get_provider",
    "list_providers",
    "register_provider",
    "get_capability_matrix",
    "validate_node_target",
]
