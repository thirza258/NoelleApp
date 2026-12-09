"""Anthropic + Gemini wiring: registry, credentials, pricing, routing, consent, local-only, ledger."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from noelle.providers import credentials
from noelle.providers import hybrid as hybrid_module
from noelle.providers.anthropic_provider import AnthropicProvider
from noelle.providers.base import Modality, NodeRequest
from noelle.providers.gemini_provider import GeminiProvider
from noelle.providers.hybrid import CloudProvider, HybridProvider, hybrid_from_settings
from noelle.providers.model_ids import (
    direct_model_id,
    is_claude_model,
    is_gemini_model,
    model_family,
    openrouter_model_id,
)
from noelle.providers.pricing import (
    has_published_price,
    known_cost,
    lookup_price,
    normalize_model_id,
    published_price,
)
from noelle.providers.provider import ProviderError

KEY_ENV_VARS = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


@pytest.fixture(autouse=True)
def isolated_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dev machines often export real keys; no test here may see them."""
    for name in KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(credentials, "_memory_keys", {})


def _keys(monkeypatch: pytest.MonkeyPatch, *providers: str) -> None:
    monkeypatch.setattr(hybrid_module, "has_api_key", lambda provider: provider in providers)


class _Recorder:
    """Stands in for a provider adapter and records which model it was asked for."""

    def __init__(self, provider_id: str, default_model: str = "") -> None:
        self.id = provider_id
        self.default_model = default_model
        self.calls: list[tuple[str, str | None]] = []

    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> str:
        self.calls.append(("chat", model))
        return f"{self.id}:{model}"

    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> Any:
        self.calls.append(("stream", model))
        yield f"{self.id}:{model}"

    def vision(self, image_path: str, prompt: str = "", *, model: str | None = None, **params: Any) -> str:
        self.calls.append(("vision", model))
        return f"{self.id}:{model}"

    def embed(self, texts: list[str], *, model: str | None = None, **params: Any) -> list[list[float]]:
        self.calls.append(("embed", model))
        return [[0.0]]


def _cloud() -> tuple[CloudProvider, dict[str, _Recorder]]:
    fakes = {"openai": _Recorder("openai"), "openrouter": _Recorder("openrouter"),
             "anthropic": _Recorder("anthropic", "claude-opus-5-5"),
             "gemini": _Recorder("gemini", "gemini-4-hydrogen")}
    return CloudProvider(**fakes), fakes  # type: ignore[arg-type]


# --------------------------------------------------------------- registry & keys
def test_registry_lists_both_with_a_correct_capability_matrix() -> None:
    from noelle.providers.registry import get_capability_matrix, get_provider, list_providers, validate_node_target

    assert {"anthropic", "gemini"} <= {provider.id for provider in list_providers()}
    assert isinstance(get_provider("anthropic"), AnthropicProvider)
    assert isinstance(get_provider("gemini"), GeminiProvider)
    matrix = get_capability_matrix()
    assert matrix["anthropic"] == {"llm": True, "embedding": False, "stt": False, "tts": False, "vision": True,
                                   "rag": False}
    assert matrix["gemini"] == {"llm": True, "embedding": True, "stt": False, "tts": False, "vision": True,
                                "rag": False}
    assert validate_node_target("gemini", "embedding") == (True, "")
    valid, reason = validate_node_target("anthropic", "embedding")
    assert not valid and "embedding" in reason
    from noelle import providers

    assert providers.AnthropicProvider is AnthropicProvider and providers.GeminiProvider is GeminiProvider


def test_keys_live_in_the_keyring_under_provider_ids(memory_keyring: Any) -> None:
    credentials.set_api_key("anthropic", "  sk-ant-test-key  ")
    credentials.set_api_key("gemini", "AIza-test-key")
    assert memory_keyring.get_password(credentials.KEYRING_SERVICE, "anthropic") == "sk-ant-test-key"
    assert memory_keyring.get_password(credentials.KEYRING_SERVICE, "gemini") == "AIza-test-key"
    credentials._memory_keys.clear()  # only the OS vault remains
    assert credentials.get_api_key("anthropic") == "sk-ant-test-key"
    assert credentials.delete_api_key("gemini") and not credentials.has_api_key("gemini")


def test_env_var_names_and_gemini_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert credentials.env_var_names("anthropic") == ("ANTHROPIC_API_KEY",)
    assert credentials.env_var_names("gemini") == ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    assert credentials.env_var_names("openai") == ("OPENAI_API_KEY",)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google")
    assert credentials.get_api_key("anthropic") == "sk-ant-env"
    assert credentials.get_api_key("gemini") == "AIza-google"
    monkeypatch.setenv("GEMINI_API_KEY", "  ")  # blank values are ignored
    assert credentials.get_api_key("gemini") == "AIza-google"
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini")
    assert credentials.get_api_key("gemini") == "AIza-gemini"


# ------------------------------------------------------------------- model ids
@pytest.mark.parametrize(("model", "family"), [
    ("claude-opus-5-5", "anthropic"), ("anthropic/claude-opus-5.5", "anthropic"),
    ("gemini-4-hydrogen", "gemini"), ("google/gemini-3.5-flash-lite", "gemini"), ("models/gemini-2.5-pro", "gemini"),
    ("gpt-4o-mini", "openai"), ("o3-mini", "openai"), ("deepseek/deepseek-chat", "other"),
    ("google/gemma-3-4b-it", "other"), ("Qwen/Qwen2.5-7B-Instruct", "other"), ("org/claude-finetune", "other"),
    (None, "other"),
])
def test_model_families(model: str | None, family: str) -> None:
    assert model_family(model) == family


def test_direct_and_openrouter_spellings() -> None:
    assert openrouter_model_id("claude-opus-5-5") == "anthropic/claude-opus-5.5"
    assert openrouter_model_id("claude-haiku-4-5") == "anthropic/claude-haiku-4.5"
    assert openrouter_model_id("claude-opus-5") == "anthropic/claude-opus-5"
    assert openrouter_model_id("gemini-4-hydrogen") == "google/gemini-4-hydrogen"
    assert openrouter_model_id("anthropic/claude-sonnet-5.5") == "anthropic/claude-sonnet-5.5"
    assert openrouter_model_id("deepseek/deepseek-chat") == "deepseek/deepseek-chat"
    assert direct_model_id("anthropic/claude-opus-5.5") == "claude-opus-5-5"
    assert direct_model_id("google/gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"
    assert direct_model_id("models/gemini-embedding-2") == "gemini-embedding-2"
    assert is_claude_model("claude-haiku-4-5-20251001") and not is_claude_model("gpt-4o")
    assert is_gemini_model("gemini-2.0-flash-001") and not is_gemini_model("google/gemma-3-4b-it")


# ---------------------------------------------------------------------- pricing
def test_published_prices_for_both_vendors() -> None:
    assert published_price("claude-opus-5-5").input_per_m == 4.00
    assert published_price("claude-opus-5-5").output_per_m == 20.00
    assert published_price("claude-sonnet-5-5").input_per_m == 2.00
    assert published_price("claude-haiku-5-5").input_per_m == 0.10
    assert published_price("gemini-4-hydrogen").output_per_m == 7.50
    assert published_price("gemini-3.5-flash-lite").input_per_m == 0.30
    assert published_price("gemini-embedding-2").input_per_m == 0.20
    assert published_price("claude-future-9") is None and published_price("gemini-9-ultra") is None
    assert known_cost("gemini-9-ultra", input_tokens=10) is None
    assert not has_published_price("unknown-model-xyz")


@pytest.mark.parametrize(("specific", "general"), [
    ("claude-opus-5-5", "claude-opus-5"), ("claude-sonnet-5-5", "claude-sonnet-5"),
    ("claude-fable-5-2", "claude-fable-5"), ("gemini-2.5-flash-lite", "gemini-2.5-flash"),
])
def test_similar_ids_never_collide(specific: str, general: str) -> None:
    on = date(2026, 11, 15)
    assert published_price(specific, at=on) != published_price(general, at=on)
    assert lookup_price(specific) == published_price(specific)
    assert lookup_price(f"my-{specific}-finetune") == published_price(specific)  # longest partial match wins


def test_ids_are_normalised_before_lookup() -> None:
    assert normalize_model_id("anthropic/claude-opus-5.5") == "claude-opus-5-5"
    assert normalize_model_id("claude-haiku-4-5-20251001") == "claude-haiku-4-5"
    assert normalize_model_id("claude-opus-4-6[1m]") == "claude-opus-4-6"
    assert normalize_model_id("claude-opus-4-6@20260101") == "claude-opus-4-6"
    assert normalize_model_id("models/gemini-4-hydrogen") == "gemini-4-hydrogen"
    assert normalize_model_id("google/gemini-2.0-flash-001") == "gemini-2.0-flash"
    assert published_price("anthropic/claude-haiku-5.5") == published_price("claude-haiku-5-5")
    assert published_price("google/gemini-4-hydrogen") == published_price("gemini-4-hydrogen")


def test_dated_prices_follow_the_calendar() -> None:
    assert published_price("gemini-4-carbon", at=date(2026, 11, 30)).input_per_m == 2.00
    assert published_price("gemini-4-carbon", at=date(2026, 12, 1)).input_per_m == 4.00
    assert published_price("gemini-3.8-flash", at=date(2026, 12, 31)).output_per_m == 3.75
    assert published_price("gemini-3.8-flash", at=date(2027, 1, 1)).output_per_m == 7.50
    # Rerouted by Google from 2026-12-01: the old rate card no longer applies.
    assert published_price("gemini-2.5-pro", at=date(2026, 11, 30)) is not None
    assert published_price("gemini-2.5-pro", at=date(2026, 12, 1)) is None
    assert known_cost("gemini-2.5-flash", input_tokens=1000, at=date(2026, 12, 2)) is None


def test_long_context_tiers_and_cache_rates() -> None:
    # Claude Haiku 5.5: $0.10/$0.50 up to 100K prompt tokens, $0.50/$2.50 above.
    assert known_cost("claude-haiku-5-5", input_tokens=100_000, output_tokens=1_000) == \
        pytest.approx((100_000 * 0.10 + 1_000 * 0.50) / 1e6)
    assert known_cost("claude-haiku-5-5", input_tokens=100_001, output_tokens=1_000) == \
        pytest.approx((100_001 * 0.50 + 1_000 * 2.50) / 1e6)
    # The tier is chosen from the whole prompt, cached tokens included.
    assert known_cost("gemini-3.1-pro-preview", input_tokens=150_000, cache_read_tokens=60_000) == \
        pytest.approx((150_000 * 4.00 + 60_000 * 0.40) / 1e6)
    # Anthropic cache writes: 1.25x (5 min) and 2x (1 h) the input rate.
    assert known_cost("claude-sonnet-5-5", cache_write_tokens=1_000_000) == pytest.approx(2.50)
    assert known_cost("claude-sonnet-5-5", cache_write_1h_tokens=1_000_000) == pytest.approx(4.00)
    assert known_cost("claude-sonnet-5-5", cache_read_tokens=1_000_000) == pytest.approx(0.10)


# ---------------------------------------------------------------- cloud routing
def test_direct_provider_is_used_when_its_key_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "anthropic", "gemini", "openrouter")
    cloud, fakes = _cloud()
    messages = [{"role": "user", "content": "hi"}]
    assert cloud.chat(messages, model="claude-sonnet-5-5") == "anthropic:claude-sonnet-5-5"
    assert cloud.chat(messages, model="anthropic/claude-opus-5.5") == "anthropic:claude-opus-5-5"
    assert cloud.chat(messages, model="gemini-3.5-flash-lite") == "gemini:gemini-3.5-flash-lite"
    assert list(cloud.stream_chat(messages, model="google/gemini-4-hydrogen")) == ["gemini:gemini-4-hydrogen"]
    assert cloud.vision("a.png", "?", model="claude-haiku-5-5") == "anthropic:claude-haiku-5-5"
    assert cloud.chat(messages, model="deepseek/deepseek-chat") == "openrouter:deepseek/deepseek-chat"
    assert cloud.chat(messages) == "anthropic:claude-opus-5-5"  # default model
    assert cloud.destination("gemini-4-hydrogen") == "Google Gemini (gemini-4-hydrogen)"
    assert cloud.destination() == "Anthropic (claude-opus-5-5)"
    assert cloud.health()["anthropic"] is True and cloud.health()["gemini"] is True
    assert not fakes["openai"].calls


def test_openrouter_equivalents_without_direct_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "openrouter")
    cloud, fakes = _cloud()
    messages = [{"role": "user", "content": "hi"}]
    assert cloud.chat(messages, model="claude-opus-5-5") == "openrouter:anthropic/claude-opus-5.5"
    assert cloud.chat(messages, model="gemini-4-hydrogen") == "openrouter:google/gemini-4-hydrogen"
    assert cloud.chat(messages, model="google/gemini-3.5-flash-lite") == "openrouter:google/gemini-3.5-flash-lite"
    assert cloud.destination("claude-haiku-5-5") == "OpenRouter (anthropic/claude-haiku-5.5)"
    assert not fakes["anthropic"].calls and not fakes["gemini"].calls


def test_foreign_ids_are_replaced_by_the_providers_own_default(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = [{"role": "user", "content": "hi"}]
    _keys(monkeypatch, "anthropic")
    cloud, fakes = _cloud()
    # A local model id arriving through the hybrid fallback, or another vendor's id. The swap
    # to the provider's own default used to happen silently; it now needs consent naming the
    # substitute, and without a consent callback nothing is sent.
    with pytest.raises(ProviderError) as info:
        cloud.chat(messages, model="Qwen/Qwen2.5-7B-Instruct")
    assert info.value.code == "MODEL_NOT_FOUND" and "Anthropic (claude-opus-5-5)" in info.value.info.message
    assert not any(fake.calls for fake in fakes.values())
    asked: list[str] = []
    cloud.consent = lambda _reason, destination: asked.append(destination) or True
    assert cloud.chat(messages, model="Qwen/Qwen2.5-7B-Instruct") == "anthropic:claude-opus-5-5"
    assert cloud.chat(messages, model="gemini-4-hydrogen") == "anthropic:claude-opus-5-5"
    _keys(monkeypatch, "gemini")
    assert cloud.chat(messages, model="anthropic/claude-opus-5.5") == "gemini:gemini-4-hydrogen"
    _keys(monkeypatch, "openai")
    assert cloud.chat(messages, model="gemini-4-hydrogen") == "openai:gpt-4o-mini"
    assert asked == ["Anthropic (claude-opus-5-5)", "Anthropic (claude-opus-5-5)", "Google Gemini (gemini-4-hydrogen)",
                     "OpenAI (gpt-4o-mini)"]
    _keys(monkeypatch)
    with pytest.raises(ProviderError) as info:
        cloud.chat(messages, model="claude-opus-5-5")
    assert info.value.code == "NO_CLOUD_PROVIDER"
    assert cloud.destination("claude-opus-5-5") == "a cloud provider (none is configured)"


def test_embeddings_route_to_gemini_only_for_gemini_models(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "gemini")
    cloud, fakes = _cloud()
    assert cloud.embed(["x"], model="gemini-embedding-2") == [[0.0]]
    assert fakes["gemini"].calls == [("embed", "gemini-embedding-2")]
    with pytest.raises(ProviderError) as info:
        cloud.embed(["x"])  # default embeddings still need OpenAI (no silent vector-space change)
    assert info.value.code == "MISSING_API_KEY"
    _keys(monkeypatch, "openai")
    with pytest.raises(ProviderError) as info:
        cloud.embed(["x"], model="gemini-embedding-2")
    assert info.value.code == "MISSING_API_KEY" and info.value.provider_id == "gemini"


class _LocalFails:
    def chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> str:
        raise ProviderError("OOM", "No VRAM")

    def stream_chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> Any:
        raise ProviderError("OOM", "No VRAM")
        yield ""  # pragma: no cover

    def vision(self, image_path: str, prompt: str = "", **_kwargs: Any) -> str:
        raise ProviderError("OOM", "No VRAM")


def _real_cloud(handler_calls: list[httpx.Request]) -> CloudProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        handler_calls.append(request)
        return httpx.Response(200, json={"model": "claude-opus-5-5", "content": [{"type": "text", "text": "cloud"}],
                                         "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 1}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return CloudProvider(anthropic=AnthropicProvider(api_key="sk-ant-" + "x" * 30, client=client,
                                                     local_only=lambda: False),
                         gemini=GeminiProvider(api_key="AIza" + "y" * 35, client=client, local_only=lambda: False))


def test_consent_names_the_direct_destination(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "anthropic")
    calls: list[httpx.Request] = []
    asked: list[tuple[str, str]] = []
    hybrid = HybridProvider(_LocalFails(), _real_cloud(calls),
                            consent=lambda reason, destination: asked.append((reason, destination)) or True)
    assert hybrid.chat([{"role": "user", "content": "hi"}], model="org/local-model") == "cloud"
    assert asked == [("No VRAM", "Anthropic (claude-opus-5-5)")]
    assert hybrid.last_route == "cloud" and len(calls) == 1
    assert json.loads(calls[0].content)["model"] == "claude-opus-5-5"


def test_local_only_never_reaches_the_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "anthropic", "gemini", "openrouter", "openai")
    calls: list[httpx.Request] = []
    consented: list[str] = []
    hybrid = HybridProvider(_LocalFails(), _real_cloud(calls), policy={"chat": "cloud", "vision": "cloud"},
                            local_only=True, consent=lambda reason, destination: consented.append(reason) or True)
    with pytest.raises(ProviderError) as info:
        hybrid.chat([{"role": "user", "content": "hi"}], model="claude-opus-5-5")
    assert info.value.code == "OOM"
    with pytest.raises(ProviderError):
        list(hybrid.stream_chat([{"role": "user", "content": "hi"}], model="gemini-4-hydrogen"))
    with pytest.raises(ProviderError):
        hybrid.vision("a.png", "?", model="claude-opus-5-5")
    assert calls == [] and consented == []


def test_local_only_setting_blocks_through_hybrid_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.config.settings import Settings

    _keys(monkeypatch, "anthropic")
    settings = Settings()
    settings.update({"privacy.local_only": True, "cloud_fallback.enabled": True, "providers.chat": "cloud"})
    calls: list[httpx.Request] = []
    hybrid = hybrid_from_settings(settings, _LocalFails(), consent=lambda *_a: True, cloud=_real_cloud(calls))
    with pytest.raises(ProviderError):
        hybrid.chat([{"role": "user", "content": "hi"}], model="claude-opus-5-5")
    assert calls == []


def test_adapters_refuse_when_the_app_is_local_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defense in depth: even a direct workflow node cannot reach the network in Local-only mode."""
    from noelle.config.settings import get_settings

    calls: list[httpx.Request] = []
    client = httpx.Client(transport=httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200)))
    get_settings().set("privacy.local_only", True)
    try:
        for adapter in (AnthropicProvider(api_key="sk-ant-" + "x" * 30, client=client),
                        GeminiProvider(api_key="AIza" + "y" * 35, client=client)):
            response = adapter.execute(NodeRequest(modality=Modality.LLM, prompt="secret"))
            assert response.is_error and response.raw_payload["error"]["code"] == "LOCAL_ONLY"
    finally:
        get_settings().set("privacy.local_only", False)
    assert calls == []


# --------------------------------------------------------------------- router
def test_router_prefers_direct_providers_and_falls_back_to_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.services.model_router import ModelRouter

    direct = ModelRouter(available_providers={"anthropic", "gemini"})
    quality = direct.resolve("frontier-quality")
    assert (quality.provider_id, quality.model_id) == ("anthropic", "claude-opus-5-5")
    fast = direct.resolve("frontier-fast")
    assert (fast.provider_id, fast.model_id) == ("anthropic", "claude-haiku-5-5")
    long = direct.resolve("auto", [{"role": "user", "content": "word " * 70_000}])
    assert (long.provider_id, long.model_id) == ("gemini", "gemini-4-hydrogen")
    explicit = direct.resolve("anthropic/claude-sonnet-5.5")
    assert (explicit.provider_id, explicit.model_id) == ("anthropic", "claude-sonnet-5-5")

    gateway = ModelRouter(available_providers={"openrouter"})
    quality = gateway.resolve("frontier-quality")
    assert (quality.provider_id, quality.model_id) == ("openrouter", "anthropic/claude-opus-5.5")
    explicit = gateway.resolve("gemini-3.5-flash-lite")
    assert (explicit.provider_id, explicit.model_id) == ("openrouter", "google/gemini-3.5-flash-lite")

    both = ModelRouter(available_providers={"anthropic", "openrouter"})
    retired = both.resolve("anthropic/claude-3.5-sonnet")  # not served directly any more: stays on OpenRouter
    assert (retired.provider_id, retired.model_id) == ("openrouter", "anthropic/claude-3.5-sonnet")
    only_gemini = ModelRouter(available_providers={"gemini"}, local_model="org/local", local_ready=True,
                              allow_fallback=True)  # the chain is opt-in now
    fast = only_gemini.resolve("frontier-fast")
    assert (fast.provider_id, fast.model_id) == ("gemini", "gemini-3.5-flash-lite")
    assert fast.chain()[-1] == ("local", "org/local")

    monkeypatch.setattr(credentials, "has_api_key", lambda provider: provider in ("gemini", "openai"))
    assert ModelRouter.from_credentials().available == {"gemini", "openai"}


# ----------------------------------------------------------- connection tests
def test_connection_tests_use_free_list_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.services.provider_manager import PROVIDERS, ProviderManager

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "api.anthropic.com":
            return httpx.Response(200, json={"data": [{"id": "claude-opus-5-5"}], "has_more": False})
        return httpx.Response(400, json={"error": {"code": 400, "message": "API key not valid.",
                                                   "status": "INVALID_ARGUMENT",
                                                   "details": [{"reason": "API_KEY_INVALID"}]}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    manager = ProviderManager()
    assert {"anthropic", "gemini"} <= set(PROVIDERS) and {"anthropic", "gemini"} <= set(manager.configured())
    assert manager.test_connection("anthropic", client=client) == (False, "No API key configured.")
    credentials.set_api_key("anthropic", "sk-ant-" + "a" * 30)
    credentials.set_api_key("gemini", "AIza" + "g" * 35)
    ok, message = manager.test_connection("anthropic", client=client)
    assert ok and message == "Authenticated (1 models available)"
    assert seen[-1].method == "GET" and str(seen[-1].url) == "https://api.anthropic.com/v1/models"
    assert seen[-1].headers["anthropic-version"] == "2026-10-21"
    ok, message = manager.test_connection("gemini", client=client)
    assert not ok and "rejected the API key" in message and "AIza" + "g" * 35 not in message
    assert str(seen[-1].url) == "https://generativelanguage.googleapis.com/v1beta/models"
    assert seen[-1].headers["x-goog-api-key"] == "AIza" + "g" * 35 and "key=" not in str(seen[-1].url)

    from noelle.config.settings import get_settings

    get_settings().set("privacy.local_only", True)
    try:
        count = len(seen)
        assert manager.test_connection("anthropic", client=client) == \
            (False, "Local-only mode is on; connection tests are disabled.")
        assert len(seen) == count
    finally:
        get_settings().set("privacy.local_only", False)


# ----------------------------------------------------------------- cost ledger
def test_ledger_never_guesses_prices(tmp_path: Path) -> None:
    from noelle.app.services.cost_ledger import CostLedger

    ledger = CostLedger(tmp_path / "cost.db")
    try:
        known = ledger.record_transaction("anthropic", "claude-opus-5-5", 1_000_000, 100_000, 900.0)
        assert known["cost_usd"] == pytest.approx(4.0 + 2.0) and known["pricing_missing"] is False
        unknown = ledger.record_transaction("gemini", "gemini-9-ultra", 1_000, 1_000, 10.0)
        assert unknown["cost_usd"] == 0.0 and unknown["pricing_missing"] is True

        def reply(handler_body: dict[str, Any]) -> Any:
            client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200,
                                                                                             json=handler_body)))
            adapter = GeminiProvider(api_key="AIza" + "z" * 35, client=client, local_only=lambda: False)
            return adapter.execute(NodeRequest(modality=Modality.LLM, prompt="hi", model=handler_body["modelVersion"]))

        body = {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1_000_000, "candidatesTokenCount": 0}}
        priced = ledger.record_response(reply({**body, "modelVersion": "gemini-3.5-flash-lite"}))
        assert priced is not None and priced["cost_usd"] == pytest.approx(0.30)
        assert priced["pricing_missing"] is False and priced["provider"] == "gemini"
        unpriced = ledger.record_response(reply({**body, "modelVersion": "gemini-9-ultra"}))
        assert unpriced is not None and unpriced["cost_usd"] == 0.0 and unpriced["pricing_missing"] is True
        summary = ledger.get_session_summary()
        assert summary["calls"] == 4 and summary["pricing_missing"] == 2
    finally:
        ledger.close()
