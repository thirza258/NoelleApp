"""Dynamic capability discovery: live lists, key/privacy gating, cache TTL and graceful fallback.

Every HTTP request goes through ``httpx.MockTransport``; the request log proves which hosts
were (not) contacted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from noelle.providers import discovery
from noelle.providers.anthropic_provider import AnthropicProvider
from noelle.providers.base import ProviderCapabilities
from noelle.providers.discovery import (
    MODEL_DEPENDENT,
    SUPPORTED,
    UNSUPPORTED,
    CapabilityMatrix,
    DiscoveryService,
    ModelInfo,
    ProviderEntry,
    classify_openai_model,
    openrouter_modalities,
    static_entry,
)
from noelle.providers.gemini_provider import GeminiProvider
from noelle.providers.local_provider import LocalProvider
from noelle.providers.ollama_provider import OllamaProvider
from noelle.providers.openai_provider import OpenAIProvider
from noelle.providers.openrouter_provider import OpenRouterProvider

OLLAMA_TAGS = {"models": [{"name": "llama3.2:latest"}, {"name": "llava:7b"}, {"name": "nomic-embed-text:latest"}]}
OLLAMA_SHOW = {"llama3.2:latest": ["completion"], "llava:7b": ["completion", "vision"],
               "nomic-embed-text:latest": ["embedding"]}
OPENROUTER_MODELS = {"data": [
    {"id": "qwen/qwen-2.5-72b-instruct", "context_length": 131072,
     "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}},
    {"id": "anthropic/claude-3.5-sonnet", "architecture": {"modality": "text+image->text"}},
    {"id": "google/gemini-image", "architecture": {"input_modalities": ["text", "image"],
                                                   "output_modalities": ["image", "text"]}},
]}


class Settings:
    def __init__(self, **values: Any) -> None:
        self.values = {"privacy.local_only": False, **values}

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class Network:
    """MockTransport handler for every provider host; records (host, path) pairs."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.auth: dict[str, str] = {}
        self.fail: dict[str, Any] = {}

    def hosts(self) -> set[str]:
        return {host for host, _path in self.calls}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        self.calls.append((host, path))
        failure = self.fail.get(host)
        if isinstance(failure, int):
            return httpx.Response(failure, text="upstream broke")
        if failure == "refused":
            raise httpx.ConnectError("refused", request=request)
        if host == "127.0.0.1" or host.startswith("192.168."):
            if path == "/api/tags":
                return httpx.Response(200, json=OLLAMA_TAGS)
            if path == "/api/show":
                name = json.loads(request.content)["model"]
                return httpx.Response(200, json={"capabilities": OLLAMA_SHOW[name]})
        auth = request.headers.get("authorization") or request.headers.get("x-api-key") or \
            request.headers.get("x-goog-api-key") or ""
        self.auth[host] = auth
        if host == "openrouter.ai":
            return httpx.Response(200, json=OPENROUTER_MODELS)
        if host == "api.openai.com":
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}, {"id": "whisper-1"},
                                                      {"id": "text-embedding-3-small"}, {"id": "tts-1"},
                                                      {"id": "omni-moderation-latest"}]})
        if host == "api.anthropic.com":
            return httpx.Response(200, json={"data": [{"id": "claude-opus-5-5"}, {"id": "claude-haiku-5-5"}]})
        if host == "generativelanguage.googleapis.com":
            return httpx.Response(200, json={"models": [{"name": "models/gemini-4-hydrogen"},
                                                        {"name": "models/gemini-embedding-2"}]})
        return httpx.Response(404)


def adapters(ollama_url: str = "http://127.0.0.1:11434") -> list[Any]:
    return [LocalProvider(), OllamaProvider(base_url=ollama_url, local_only=lambda: False), OpenAIProvider(),
            OpenRouterProvider(), AnthropicProvider(), GeminiProvider()]


def make_service(tmp_path: Path, network: Network, *, keys: dict[str, str] | None = None,
                 settings: Settings | None = None, clock: Clock | None = None,
                 providers: list[Any] | None = None, facts_scan: Any = None) -> DiscoveryService:
    registered = providers if providers is not None else adapters()
    return DiscoveryService(settings=settings or Settings(), transport=httpx.MockTransport(network),
                            key_lookup=(keys or {}).get, clock=clock or Clock(),
                            cache_path=tmp_path / "cache" / "caps.json", providers=lambda: registered,
                            environment_scan=facts_scan or (lambda _facts: {"source": "shell", "backends": {},
                                                                            "engines": {}}))


def test_static_matrix_follows_the_adapters_without_network() -> None:
    matrix = CapabilityMatrix(providers={p.id: static_entry(p) for p in adapters()})
    assert matrix.cell("local", "stt") == SUPPORTED
    assert matrix.cell("ollama", "vision") == MODEL_DEPENDENT
    assert matrix.cell("ollama", "stt") == UNSUPPORTED
    assert matrix.cell("openrouter", "embedding") == UNSUPPORTED  # not wired in Noelle's adapter
    assert matrix.cell("openai", "diffusion") == UNSUPPORTED
    assert matrix.cell("anthropic", "tts") == UNSUPPORTED
    assert matrix.cell("gemini", "embedding") == SUPPORTED


def test_unknown_providers_use_their_declared_modalities() -> None:
    class Fake:
        id, name, is_local = "fakecloud", "Fake", False

        def get_capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(provider_id=self.id, display_name=self.name, is_local=False,
                                        modalities={"llm"})

    entry = static_entry(Fake())
    assert entry.cells["llm"] == SUPPORTED and entry.cells["stt"] == UNSUPPORTED


def test_without_keys_only_the_local_ollama_server_is_contacted(tmp_path: Path) -> None:
    network = Network()
    matrix = make_service(tmp_path, network).refresh()
    assert network.hosts() == {"127.0.0.1"}
    for pid in ("openai", "openrouter", "anthropic", "gemini"):
        entry = matrix.entry(pid)
        assert entry is not None and entry.status == "skipped" and "No API key" in entry.detail
    ollama = matrix.entry("ollama")
    assert ollama is not None and ollama.live
    assert ollama.models_for("vision") == ["llava:7b"]
    assert ollama.models_for("embedding") == ["nomic-embed-text:latest"]


def test_with_keys_every_live_list_is_parsed(tmp_path: Path) -> None:
    network = Network()
    keys = {"openai": "sk-openai-secret", "openrouter": "sk-or-secret", "anthropic": "sk-ant-secret",
            "gemini": "AIza" + "x" * 35}
    matrix = make_service(tmp_path, network, keys=keys).refresh()
    assert {"openrouter.ai", "api.openai.com", "api.anthropic.com",
            "generativelanguage.googleapis.com"} <= network.hosts()
    assert network.auth["openrouter.ai"] == "Bearer sk-or-secret"
    router = matrix.entry("openrouter")
    assert router is not None and router.live
    assert router.model("anthropic/claude-3.5-sonnet").modalities == ("llm", "vision")
    assert router.model("qwen/qwen-2.5-72b-instruct").context_length == 131072
    assert matrix.models("openrouter", "vision") == ["anthropic/claude-3.5-sonnet", "google/gemini-image"]
    assert matrix.models("openai", "stt") == ["whisper-1"]
    assert "omni-moderation-latest" not in matrix.models("openai")
    assert matrix.models("anthropic", "vision") == ["claude-opus-5-5", "claude-haiku-5-5"]
    assert matrix.models("gemini", "embedding") == ["gemini-embedding-2"]
    cache = (tmp_path / "cache" / "caps.json").read_text(encoding="utf-8")
    for secret in keys.values():
        assert secret not in cache  # keys are never cached


def test_local_only_mode_blocks_every_cloud_query(tmp_path: Path) -> None:
    network = Network()
    keys = {"openai": "sk-1", "openrouter": "sk-2", "anthropic": "sk-3", "gemini": "AIza" + "y" * 35}
    matrix = make_service(tmp_path, network, keys=keys, settings=Settings(**{"privacy.local_only": True})).refresh()
    assert network.hosts() == {"127.0.0.1"}  # the on-device Ollama server is still allowed
    entry = matrix.entry("openai")
    assert entry is not None and entry.status == "skipped" and "Local-only" in entry.detail

    lan = Network()
    lan_service = make_service(tmp_path / "lan", lan, keys=keys, settings=Settings(**{"privacy.local_only": True}),
                               providers=adapters("http://192.168.1.5:11434"))
    lan_matrix = lan_service.refresh()
    assert lan.calls == []  # a server on another computer is egress
    assert lan_matrix.entry("ollama").status == "skipped"


def test_cache_ttl_reuses_fresh_results_and_refetches_stale_ones(tmp_path: Path) -> None:
    network, clock = Network(), Clock()
    settings = Settings(**{"discovery.cache_ttl_s": 600})
    service = make_service(tmp_path, network, keys={"openai": "sk-1"}, settings=settings, clock=clock)
    service.refresh()
    first = len(network.calls)
    assert first > 0 and not service.is_stale()

    clock.now += 300
    service.refresh()
    assert len(network.calls) == first  # fresh: nothing fetched

    reloaded = make_service(tmp_path, network, keys={"openai": "sk-1"}, settings=settings, clock=clock)
    matrix = reloaded.current()  # a new process reads the cache file, offline
    assert len(network.calls) == first
    assert matrix.entry("openai").source == "cached" and matrix.models("openai", "stt") == ["whisper-1"]

    clock.now += 301
    assert reloaded.is_stale()
    reloaded.refresh()
    assert len(network.calls) > first

    calls = len(network.calls)
    reloaded.refresh(force=True)
    assert len(network.calls) > calls  # "Refresh providers" ignores the TTL


def test_failures_degrade_to_static_capabilities(tmp_path: Path) -> None:
    network = Network()
    network.fail = {"127.0.0.1": "refused", "openrouter.ai": 500}
    matrix = make_service(tmp_path, network, keys={"openrouter": "sk-or"}).refresh()
    ollama = matrix.entry("ollama")
    assert ollama.status == "unavailable" and "Ollama is not running" in ollama.detail
    assert ollama.cells == discovery.STATIC_MATRIX["ollama"]
    router = matrix.entry("openrouter")
    assert router.status == "error" and "HTTP 500" in router.detail
    assert router.cells == discovery.STATIC_MATRIX["openrouter"]
    assert matrix.check("openrouter", "llm", "qwen/qwen-2.5-72b-instruct").ok  # still usable
    assert matrix.check("ollama", "llm", "llama3.2").severity == "warning"  # flagged, never blocked
    assert not any(a.provider_id == "ollama" for a in matrix.alternatives("llm"))


def test_a_corrupt_cache_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "caps.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    service = make_service(tmp_path, Network())
    assert service.current().created_at == 0.0 and service.is_stale()


def test_check_blocks_only_definite_incompatibilities(tmp_path: Path) -> None:
    matrix = make_service(tmp_path, Network()).refresh()
    stt = matrix.check("openrouter", "stt", "deepseek/deepseek-chat")
    assert stt.blocking and "cannot run speech to text" in stt.reason
    vision = matrix.check("ollama", "vision", "llama3.2:latest")
    assert vision.blocking and "does not support vision" in vision.reason  # reported by the server
    assert matrix.check("ollama", "vision", "llava:7b").severity == "ok"
    assert matrix.check("ollama", "llm", "llama3.2").severity == "ok"  # name and name:latest match
    missing = matrix.check("ollama", "llm", "qwen3:8b")
    assert missing.severity == "warning" and "ollama pull qwen3:8b" in missing.reason
    unknown = matrix.check("openrouter", "vision", "some/unknown-model")
    assert unknown.severity == "warning"  # model-dependent and unconfirmed
    heuristic = matrix.check("openai", "stt", "gpt-4o")
    assert heuristic.severity == "warning"  # name-based knowledge never blocks
    assert matrix.check("nope", "llm").blocking


def test_alternatives_put_on_device_first_and_respect_cloud_permission(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discovery, "provider_on_device", lambda pid: pid in ("local", "ollama"))
    matrix = make_service(tmp_path, Network(), keys={"openai": "sk-1"}).refresh()
    stt = matrix.alternatives("stt", exclude="openrouter")
    assert [a.provider_id for a in stt] == ["local", "openai"]
    assert stt[1].model_id == "whisper-1" and not stt[1].on_device
    assert [a.provider_id for a in matrix.alternatives("stt", allow_cloud=False)] == ["local"]
    embed = matrix.alternatives("embedding", exclude="local")
    assert embed[0].provider_id == "ollama" and embed[0].model_id == "nomic-embed-text:latest"
    vision = matrix.alternatives("vision")
    gemini = next(a for a in vision if a.provider_id == "gemini")
    assert gemini.note == "needs an API key"
    assert vision.index(gemini) > vision.index(next(a for a in vision if a.provider_id == "openai"))


def test_worker_facts_can_mark_local_modalities_unsupported(tmp_path: Path) -> None:
    def worker(_facts: Any) -> dict[str, Any]:
        return discovery.scan_local_environment({"backends": {"transformers": False, "llama.cpp": True,
                                                              "kokoro": True}})

    matrix = make_service(tmp_path, Network(), facts_scan=worker).refresh()
    assert matrix.environment["source"] == "worker"
    assert matrix.cell("local", "llm") == SUPPORTED
    assert matrix.cell("local", "vision") == MODEL_DEPENDENT
    assert matrix.cell("local", "tts") == SUPPORTED
    assert matrix.cell("local", "stt") == UNSUPPORTED
    assert "Settings › Components" in matrix.check("local", "stt").reason

    shell = make_service(tmp_path / "shell", Network()).refresh()  # shell scans never block
    assert all(shell.cell("local", m) == SUPPORTED for m in discovery.MODALITIES)

    # A later process (or the headless CLI) reading that cache must not refuse local STT: an engine
    # may have been installed since. Only facts reported to the running process can block.
    restarted = make_service(tmp_path, Network())
    cached = restarted.current()
    assert cached.environment["source"] == "cached"
    assert cached.cell("local", "stt") == SUPPORTED and not cached.check("local", "stt").blocking


def test_classifiers() -> None:
    assert classify_openai_model("text-embedding-3-large") == ("embedding",)
    assert classify_openai_model("gpt-4o-mini-transcribe") == ("stt",)
    assert classify_openai_model("gpt-image-1") == ("diffusion",)
    assert classify_openai_model("gpt-4.1") == ("llm", "vision")
    assert openrouter_modalities({}) == ("llm",)
    assert openrouter_modalities({"architecture": {"modality": "text->text"}}) == ("llm",)


def test_matrix_round_trips_through_json() -> None:
    entry = ProviderEntry("ollama", "Ollama", True, {"llm": SUPPORTED}, [ModelInfo("m", ("llm",), 4096, True)],
                          source="live", detail="1 model found.", fetched_at=5.0)
    matrix = CapabilityMatrix(providers={"ollama": entry}, created_at=5.0, environment={"source": "shell"})
    again = CapabilityMatrix.from_dict(json.loads(json.dumps(matrix.to_dict())))
    assert again.to_dict() == matrix.to_dict()


def test_module_service_follows_noelle_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = discovery.service()
    assert discovery.service() is first
    old_cache = first.cache_path
    monkeypatch.setenv("NOELLE_HOME", str(tmp_path / "other"))
    assert discovery.service() is not first
    assert first.cache_path == old_cache  # a refresh still running keeps writing to its own home
    assert discovery.service().cache_path == tmp_path / "other" / "cache" / "provider_capabilities.json"
    matrix = discovery.current_matrix()  # static base over no discovery: never the network
    assert matrix.cell("ollama", "embedding") == SUPPORTED and matrix.created_at == 0.0


def test_validate_node_target_keeps_its_contract_and_checks_models(tmp_path: Path) -> None:
    from noelle.providers.registry import validate_node_target

    network = Network()
    service = make_service(tmp_path, network, providers=None)
    discovery.set_service(service)
    try:
        assert validate_node_target("local", "llm") == (True, "")
        service._providers = lambda: [OllamaProvider(base_url="http://127.0.0.1:11434", local_only=lambda: False)]
        service.refresh(force=True)
        ok, reason = validate_node_target("ollama", "vision", "llama3.2:latest")
        assert not ok and "does not support vision" in reason
        assert validate_node_target("ollama", "vision", "llava:7b") == (True, "")
    finally:
        discovery.set_service(None)
