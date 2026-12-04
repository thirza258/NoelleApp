"""Ollama runtime provider: request shapes, NDJSON streaming, telemetry, errors and address policy.

All HTTP goes through ``httpx.MockTransport``; no server is contacted.
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any, Callable

import httpx
import pytest

from noelle.providers.base import Modality, NodeRequest
from noelle.providers.ollama_provider import (
    DEFAULT_BASE_URL,
    OllamaProvider,
    is_loopback_url,
    modalities_from_details,
    normalize_base_url,
)
from noelle.providers.provider import Provider, ProviderError

BASE = "http://127.0.0.1:11434"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

TAGS = {"models": [
    {"name": "llama3.2:latest", "details": {"family": "llama", "families": ["llama"]}},
    {"name": "llava:7b", "details": {"family": "llama", "families": ["llama", "clip"]}},
    {"name": "nomic-embed-text:latest", "details": {"family": "nomic-bert", "families": ["nomic-bert"]}},
]}
SHOW = {
    "llama3.2:latest": {"capabilities": ["completion", "tools"], "model_info": {"llama.context_length": 131072}},
    "llava:7b": {"capabilities": ["completion", "vision"]},
    "nomic-embed-text:latest": {"capabilities": ["embedding"]},
}
DONE_STATS = {"done": True, "done_reason": "stop", "prompt_eval_count": 12, "eval_count": 8,
              "eval_duration": 400_000_000, "total_duration": 900_000_000, "load_duration": 100_000_000}


class Server:
    """A scripted Ollama server for MockTransport; records every request."""

    def __init__(self, **overrides: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self.overrides = overrides

    def bodies(self, path: str) -> list[dict[str, Any]]:
        return [json.loads(r.content or b"{}") for r in self.requests if r.url.path == path]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path in self.overrides:
            return self.overrides[path](request)
        if path == "/api/tags":
            return httpx.Response(200, json=TAGS)
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.12.3"})
        if path == "/api/show":
            name = json.loads(request.content)["model"]
            if name not in SHOW:
                return httpx.Response(404, json={"error": f"model '{name}' not found"})
            return httpx.Response(200, json=SHOW[name])
        if path == "/api/chat":
            body = json.loads(request.content)
            if body.get("stream"):
                lines = [{"message": {"role": "assistant", "content": "Hal"}, "done": False},
                         {"message": {"role": "assistant", "content": "o!"}, "done": False},
                         {"message": {"role": "assistant", "content": ""}, "model": body["model"], **DONE_STATS}]
                return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode() + b"\n")
            return httpx.Response(200, json={"model": body["model"], "message": {"role": "assistant",
                                                                                  "content": "Halo!"}, **DONE_STATS})
        if path == "/api/embed":
            body = json.loads(request.content)
            vectors = [[0.1 * (i + 1), 0.2, 0.3] for i, _ in enumerate(body["input"])]
            return httpx.Response(200, json={"model": body["model"], "embeddings": vectors,
                                             "prompt_eval_count": 6, "total_duration": 50_000_000})
        return httpx.Response(404, text="404 page not found")


def provider(server: Server, **kwargs: Any) -> OllamaProvider:
    client = httpx.Client(transport=httpx.MockTransport(server))
    return OllamaProvider(base_url=kwargs.pop("base_url", BASE), client=client, local_only=lambda: False, **kwargs)


def test_implements_both_provider_layers_and_is_local() -> None:
    adapter = OllamaProvider(base_url=BASE)
    assert isinstance(adapter, Provider)
    assert adapter.is_local and adapter.id == "ollama"
    assert adapter.get_capabilities().modalities == {"llm", "vision", "embedding"}
    assert adapter.estimate_cost(NodeRequest(modality=Modality.LLM, prompt="x")) == 0.0
    caps = adapter.capabilities()
    assert caps.embedding and caps.vision and not caps.audio_input and not caps.audio_output
    assert caps.to_dict()["model_dependent"] == ["vision"]


def test_lists_models_and_classifies_them_from_show_capabilities() -> None:
    server = Server()
    adapter = provider(server)
    models = {m["id"]: m for m in adapter.classify_models()}
    assert models["llama3.2:latest"]["modalities"] == ["llm"]
    assert models["llama3.2:latest"]["context_length"] == 131072
    assert models["llava:7b"]["modalities"] == ["llm", "vision"]
    assert models["nomic-embed-text:latest"]["modalities"] == ["embedding"]
    assert all(m["reported"] for m in models.values())
    assert adapter.get_capabilities().supported_models == list(models)


def test_family_heuristics_are_used_when_the_server_reports_no_capabilities() -> None:
    assert modalities_from_details("llava:13b") == (("llm", "vision"), False)
    assert modalities_from_details("mxbai-embed-large") == (("embedding",), False)
    assert modalities_from_details("qwen2.5:7b", {"details": {"family": "qwen2"}}) == (("llm",), False)
    assert modalities_from_details("x", capabilities=["completion", "vision"]) == (("llm", "vision"), True)


def test_chat_sends_options_and_execute_reports_token_telemetry() -> None:
    server = Server()
    adapter = provider(server)
    response = adapter.execute(NodeRequest(modality=Modality.LLM, prompt="Halo?", system_prompt="Singkat.",
                                           model="llama3.2", temperature=0.3, max_tokens=64,
                                           extra={"top_p": 0.9, "context_limit": 4096}))
    assert response.is_success and response.output == "Halo!"
    body = server.bodies("/api/chat")[-1]
    assert body["stream"] is False and body["model"] == "llama3.2"
    assert body["messages"] == [{"role": "system", "content": "Singkat."}, {"role": "user", "content": "Halo?"}]
    assert body["options"] == {"temperature": 0.3, "top_p": 0.9, "num_predict": 64, "num_ctx": 4096}
    tel = response.telemetry
    assert (tel.input_tokens, tel.output_tokens, tel.cost_usd) == (12, 8, 0.0)
    assert tel.tokens_per_second == pytest.approx(20.0)  # 8 tokens / 0.4 s of eval time
    assert tel.compute_ms == pytest.approx(900.0)
    assert response.raw_payload["load_ms"] == pytest.approx(100.0)


def test_streaming_parses_ndjson_in_both_layers() -> None:
    server = Server()
    adapter = provider(server)
    assert list(adapter.stream_chat([{"role": "user", "content": "hi"}], model="llama3.2")) == ["Hal", "o!"]
    assert adapter.last_metrics["output_tokens"] == 8

    response = adapter.execute(NodeRequest(modality=Modality.LLM, prompt="hi", model="llama3.2", stream=True))
    assert response.is_success and response.output == "Halo!"
    assert response.raw_payload["streamed"] is True and response.raw_payload["ttft_ms"] >= 0.0
    assert response.telemetry.output_tokens == 8
    assert server.bodies("/api/chat")[-1]["stream"] is True


def test_stream_error_lines_raise_a_provider_error() -> None:
    def broken(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"error": "model ran out of memory"}\n')

    adapter = provider(Server(**{"/api/chat": broken}))
    with pytest.raises(ProviderError) as info:
        list(adapter.stream_chat([{"role": "user", "content": "hi"}], model="llama3.2"))
    assert "out of memory" in info.value.info.message


def test_embeddings_batch_and_fall_back_to_the_legacy_endpoint() -> None:
    server = Server()
    adapter = provider(server)
    assert adapter.embed(["a", "b"], model="nomic-embed-text") == [[pytest.approx(0.1), 0.2, 0.3],
                                                                   [pytest.approx(0.2), 0.2, 0.3]]
    response = adapter.execute(NodeRequest(modality=Modality.EMBEDDING, texts=["a"], model="nomic-embed-text"))
    assert response.is_success and response.telemetry.input_tokens == 6
    assert response.raw_payload["dimension"] == 3

    def legacy(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embedding": [1.0, 2.0]})

    old = Server(**{"/api/embeddings": legacy})
    old.overrides["/api/embed"] = lambda _r: httpx.Response(404, text="404 page not found")
    assert provider(old).embed(["x", "y"], model="nomic-embed-text") == [[1.0, 2.0], [1.0, 2.0]]


def test_vision_sends_base64_images_and_refuses_text_only_models(tmp_path: Any) -> None:
    server = Server()
    adapter = provider(server)
    response = adapter.execute(NodeRequest(modality=Modality.VISION, prompt="Apa ini?", model="llava:7b",
                                           image_bytes=PNG))
    assert response.is_success
    message = server.bodies("/api/chat")[-1]["messages"][-1]
    assert message["content"] == "Apa ini?"
    assert base64.b64decode(message["images"][0]) == PNG

    image = tmp_path / "x.png"
    image.write_bytes(PNG)
    assert adapter.vision(str(image), "Apa ini?", model="llava:7b") == "Halo!"

    refused = adapter.execute(NodeRequest(modality=Modality.VISION, prompt="?", model="llama3.2:latest",
                                          image_bytes=PNG))
    assert refused.is_error and "cannot read images" in (refused.error_message or "")
    assert refused.raw_payload["error"]["code"] == "UNSUPPORTED_TASK"


def test_not_running_is_a_clear_typed_error() -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    adapter = OllamaProvider(base_url=BASE, client=httpx.Client(transport=httpx.MockTransport(refused)),
                             local_only=lambda: False)
    with pytest.raises(ProviderError) as info:
        adapter.list_models()
    assert info.value.code == "OLLAMA_NOT_RUNNING"
    assert "Ollama is not running" in info.value.info.message and BASE in info.value.info.message

    response = adapter.execute(NodeRequest(modality=Modality.LLM, prompt="hi", model="llama3.2"))
    assert response.is_error and "Ollama is not running" in (response.error_message or "")
    health = adapter.health()
    assert health["reachable"] is False and health["error"]["code"] == "OLLAMA_NOT_RUNNING"
    ok, message = adapter.test_connection()
    assert not ok and "not running" in message


def test_missing_model_suggests_pulling_it() -> None:
    def missing(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model \"qwen3\" not found, try pulling it first"})

    adapter = provider(Server(**{"/api/chat": missing}))
    with pytest.raises(ProviderError) as info:
        adapter.chat([{"role": "user", "content": "hi"}], model="qwen3")
    assert info.value.code == "MODEL_NOT_FOUND" and "ollama pull qwen3" in info.value.info.message


def test_speech_and_image_generation_are_unsupported() -> None:
    adapter = OllamaProvider(base_url=BASE)
    for call in (lambda: adapter.transcribe("a.wav"), lambda: adapter.synthesize("hi"),
                 lambda: adapter.generate_image("cat")):
        with pytest.raises(ProviderError) as info:
            call()
        assert info.value.code == "UNSUPPORTED_TASK"
    response = adapter.execute(NodeRequest(modality=Modality.STT, model="m"))
    assert response.is_error and "cannot run 'stt'" in (response.error_message or "")


def test_health_and_test_connection_report_model_count() -> None:
    adapter = provider(Server())
    health = adapter.health()
    assert health["reachable"] and health["models"] == 3 and health["version"] == "0.12.3"
    assert health["on_device"] is True
    assert adapter.test_connection() == (True, "Ollama 0.12.3 is running (3 models installed).")


@pytest.mark.parametrize("url, expected", [
    ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
    ("localhost:11434/", "http://localhost:11434"),
    ("http://[::1]:11434", "http://[::1]:11434"),
    ("http://192.168.1.20:11434", "http://192.168.1.20:11434"),
    ("http://gpu-box.local:11434", "http://gpu-box.local:11434"),
    ("", DEFAULT_BASE_URL),
])
def test_loopback_and_lan_addresses_are_accepted(url: str, expected: str) -> None:
    assert normalize_base_url(url) == expected


@pytest.mark.parametrize("url", ["http://8.8.8.8:11434", "https://ollama.example.com", "ftp://127.0.0.1",
                                 "http://user:pw@127.0.0.1:11434"])
def test_public_or_odd_addresses_are_refused(url: str) -> None:
    with pytest.raises(ProviderError) as info:
        normalize_base_url(url)
    assert info.value.code == "OLLAMA_URL_NOT_ALLOWED"
    adapter = OllamaProvider(base_url=url, local_only=lambda: False)
    assert adapter.execute(NodeRequest(modality=Modality.LLM, prompt="x", model="m")).is_error


def test_a_lan_server_is_egress_refused_in_local_only_mode() -> None:
    assert is_loopback_url("http://127.0.0.1:11434") and not is_loopback_url("http://10.0.0.5:11434")
    server = Server()
    adapter = OllamaProvider(base_url="http://10.0.0.5:11434",
                             client=httpx.Client(transport=httpx.MockTransport(server)), local_only=lambda: True)
    with pytest.raises(ProviderError) as info:
        adapter.list_models()
    assert info.value.code == "LOCAL_ONLY" and server.requests == []
    on_device = OllamaProvider(base_url=BASE, client=httpx.Client(transport=httpx.MockTransport(server)),
                               local_only=lambda: True)
    assert on_device.list_models()  # loopback stays allowed in Local-only mode


def test_provider_is_cloud_follows_the_configured_address(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.config.settings import get_settings
    from noelle.providers import registry
    from noelle.workflow.nodes import provider_is_cloud

    registry.ensure_default_providers()
    monkeypatch.setitem(registry._registry, "ollama", OllamaProvider())
    settings = get_settings()
    settings.set("ollama.base_url", "http://127.0.0.1:11434")
    assert provider_is_cloud("ollama") is False
    settings.set("ollama.base_url", "http://192.168.0.7:11434")
    assert provider_is_cloud("ollama") is True  # another computer: consent needed, blocked in Local-only
    settings.set("ollama.base_url", "https://ollama.example.com")
    assert provider_is_cloud("ollama") is True
    assert provider_is_cloud("local") is False and provider_is_cloud("openai") is True


def test_registry_registers_ollama_and_validates_its_modalities() -> None:
    from noelle.providers.registry import get_provider, validate_node_target

    assert isinstance(get_provider("ollama"), OllamaProvider)
    assert validate_node_target("ollama", "embedding") == (True, "")
    valid, reason = validate_node_target("ollama", "stt")
    assert not valid and "stt" in reason


def test_prompts_are_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    adapter = OllamaProvider(base_url=BASE, client=httpx.Client(transport=httpx.MockTransport(refused)),
                             local_only=lambda: False)
    with caplog.at_level(logging.DEBUG, logger="noelle.providers.ollama"):
        adapter.execute(NodeRequest(modality=Modality.LLM, prompt="SECRET-PROMPT-TEXT", model="llama3.2"))
    assert "SECRET-PROMPT-TEXT" not in caplog.text
