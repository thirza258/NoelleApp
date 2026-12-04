"""PRD §4 node parameters: request shaping, provider notes, post-processing and manifest round-trips."""

from __future__ import annotations

import io
import json
import math
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

from noelle.providers import registry
from noelle.providers.base import NodeResponse, ProviderCapabilities, TelemetryRecord
from noelle.workflow import nodes
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import (
    NODE_PARAMETER_SPECS,
    create_node,
    estimate_tokens,
    match_dimensions,
    parse_boxes,
    resample_wav,
    wav_info,
)


class Ctx:
    def __init__(self) -> None:
        self.telemetry: dict[str, TelemetryRecord] = {}

    def record_telemetry(self, node_id: str, record: TelemetryRecord) -> None:
        self.telemetry[node_id] = record


class Fake:
    """Scriptable provider: ``outputs`` are returned in order (the last one repeats)."""

    def __init__(self, pid: str, *, outputs: list[Any] | None = None, support: dict[str, frozenset[str]] | None = None,
                 is_local: bool = True, raw: dict[str, Any] | None = None, latency_ms: float = 500.0) -> None:
        self.id, self.name, self.is_local = pid, f"Fake {pid}", is_local
        self.outputs = outputs or ["ok"]
        self.requests: list[Any] = []
        self.raw = raw or {}
        self.latency_ms = latency_ms
        if support is not None:
            self.node_parameter_support = support

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider_id=self.id, display_name=self.name, is_local=self.is_local,
                                    modalities={"llm", "embedding", "stt", "tts", "vision"})

    def estimate_cost(self, _request: Any) -> float:
        return 0.0

    def execute(self, request: Any) -> NodeResponse:
        self.requests.append(request)
        output = self.outputs[min(len(self.requests) - 1, len(self.outputs) - 1)]
        if isinstance(output, Exception):
            return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=1.0), provider_id=self.id,
                                model_id=request.model, is_error=True, error_message=str(output))
        return NodeResponse(output=output, telemetry=TelemetryRecord(latency_ms=self.latency_ms),
                            provider_id=self.id, model_id=request.model, raw_payload=dict(self.raw))


@pytest.fixture()
def install(monkeypatch: pytest.MonkeyPatch) -> Any:
    registry.ensure_default_providers()

    def put(provider: Any) -> Any:
        monkeypatch.setitem(registry._registry, provider.id, provider)
        return provider

    return put


def wav_bytes(rate: int, frames: int, *, channels: int = 1, width: int = 2) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(rate)
        if width == 1:
            data = bytes((128 + int(100 * math.sin(i / 7))) % 256 for i in range(frames) for _ in range(channels))
        else:
            data = b"".join(int(8000 * math.sin(i / 7)).to_bytes(width, "little", signed=True)
                            for i in range(frames) for _ in range(channels))
        writer.writeframes(data)
    return buffer.getvalue()


# ---------------------------------------------------------------- manifests
def test_node_parameters_round_trip_through_json_and_yaml_manifests(tmp_path: Path) -> None:
    graph = WorkflowGraph(id="wf-specs", name="Specs", privacy_mode=PrivacyMode.HYBRID)
    params = {
        "llm": {"temperature": 0.2, "top_p": 0.9, "max_tokens": 256, "context_limit": 4096,
                "truncation": "keep_start", "stream": True},
        "embedding": {"pooling": "cls", "dimensions": 256, "dimension_mismatch": "error", "normalize": False},
        "stt": {"language": "en", "timestamps": True, "temperature_fallback": "0.0, 0.2, 0.4"},
        "tts": {"voice": "af_heart", "rate": 1.25, "pitch": -2.0, "sample_rate": 16000},
        "vision": {"task": "localize"},
        "rag": {"top_k": 5, "token_budget": 512},
    }
    for node_type, values in params.items():
        graph.add_node(create_node(node_type, f"{node_type}_1", provider_id="local", parameters=dict(values)))
    for suffix in ("json", "yaml"):
        path = graph.save(tmp_path / f"wf.{suffix}")
        loaded = WorkflowGraph.load(path)
        for node_type, values in params.items():
            node = loaded.nodes[f"{node_type}_1"]
            assert node.parameters == values, (suffix, node_type)
        assert loaded.nodes["llm_1"].build_request({"prompt": "hi"}).extra == \
            graph.nodes["llm_1"].build_request({"prompt": "hi"}).extra


def test_every_spec_has_a_default_of_its_kind() -> None:
    for node_type, specs in NODE_PARAMETER_SPECS.items():
        for spec in specs:
            if spec.kind == "choice":
                assert spec.default in [value for _label, value in spec.choices], (node_type, spec.key)
            elif spec.kind in ("int", "float"):
                assert spec.minimum is not None and spec.minimum <= spec.default <= spec.maximum


# ---------------------------------------------------------------- LLM
def test_llm_context_limit_truncates_context_first_and_reserves_the_answer() -> None:
    node = create_node("llm", "llm_1", provider_id="openai", parameters={"context_limit": 400, "max_tokens": 100})
    context, prompt = "A" * 4000, "Ringkas dokumen ini."
    req = node.build_request({"prompt": prompt, "context": context})
    assert req.max_tokens == 100
    assert req.extra["context_limit"] == 400 and req.extra["truncated_tokens"] > 0
    assert prompt in req.prompt  # the question survives; the context was cut
    assert estimate_tokens(req.prompt) <= 300 + estimate_tokens("Context:\n\n\nQuery:\n")

    keep_start = create_node("llm", "llm_2", parameters={"context_limit": 100, "max_tokens": 50,
                                                         "truncation": "keep_start"})
    text = "START " + "x" * 2000 + " END"
    req = keep_start.build_request({"prompt": text})
    assert req.prompt.startswith("START") and not req.prompt.endswith("END")
    req = create_node("llm", "llm_3", parameters={"context_limit": 100, "max_tokens": 50}).build_request(
        {"prompt": text})
    assert req.prompt.endswith("END") and not req.prompt.startswith("START")


def test_local_context_is_clamped_to_the_vram_limit_but_cloud_is_not() -> None:
    params = {"context_limit": 8192, "vram_context_limit": 2048, "max_tokens": 4096}
    local = create_node("llm", "a", provider_id="local", parameters=dict(params))
    assert local.context_budget() == (2048, "vram")
    req = local.build_request({"prompt": "hi"})
    assert req.extra["context_limit"] == 2048 and req.max_tokens == 1536  # 3/4 of the window at most
    cloud = create_node("llm", "b", provider_id="openai", parameters=dict(params))
    assert cloud.context_budget() == (8192, "user")
    assert create_node("llm", "c").build_request({"prompt": "hi"}).extra == {}


def test_llm_stream_and_top_p_reach_the_request_and_unsupported_ones_are_noted(install: Any) -> None:
    fake = install(Fake("fakelocal", support={"llm": frozenset()}))
    node = create_node("llm", "llm_1", provider_id="fakelocal", parameters={"stream": True, "top_p": 0.8})
    req = node.build_request({"prompt": "hi"})
    assert req.stream is True and req.extra["top_p"] == 0.8
    out = node.execute({"prompt": "hi"}, Ctx())
    assert out["text"] == "ok" and fake.requests
    assert any("Top-p is not supported" in note for note in out["notes"])
    assert any("cannot stream" in note for note in out["notes"])


def test_llm_streams_through_stream_chat_for_cloud_providers(install: Any) -> None:
    class Streaming(Fake):
        def __init__(self) -> None:
            super().__init__("fakecloud", is_local=False, support={"llm": frozenset({"stream", "top_p"})})
            self.last_metrics: dict[str, Any] = {"stale": True}
            self.calls: list[dict[str, Any]] = []

        def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> Any:
            self.calls.append({"messages": messages, "model": model, **params})
            yield "Ha"
            yield "lo"
            self.last_metrics = {"input_tokens": 11, "output_tokens": 2, "cost_usd": 0.0004}

    fake = install(Streaming())
    node = create_node("llm", "llm_1", provider_id="fakecloud", model_id="m",
                       parameters={"stream": True, "top_p": 0.5, "system_prompt": "Singkat."})
    ctx = Ctx()
    out = node.execute({"prompt": "hi"}, ctx)
    assert out["text"] == "Halo" and out["ttft_ms"] is not None and "notes" not in out
    assert fake.requests == []  # streamed, not executed
    assert fake.calls[0]["messages"][0] == {"role": "system", "content": "Singkat."}
    assert fake.calls[0]["top_p"] == 0.5
    tel = ctx.telemetry["llm_1"]
    assert (tel.input_tokens, tel.output_tokens, tel.cost_usd, tel.cost_known) == (11, 2, 0.0004, True)


# ---------------------------------------------------------------- embeddings
def test_embedding_dimension_matching_normalisation_and_cosine_scores(install: Any) -> None:
    install(Fake("fakelocal", outputs=[[[3.0, 4.0, 12.0], [3.0, 4.0, 0.0], [-3.0, -4.0, 5.0]], [[3.0, 4.0, 9.0]]],
                 support={"embedding": frozenset()}))
    node = create_node("embedding", "emb", provider_id="fakelocal",
                       parameters={"dimensions": 2, "pooling": "cls"})
    out = node.execute({"texts": ["q", "d1", "d2"]}, Ctx())
    assert out["dimension"] == 2 and all(len(v) == 2 for v in out["embeddings"])
    assert math.isclose(sum(x * x for x in out["embedding"]), 1.0)
    assert out["scores"] == [pytest.approx(1.0), pytest.approx(-1.0)]
    assert any("truncated from 3 to 2" in note for note in out["notes"])
    assert any("Pooling is not supported" in note for note in out["notes"])

    reference = node.execute({"texts": ["d1"], "reference": [0.6, 0.8]}, Ctx())
    assert reference["scores"] == [pytest.approx(1.0)]


def test_embedding_dimension_mismatch_can_stop_the_node(install: Any) -> None:
    install(Fake("fakelocal", outputs=[[[1.0, 0.0, 0.0]]]))
    strict = create_node("embedding", "emb", provider_id="fakelocal",
                         parameters={"dimensions": 2, "dimension_mismatch": "error"})
    with pytest.raises(RuntimeError, match="3-dimensional vectors but 2 were expected"):
        strict.execute({"text": "x"}, Ctx())
    with pytest.raises(ValueError):
        match_dimensions([[1.0, 2.0]], 4)  # shorter vectors can never be padded


def test_non_vector_embedding_outputs_pass_through(install: Any) -> None:
    install(Fake("fakelocal", outputs=["not a vector"]))
    out = create_node("embedding", "emb", provider_id="fakelocal").execute({"text": "x"}, Ctx())
    assert out["embedding"] == "not a vector" and out["scores"] == []


# ---------------------------------------------------------------- speech to text
def test_stt_temperature_fallback_retries_until_a_transcript_arrives(install: Any) -> None:
    fake = install(Fake("fakelocal", outputs=["", RuntimeError("decode failed"), "halo dunia"],
                        support={"stt": frozenset({"timestamps", "temperature_fallback"})},
                        raw={"chunks": [{"timestamp": [0.0, 1.2], "text": " halo dunia "}]}))
    node = create_node("stt", "stt", provider_id="fakelocal",
                       parameters={"temperature_fallback": "0.0, 0.2, 0.4", "timestamps": True, "language": "id"})
    out = node.execute({"audio": b"RIFF"}, Ctx())
    assert out["transcript"] == "halo dunia" and out["temperature"] == 0.4
    assert [r.extra["temperature"] for r in fake.requests] == [0.0, 0.2, 0.4]
    assert all(r.extra["timestamps"] is True and r.language == "id" for r in fake.requests)
    assert out["segments"] == [{"start": 0.0, "end": 1.2, "text": "halo dunia"}]
    assert any("fallback temperature 0.4" in note for note in out["notes"])


def test_stt_without_temperature_support_tries_once_and_says_so(install: Any) -> None:
    fake = install(Fake("fakelocal", outputs=[""], support={"stt": frozenset({"timestamps"})}))
    node = create_node("stt", "stt", provider_id="fakelocal", parameters={"temperature_fallback": "0, 0.5"})
    out = node.execute({"audio": b"x"}, Ctx())
    assert len(fake.requests) == 1 and out["segments"] == []
    assert any("only the first fallback value" in note for note in out["notes"])


# ---------------------------------------------------------------- text to speech
@pytest.mark.parametrize("source, target", [(24_000, 16_000), (24_000, 48_000), (16_000, 24_000),
                                            (44_100, 48_000), (22_050, 16_000)])
def test_resampling_produces_the_expected_lengths(source: int, target: int) -> None:
    frames = 2400
    out = resample_wav(wav_bytes(source, frames), target)
    info = wav_info(out)
    assert info["sample_rate"] == target
    assert info["frames"] == round(frames * target / source)
    assert info["duration_s"] == pytest.approx(frames / source, abs=1 / source + 1 / target)


def test_resampling_keeps_channels_and_sample_width() -> None:
    stereo = wav_info(resample_wav(wav_bytes(16_000, 1000, channels=2), 48_000))
    assert (stereo["channels"], stereo["sample_width"], stereo["frames"]) == (2, 2, 3000)
    eight_bit = wav_info(resample_wav(wav_bytes(16_000, 800, width=1), 24_000))
    assert (eight_bit["sample_width"], eight_bit["frames"]) == (1, 1200)


def test_pure_python_and_linear_fallbacks_match_lengths(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = wav_bytes(24_000, 480)
    with wave.open(io.BytesIO(raw), "rb") as reader:
        frames = reader.readframes(reader.getnframes())
    assert len(nodes._resample_pure(frames, 1, 2, 480, 320)) == 320 * 2

    import builtins

    real_import = builtins.__import__

    def no_scipy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("scipy"):
            raise ImportError("scipy hidden for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_scipy)
    assert wav_info(resample_wav(raw, 16_000))["frames"] == 320


def test_tts_node_resamples_and_reports_rtf_and_audio_length(install: Any) -> None:
    fake = install(Fake("fakelocal", outputs=[wav_bytes(24_000, 24_000)], latency_ms=500.0,
                        support={"tts": frozenset({"rate", "pitch"})}))
    node = create_node("tts", "tts", provider_id="fakelocal",
                       parameters={"voice": "af_heart", "rate": 1.2, "pitch": 2.0, "sample_rate": 48_000})
    ctx = Ctx()
    out = node.execute({"text": "Halo"}, ctx)
    request = fake.requests[0]
    assert request.voice == "af_heart" and request.extra == {"rate": 1.2, "pitch": 2.0, "sample_rate": 48_000}
    assert wav_info(out["audio"])["sample_rate"] == 48_000 and out["sample_rate"] == 48_000
    assert out["audio_length_s"] == pytest.approx(1.0)
    assert out["generation_s"] == pytest.approx(0.5) and out["rtf"] == pytest.approx(0.5)
    assert ctx.telemetry["tts"].real_time_factor == pytest.approx(0.5)
    assert "notes" not in out


def test_tts_notes_unsupported_controls_and_non_wav_audio(install: Any) -> None:
    install(Fake("fakecloud", outputs=[b"ID3mp3-bytes"], is_local=False, support={"tts": frozenset({"rate"})}))
    out = create_node("tts", "tts", provider_id="fakecloud",
                      parameters={"pitch": 3.0, "sample_rate": 16_000}).execute({"text": "x"}, Ctx())
    assert out["audio"] == b"ID3mp3-bytes"
    assert any("Pitch is not supported" in note for note in out["notes"])
    assert any("did not return WAV" in note for note in out["notes"])
    quiet = create_node("tts", "tts2", provider_id="fakecloud").execute({"text": "x"}, Ctx())
    assert "notes" not in quiet  # nothing asked, nothing to report


# ---------------------------------------------------------------- vision & RAG
def test_vision_tasks_shape_the_prompt_and_parse_boxes(install: Any) -> None:
    answer = 'Here:\n```json\n[{"label": "invoice total", "box": [10, 20, 110, 60], "score": 0.9}]\n```'
    fake = install(Fake("fakelocal", outputs=[answer]))
    ocr = create_node("vision", "v1", provider_id="fakelocal", parameters={"task": "ocr"})
    assert "Extract all text" in ocr.build_request({}).prompt
    vqa = create_node("vision", "v2", provider_id="fakelocal").build_request({"prompt": "Berapa totalnya?"})
    assert vqa.prompt == "Berapa totalnya?" and vqa.extra == {"task": "vqa"}

    node = create_node("vision", "v3", provider_id="fakelocal", parameters={"task": "localize"})
    out = node.execute({"prompt": "the total"}, Ctx())
    assert "Locate the total" in fake.requests[-1].prompt and fake.requests[-1].extra == {"task": "localize"}
    assert out["boxes"] == [{"label": "invoice total", "box": [10.0, 20.0, 110.0, 60.0], "score": 0.9}]
    assert parse_boxes('{"objects": [{"name": "cat", "bbox": [0, 0, 1, 1]}]}') == \
        [{"label": "cat", "box": [0.0, 0.0, 1.0, 1.0]}]
    assert parse_boxes("no boxes here") == []


def test_vision_uses_native_boxes_when_the_backend_returns_them(install: Any) -> None:
    install(Fake("fakelocal", outputs=["two cats"], raw={"boxes": [{"label": "cat", "box": [1, 2, 3, 4]}]}))
    out = create_node("vision", "v", provider_id="fakelocal", parameters={"task": "localize"}).execute({}, Ctx())
    assert out["boxes"] == [{"label": "cat", "box": [1.0, 2.0, 3.0, 4.0]}]


def test_rag_prunes_context_to_the_token_budget() -> None:
    docs = ["alpha " * 100, "alpha beta " * 50, "gamma " * 100]
    node = create_node("rag", "rag", parameters={"top_k": 3, "token_budget": 200})
    out = node.execute({"query": "alpha beta", "documents": docs}, Ctx())
    assert out["context_tokens"] <= 200
    assert len(out["passages"]) < 3 or estimate_tokens(out["passages"][-1]) < estimate_tokens(docs[2])
    assert "pruned" in out["notes"][0]
    unlimited = create_node("rag", "rag2", parameters={"top_k": 3}).execute({"query": "a", "documents": docs}, Ctx())
    assert len(unlimited["passages"]) == 3 and "notes" not in unlimited


# ---------------------------------------------------------------- provider adapters honour the parameters
def test_openai_adapter_receives_top_p_speed_wav_and_stt_options() -> None:
    from noelle.providers.base import Modality, NodeRequest
    from noelle.providers.openai_provider import OpenAIProvider

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}})
        if request.url.path.endswith("/audio/speech"):
            return httpx.Response(200, content=wav_bytes(24_000, 240))
        return httpx.Response(200, json={"text": "halo", "segments": [{"start": 0, "end": 1, "text": "halo"}]})

    adapter = OpenAIProvider(api_key="sk-test", client=httpx.Client(transport=httpx.MockTransport(handler)))
    adapter.execute(NodeRequest(modality=Modality.LLM, prompt="hi", extra={"top_p": 0.7}))
    assert json.loads(seen[-1].content)["top_p"] == 0.7
    adapter.execute(NodeRequest(modality=Modality.TTS, prompt="hi", extra={"rate": 1.5, "sample_rate": 16000}))
    body = json.loads(seen[-1].content)
    assert body["speed"] == 1.5 and body["response_format"] == "wav"
    adapter.execute(NodeRequest(modality=Modality.TTS, prompt="hi"))
    assert json.loads(seen[-1].content)["response_format"] == "mp3"  # unchanged default
    stt = adapter.execute(NodeRequest(modality=Modality.STT, audio_bytes=b"RIFF", model="whisper-1",
                                      extra={"temperature": 0.2, "timestamps": True}))
    form = seen[-1].content.decode("latin-1")
    assert 'name="temperature"' in form and "verbose_json" in form and "segment" in form
    assert nodes.transcript_segments(stt.raw_payload) == [{"start": 0, "end": 1, "text": "halo"}]


def test_local_adapter_passes_top_p_timestamps_rate_and_pitch(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.providers.base import Modality, NodeRequest
    from noelle.providers.local_provider import LocalProvider

    calls: dict[str, Any] = {}
    adapter = LocalProvider(default_model="m")
    monkeypatch.setattr(adapter, "chat", lambda messages, **kw: calls.setdefault("chat", kw) and "ok")
    monkeypatch.setattr(adapter, "transcribe", lambda path, **kw: calls.setdefault("stt", kw) and
                        {"text": "t", "duration_s": 2.0, "chunks": [{"timestamp": [0, 1], "text": "t"}]})
    monkeypatch.setattr(adapter, "synthesize", lambda text, **kw: calls.setdefault("tts", kw) and {"audio": b""})
    adapter.execute(NodeRequest(modality=Modality.LLM, prompt="p", extra={"top_p": 0.6}))
    assert calls["chat"]["params"]["top_p"] == 0.6
    stt = adapter.execute(NodeRequest(modality=Modality.STT, audio_bytes=b"RIFF", extra={"timestamps": False}))
    assert calls["stt"]["timestamps"] is False and stt.raw_payload["chunks"]
    assert stt.telemetry.real_time_factor > 0
    adapter.execute(NodeRequest(modality=Modality.TTS, prompt="p", extra={"rate": 1.3, "pitch": -1.0}))
    assert (calls["tts"]["speed"], calls["tts"]["pitch"]) == (1.3, -1.0)
