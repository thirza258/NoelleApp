"""KPI: 100 % offline integrity — inference and retrieval make no outbound connection attempt.

A socket guard wraps ``socket.socket.connect`` / ``connect_ex``, ``socket.create_connection`` and
``socket.getaddrinfo``: loopback and local (AF_UNIX) addresses pass through; anything else is
recorded and refused before a packet can leave. The guarded paths run real Noelle code with fake
models: the transformers engine (generation with the real streamer, and perplexity), the
Evaluation Lab executor, hybrid RAG ingest and retrieval, and a chat completion through the API
server to a worker on 127.0.0.1. (ZeroMQ's C sockets bypass the Python socket module; Noelle
only ever points them at 127.0.0.1.)
"""

from __future__ import annotations

import ipaddress
import re
import socket
import threading
import zlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest

LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}


def is_local(address: Any) -> bool:
    if isinstance(address, (str, bytes)):  # AF_UNIX path
        return True
    if not isinstance(address, tuple) or not address:
        return False
    host = address[0]
    if host is None or host == "" or host == b"":
        return True  # passive / wildcard lookups never leave the machine
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    host = str(host).split("%", 1)[0].strip("[]").lower()
    if host in LOCAL_NAMES or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # a host name would need a DNS query


class SocketGuard:
    def __init__(self) -> None:
        self.attempts: list[tuple[str, str]] = []

    def check(self, what: str, address: Any) -> None:
        if not is_local(address):
            self.attempts.append((what, repr(address)))
            raise ConnectionRefusedError(f"offline guard: {what} to {address!r} blocked")


@pytest.fixture()
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[SocketGuard]:
    guard = SocketGuard()
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_create, real_getaddrinfo = socket.create_connection, socket.getaddrinfo

    def connect(self: socket.socket, address: Any) -> Any:
        guard.check("connect", address)
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> Any:
        guard.check("connect_ex", address)
        return real_connect_ex(self, address)

    def create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        guard.check("create_connection", address)
        return real_create(address, *args, **kwargs)

    def getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        guard.check("getaddrinfo", (host, port))
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    yield guard


# ============================================================================ the guard
def test_guard_blocks_outbound_and_allows_loopback(no_network: SocketGuard) -> None:
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("203.0.113.7", 443), timeout=0.1)  # TEST-NET-3: never routed
    with socket.socket() as sock, pytest.raises(ConnectionRefusedError):
        sock.connect(("198.51.100.1", 80))
    with socket.socket() as sock, pytest.raises(ConnectionRefusedError):
        sock.connect_ex(("2001:db8::1", 80, 0, 0))
    with pytest.raises(ConnectionRefusedError):
        socket.getaddrinfo("huggingface.co", 443)
    assert [what for what, _ in no_network.attempts] == ["create_connection", "connect", "connect_ex", "getaddrinfo"]

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=2):
            pass
    assert socket.getaddrinfo("localhost", 80)
    assert len(no_network.attempts) == 4


# =============================================================== transformers engine
class CharTokenizer:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 0
    bos_token_id = None
    model_max_length = 4096

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = True,
                 **_kwargs: Any) -> dict[str, Any]:
        import torch

        ids = [1 + (ord(ch) % 40) for ch in text][-256:]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids: Any, skip_special_tokens: bool = True, **_kwargs: Any) -> str:
        return "".join(chr(96 + int(i) % 26) for i in ids if int(i) != 0)


class TinyLM:
    """Generates five fixed tokens through the real streamer and scores text with fixed logits."""

    def __init__(self) -> None:
        import torch

        self.torch = torch
        self.device = torch.device("cpu")
        self.table = torch.linspace(-1.0, 1.0, 48 * 48).reshape(48, 48)

    def generate(self, input_ids: Any = None, attention_mask: Any = None, max_new_tokens: int = 8,
                 streamer: Any = None, stopping_criteria: Any = None, **_kwargs: Any) -> Any:
        streamer.put(input_ids)  # the prompt, skipped by the streamer
        sequence = input_ids
        for step in range(min(5, max_new_tokens)):
            token = self.torch.tensor([[2 + step]])
            sequence = self.torch.cat([sequence, token], dim=1)
            streamer.put(token[0])
            if stopping_criteria is not None and bool(stopping_criteria(sequence, None).all()):
                break
        streamer.end()
        return sequence

    def __call__(self, input_ids: Any, use_cache: bool = False, logits_to_keep: int | None = None) -> Any:
        logits = self.table[input_ids]
        return SimpleNamespace(logits=logits[:, -logits_to_keep:, :] if logits_to_keep else logits)


def test_transformers_generation_and_perplexity_stay_offline(no_network: SocketGuard) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from noelle.runtime.evaluation_runner import compute_perplexity
    from noelle.runtime.generation import TransformersTextEngine
    from noelle.runtime.protocol import GenerationParams

    engine = TransformersTextEngine(TinyLM(), CharTokenizer(), "cpu", {})
    pieces: list[str] = []
    result = engine.stream_chat([{"role": "user", "content": "Hello there"}],
                                GenerationParams(temperature=0.0, max_new_tokens=8),
                                stop_event=threading.Event(), on_text=pieces.append)
    assert result.completion_tokens == 5 and result.text == "".join(pieces) and result.text
    assert compute_perplexity(engine, "a short reference answer") is not None
    assert no_network.attempts == []


# =========================================================== evaluation executor
class FakeEngine:
    engine = "llama_cpp"

    def stream_chat(self, messages: list[dict[str, Any]], params: Any, *, stop_event: threading.Event,
                    on_text: Any, system_prompt: str | None = None) -> Any:
        from noelle.runtime.generation import GenerationResult

        return GenerationResult(text="Paris, since 1999.", prompt_tokens=4, completion_tokens=4, ttft_ms=5.0,
                                tokens_per_second=80.0, total_ms=50.0, peak_memory_bytes=None, finish_reason="stop")


class FakeManager:
    device = "cpu"

    def __init__(self) -> None:
        self.loaded: dict[str, Any] = {}

    def resident_sizes(self) -> dict[str, int]:
        return {}

    def resolve_device(self, _spec: Any) -> str:
        return "cpu"

    def resolve_source(self, _spec: Any) -> str:
        return "/fake"

    def estimate_bytes(self, *_args: Any) -> int:
        return 1

    def budget(self) -> Any:
        from noelle.runtime.preflight import MemoryBudget

        return MemoryBudget(10**10, 0.1, 10**10, "cpu")

    def ensure(self, spec: Any, on_status: Any = None) -> Any:
        loaded = SimpleNamespace(key=spec.key("cpu"), engine=FakeEngine(), engine_name="llama_cpp", device="cpu",
                                 memory_bytes=1, load_ms=1.0)
        self.loaded[loaded.key] = loaded
        return loaded

    def get(self, key: str) -> Any:
        return self.loaded.get(key)

    @contextmanager
    def pinned(self, *_keys: str) -> Iterator[None]:
        yield

    def touch(self, _key: str) -> None:
        return None

    def unload(self, key: str) -> bool:
        return self.loaded.pop(key, None) is not None

    def unload_matching(self, _model_id: str | None = None) -> list[str]:
        return []


def test_evaluation_lab_run_stays_offline(no_network: SocketGuard) -> None:
    from noelle.runtime.evaluation_runner import run_evaluation

    cases = [{"id": "q1", "prompt": "Capital of France?", "expected": "Paris", "scorer": "contains"},
             {"id": "q2", "prompt": "Say hi.", "scorer": "none"}]
    result = run_evaluation(FakeManager(), {"models": [{"model_id": "org/m"}], "cases": cases},
                            stop_event=threading.Event(), emit=lambda *_args: None)
    summary = result["models"][0]["summary"]
    assert summary["accuracy"] == 1.0 and summary["hallucination_rate"] == 1.0  # "1999" is unsupported
    assert no_network.attempts == []


# ===================================================================== retrieval
class HashEmbedder:
    dimension = 64

    def encode(self, texts: list[str], normalize: bool = True, **_kwargs: Any) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                out[row, zlib.crc32(word.encode()) % self.dimension] += 1.0
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return out


def test_rag_ingest_and_every_retrieval_mode_stay_offline(no_network: SocketGuard, tmp_path: Path) -> None:
    from noelle.runtime.rag_engine import RagEngine

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Router\n\nError E4471 means the firmware update failed.", encoding="utf-8")
    (docs / "b.txt").write_text("Penguins huddle through the Antarctic winter.", encoding="utf-8")
    (docs / "page.html").write_text("<html><body><p>Coral reefs shelter fish.</p></body></html>", encoding="utf-8")
    engine = RagEngine(tmp_path / "store")
    try:
        result = engine.ingest("kb", [str(p) for p in sorted(docs.iterdir())], HashEmbedder(), embedding_model="h")
        assert result["documents_added"] == 3
        for mode in ("dense", "keyword", "hybrid"):
            assert engine.query("kb", "E4471 firmware", HashEmbedder(), retrieval_mode=mode)[0]["source"] == "a.md"
        assert engine.delete_document("kb", str(docs / "b.txt"))
    finally:
        engine.close()
    assert no_network.attempts == []


# ====================================================== API server -> local worker
def test_chat_completion_through_the_api_server_stays_offline(no_network: SocketGuard, tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    import zmq
    from fastapi.testclient import TestClient

    from noelle.app.services.model_registry import ModelRecord, ModelRegistry
    from noelle.runtime import server_service
    from noelle.runtime.protocol import Command, Event, make_event, parse_request

    ctx = zmq.Context()
    router = ctx.socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    running = threading.Event()
    running.set()

    def serve() -> None:
        poller = zmq.Poller()
        poller.register(router, zmq.POLLIN)
        while running.is_set():
            if not dict(poller.poll(10)).get(router):
                continue
            frames = router.recv_multipart()
            rid, cmd, _payload, _auth = parse_request(frames[-1])
            if cmd == Command.GENERATE_STREAM:
                for event, data in ((Event.ACK, {"queued": False}), (Event.TOKEN_STREAM, {"text": "Hi"}),
                                    (Event.GENERATION_COMPLETE, {"text": "Hi", "metrics": {
                                        "prompt_tokens": 2, "completion_tokens": 1, "finish_reason": "stop"}})):
                    router.send_multipart([frames[0], make_event(rid, event, data)])
        router.close(linger=0)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    registry = ModelRegistry(tmp_path / "registry.db")
    registry.upsert_model(ModelRecord(repo_id="fake/chat", pipeline_tag="text-generation"))
    try:
        app = server_service.create_app(f"tcp://127.0.0.1:{port}", "token", registry=registry)
        with TestClient(app, base_url="http://127.0.0.1") as client:
            response = client.post("/v1/chat/completions",
                                   json={"model": "fake/chat", "messages": [{"role": "user", "content": "Hello"}]})
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "Hi"
    finally:
        running.clear()
        thread.join(5)
        ctx.term()
        registry.close()
    assert no_network.attempts == []
