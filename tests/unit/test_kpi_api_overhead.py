"""KPI: sub-20 ms API overhead — routing a request through the local OpenAI-compatible server costs
little beyond the model's own time.

The model worker is a fake ZeroMQ worker on 127.0.0.1 that answers at once, so the measured time is
the server's share: HTTP parsing, model lookup, the ZeroMQ round trip, response building. The
correctness test always runs; the timing test is marked ``perf`` (excluded from default CI).
"""

from __future__ import annotations

import statistics
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

pytest.importorskip("fastapi")
import zmq  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from noelle.app.services.model_registry import ModelRecord, ModelRegistry  # noqa: E402
from noelle.runtime import server_service  # noqa: E402
from noelle.runtime.protocol import Command, ErrorCode, Event, error_payload, make_event, parse_request  # noqa: E402

TOKEN = "kpi-token"
KPI_MS = 20.0
CHAT = {"model": "fake/chat", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 8}


class InstantWorker:
    """Answers like the worker with no model time; records how long it spent per request."""

    def __init__(self) -> None:
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.ROUTER)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.port = self.sock.bind_to_random_port("tcp://127.0.0.1")
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.busy_ms: list[float] = []
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def endpoint(self) -> str:
        return f"tcp://127.0.0.1:{self.port}"

    def close(self) -> None:
        self._running = False
        self._thread.join(5)
        self.ctx.term()

    def _loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self.sock, zmq.POLLIN)
        try:
            while self._running:
                if dict(poller.poll(5)).get(self.sock):
                    frames = self.sock.recv_multipart()
                    started = time.perf_counter()
                    self._handle(frames[0], frames[-1])
                    self.busy_ms.append((time.perf_counter() - started) * 1000.0)
        finally:
            self.sock.close(linger=0)

    def _send(self, identity: bytes, rid: str | None, event: Event, payload: dict[str, Any]) -> None:
        self.sock.send_multipart([identity, make_event(rid, event, payload)])

    def _handle(self, identity: bytes, data: bytes) -> None:
        rid, cmd, payload, auth = parse_request(data)
        if auth != TOKEN:
            self._send(identity, rid, Event.ERROR, error_payload(ErrorCode.UNAUTHORIZED, "bad token"))
            return
        self.requests.append((str(cmd), payload))
        if cmd == Command.PING:
            self._send(identity, rid, Event.RESULT, {"pong": True, "pid": 1, "runtime_ready": True})
        elif cmd == Command.GENERATE_STREAM:
            self._send(identity, rid, Event.ACK, {"queued": False, "position": 0})
            self._send(identity, rid, Event.TOKEN_STREAM, {"text": "Hello"})
            self._send(identity, rid, Event.TOKEN_STREAM, {"text": " world"})
            self._send(identity, rid, Event.GENERATION_COMPLETE, {"text": "Hello world", "metrics": {
                "prompt_tokens": 3, "completion_tokens": 2, "finish_reason": "stop"}})
        elif cmd == Command.EMBED:
            self._send(identity, rid, Event.ACK, {"queued": False, "position": 0})
            self._send(identity, rid, Event.RESULT, {"embeddings": [[0.1, 0.2, 0.3] for _ in payload["inputs"]],
                                                     "dimension": 3, "model": payload.get("model_id"),
                                                     "prompt_tokens": 1})
        else:
            self._send(identity, rid, Event.ERROR, error_payload(ErrorCode.BAD_REQUEST, f"unhandled {cmd}"))


@pytest.fixture()
def worker() -> Iterator[InstantWorker]:
    fake = InstantWorker()
    yield fake
    fake.close()


@pytest.fixture()
def client(worker: InstantWorker, tmp_path: Path) -> Iterator[TestClient]:
    registry = ModelRegistry(tmp_path / "registry.db")
    registry.upsert_model(ModelRecord(repo_id="fake/chat", pipeline_tag="text-generation"))
    registry.upsert_model(ModelRecord(repo_id="fake/embed", pipeline_tag="sentence-similarity"))
    try:
        with TestClient(server_service.create_app(worker.endpoint, TOKEN, registry=registry),
                        base_url="http://127.0.0.1") as test_client:
            yield test_client
    finally:
        registry.close()


def timed(client: TestClient, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[Any, float]:
    started = time.perf_counter()
    response = client.request(method, path, json=body)
    return response, (time.perf_counter() - started) * 1000.0


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round((len(ordered) - 1) * pct / 100.0)))]


def test_requests_route_through_the_server_once(client: TestClient, worker: InstantWorker) -> None:
    response, elapsed = timed(client, "POST", "/v1/chat/completions", CHAT)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["choices"][0]["message"]["content"] == "Hello world"
    assert data["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    generate = [payload for cmd, payload in worker.requests if cmd == Command.GENERATE_STREAM]
    assert len(generate) == 1 and generate[0]["model_id"] == "fake/chat"
    assert generate[0]["params"]["max_new_tokens"] == 8
    assert elapsed > 0 and all(ms < 1000.0 for ms in worker.busy_ms)  # the fake adds no model time

    embedded, _ = timed(client, "POST", "/v1/embeddings", {"model": "fake/embed", "input": ["a", "b"]})
    assert embedded.status_code == 200 and len(embedded.json()["data"]) == 2
    listed, _ = timed(client, "GET", "/v1/models")
    assert listed.status_code == 200 and {"fake/chat", "fake/embed"} <= {m["id"] for m in listed.json()["data"]}
    streamed = client.post("/v1/chat/completions", json={**CHAT, "stream": True})
    assert streamed.status_code == 200 and streamed.text.rstrip().endswith("data: [DONE]")


@pytest.mark.perf
def test_api_overhead_is_under_20_ms(client: TestClient, worker: InstantWorker) -> None:
    for _ in range(20):  # warm up: imports, first-request setup, socket connects
        timed(client, "POST", "/v1/chat/completions", CHAT)
    report: dict[str, dict[str, float]] = {}
    for label, method, path, body in (("chat", "POST", "/v1/chat/completions", CHAT),
                                      ("embeddings", "POST", "/v1/embeddings", {"model": "fake/embed",
                                                                                "input": "hello"}),
                                      ("models", "GET", "/v1/models", None)):
        samples = []
        for _ in range(200):
            response, elapsed = timed(client, method, path, body)
            assert response.status_code == 200
            samples.append(elapsed)
        report[label] = {"p50": statistics.median(samples), "p95": percentile(samples, 95), "max": max(samples)}
    print("\nAPI overhead (ms):", {k: {m: round(v, 2) for m, v in r.items()} for k, r in report.items()})
    for label, stats in report.items():
        assert stats["p50"] < KPI_MS, f"{label}: median {stats['p50']:.1f} ms"
        assert stats["p95"] < 5 * KPI_MS, f"{label}: p95 {stats['p95']:.1f} ms"
