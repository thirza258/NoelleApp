"""Worker reliability (stability package W): protocol versioning, queue limits, STOP scoping, eager
cancellation, GPU-lane supervision, heartbeats, failure reports and the HELLO facts thread.

Most tests drive a :class:`Worker` in-process without starting its lanes; the last group starts real
worker processes (no model needed) to prove the wire behaviour end to end.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import signal
import sys
import threading
import time
from typing import Any, Iterator

import pytest
import zmq

from noelle.runtime import worker_service as ws
from noelle.runtime.client import WorkerClient, WorkerError, looks_like_worker, spawn_worker
from noelle.runtime.errors import BadRequest
from noelle.runtime.protocol import (
    PROTOCOL_VERSION,
    Command,
    ErrorCode,
    Event,
    ProtocolError,
    ProtocolMismatch,
    decode,
    encode,
    make_request,
    parse_request,
    validate_event,
)

Sent = list[tuple[bytes, str | None, str, dict[str, Any]]]


# --------------------------------------------------------------------------- helpers
@pytest.fixture()
def worker() -> Iterator[ws.Worker]:
    w = ws.Worker(port=0, max_queue=3)
    sent: Sent = []
    lock = threading.Lock()

    def capture(identity: bytes, request_id: str | None, event: Event, payload: dict[str, Any] | None = None) -> None:
        with lock:
            sent.append((identity, request_id, str(event), dict(payload or {})))

    w.send = capture  # type: ignore[method-assign]
    w.sent = sent  # type: ignore[attr-defined]
    try:
        yield w
    finally:
        w.running = False
        if w._lane_started and w._gpu_thread.is_alive():
            w.jobs.put(None)
            w._gpu_thread.join(timeout=5)
        if w._net_pool is not None:
            w._net_pool.shutdown(wait=False, cancel_futures=True)
        w.router.close(linger=0)
        w.outbox.close(linger=0)


def frame(cmd: str, payload: dict[str, Any] | None = None, *, rid: str = "r1", v: Any = PROTOCOL_VERSION,
          auth: str | None = None) -> bytes:
    obj: dict[str, Any] = {"id": rid, "cmd": cmd, "auth": auth, "payload": payload or {}}
    if v is not ...:
        obj["v"] = v
    return encode(obj)


def events(worker: ws.Worker, rid: str | None = None, event: str | None = None) -> list[tuple]:
    return [s for s in worker.sent if (rid is None or s[1] == rid) and (event is None or s[2] == event)]  # type: ignore[attr-defined]


def wait_for(predicate: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


# --------------------------------------------------------------------------- protocol
def test_parse_request_versioning() -> None:
    _rid, frame_bytes = make_request(Command.PING, {})
    assert parse_request(frame_bytes)[1] == Command.PING
    # A missing "v" is version 1 (older clients).
    assert parse_request(frame("PING", v=...))[0] == "r1"
    for bad in (2, 0, "1", True, 1.0):
        with pytest.raises(ProtocolMismatch) as info:
            parse_request(frame("PING", v=bad, rid="abc"))
        assert info.value.request_id == "abc" and info.value.code == ErrorCode.PROTOCOL_MISMATCH
    with pytest.raises(ProtocolError) as unknown:
        parse_request(frame("NOPE", rid="xyz"))
    assert unknown.value.request_id == "xyz" and unknown.value.code == ErrorCode.BAD_REQUEST


def test_validate_event() -> None:
    good = {"v": 1, "id": None, "event": "HEARTBEAT", "payload": {}}
    assert validate_event(good) is good
    assert validate_event({"id": "a", "event": "RESULT", "payload": {"x": 1}})["id"] == "a"  # no "v": version 1
    with pytest.raises(ProtocolMismatch):
        validate_event({"v": 2, "id": "a", "event": "RESULT", "payload": {}})
    for bad in ({"v": 1, "id": 5, "event": "RESULT", "payload": {}}, {"v": 1, "id": "a", "event": "", "payload": {}},
                {"v": 1, "id": "a", "event": "RESULT", "payload": []}, {"v": 1, "id": "a", "event": "RESULT"},
                ["not", "a", "dict"]):
        with pytest.raises(ProtocolError):
            validate_event(bad)


def test_version_mismatch_is_answered_with_the_request_id(worker: ws.Worker) -> None:
    worker._handle(b"ui", frame("PING", v=99, rid="old-client"))
    (_identity, rid, event, payload), = worker.sent  # type: ignore[attr-defined]
    assert (rid, event, payload["code"]) == ("old-client", "ERROR", "PROTOCOL_MISMATCH")
    assert payload["protocol_version"] == PROTOCOL_VERSION and payload["hint"]
    worker._handle(b"ui", frame("PING", v=..., rid="no-version"))
    assert events(worker, "no-version", "RESULT")[0][3]["pong"] is True


def test_auth_uses_constant_time_compare_and_rejects_missing_tokens(worker: ws.Worker) -> None:
    worker.auth_token = "sëcret-token"
    worker._handle(b"ui", frame("PING", rid="a", auth="sëcret-token"))
    worker._handle(b"ui", frame("PING", rid="b", auth="wrong"))
    worker._handle(b"ui", frame("PING", rid="c", auth=None))
    assert events(worker, "a", "RESULT") and events(worker, "b", "ERROR")[0][3]["code"] == "UNAUTHORIZED"
    assert events(worker, "c", "ERROR")[0][3]["code"] == "UNAUTHORIZED"


def test_no_token_is_accepted_with_a_single_warning(worker: ws.Worker, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="noelle.worker"):
        worker._handle(b"ui", frame("PING", rid="a"))
        worker._handle(b"ui", frame("PING", rid="b"))
    assert len(events(worker, event="RESULT")) == 2
    assert sum("no worker token" in r.getMessage() for r in caplog.records) == 1


# --------------------------------------------------------------------------- queue
def test_duplicate_active_request_id_is_refused(worker: ws.Worker) -> None:
    worker._handle(b"a", frame("EMBED", {"inputs": ["x"]}, rid="same"))
    worker._handle(b"b", frame("EMBED", {"inputs": ["y"]}, rid="same"))
    assert events(worker, "same", "ACK") and events(worker, "same", "ERROR")[0][3]["code"] == "DUPLICATE_REQUEST"
    assert list(worker.pending) == ["same"] and worker.pending["same"].identity == b"a"  # not overwritten


def test_busy_when_the_queue_is_full(worker: ws.Worker) -> None:
    for i in range(3):
        worker._handle(b"a", frame("EMBED", {}, rid=f"j{i}"))
    worker._handle(b"a", frame("EMBED", {}, rid="j3"))
    assert events(worker, "j3", "ERROR")[0][3]["code"] == "BUSY"
    assert len(worker.pending) == 3
    worker.stop("j0", identity=b"a")  # a cancelled job frees its slot at once
    worker._handle(b"a", frame("EMBED", {}, rid="j4"))
    assert events(worker, "j4", "ACK")


def test_network_commands_use_the_network_lane() -> None:
    assert ws.Worker._is_network_job(Command.WEB_SEARCH, {})
    assert ws.Worker._is_network_job(Command.RUN_TOOL, {"name": "web_search"})
    assert ws.Worker._is_network_job(Command.RUN_TOOL, {"name": "calculator"})
    assert not ws.Worker._is_network_job(Command.RUN_TOOL, {"name": "knowledge_search"})  # loads an embedder
    assert not ws.Worker._is_network_job(Command.GENERATE_STREAM, {})


# --------------------------------------------------------------------------- STOP scoping
def test_stop_without_target_only_cancels_the_senders_jobs(worker: ws.Worker) -> None:
    worker._handle(b"chat", frame("GENERATE_STREAM", {}, rid="chat-1"))
    worker._handle(b"api", frame("GENERATE_STREAM", {}, rid="api-1"))
    worker._handle(b"chat", frame("STOP_GENERATION", {"target_id": None}, rid="stop-1"))
    assert events(worker, "stop-1", "RESULT")[0][3]["stopped"] == ["chat-1"]
    assert list(worker.pending) == ["api-1"]
    # Legacy "all" and a bare "*" stay sender-scoped too.
    worker._handle(b"chat", frame("STOP_GENERATION", {"target_id": "all"}, rid="stop-2"))
    worker._handle(b"chat", frame("STOP_GENERATION", {"target_id": "*"}, rid="stop-3"))
    assert list(worker.pending) == ["api-1"]


def test_stop_by_id_works_for_any_client_and_star_all_cancels_everything(worker: ws.Worker) -> None:
    for identity, rid in ((b"chat", "c1"), (b"api", "a1"), (b"api", "a2")):
        worker._handle(identity, frame("GENERATE_STREAM", {}, rid=rid))
    worker._handle(b"desktop", frame("STOP_GENERATION", {"target_id": "a1"}, rid="s1"))
    assert events(worker, "s1", "RESULT")[0][3]["stopped"] == ["a1"]
    worker._handle(b"desktop", frame("STOP_GENERATION", {"target_id": "*", "scope": "all"}, rid="s2"))
    assert sorted(events(worker, "s2", "RESULT")[0][3]["stopped"]) == ["a2", "c1"] and not worker.pending


def test_stop_cancels_queued_jobs_eagerly_and_the_lane_skips_them(worker: ws.Worker) -> None:
    worker._handle(b"chat", frame("EMBED", {}, rid="queued"))
    job = worker.pending["queued"]
    worker.stop("queued", identity=b"other")
    cancelled = events(worker, "queued", "ERROR")
    assert len(cancelled) == 1 and cancelled[0][3]["code"] == "CANCELLED" and job.finished
    assert worker._queued_count() == 0
    before = len(worker.sent)  # type: ignore[attr-defined]
    worker._run_lane_job(job)  # dequeued later: skipped without a second terminal event
    assert len(worker.sent) == before and worker.current is None  # type: ignore[attr-defined]


def test_stop_on_a_running_job_sets_its_stop_event(worker: ws.Worker) -> None:
    job = ws.Job(b"chat", "running", Command.GENERATE_STREAM, {})
    job.started_at = time.monotonic()
    worker.current = job
    assert worker.stop(None, identity=b"chat") == ["running"]
    assert job.stop_event.is_set() and not events(worker, "running")  # the handler reports CANCELLED itself


# --------------------------------------------------------------------------- GPU lane
def _start_lane(worker: ws.Worker) -> None:
    worker.runtime_ready.set()  # no torch: the lane runs jobs without a model manager
    worker._start_lane()


def test_the_lane_survives_systemexit_and_unencodable_errors(worker: ws.Worker, monkeypatch: pytest.MonkeyPatch) -> None:
    def exits(_worker: ws.Worker, _ctx: ws.JobContext) -> None:
        raise SystemExit(3)

    def odd(_worker: ws.Worker, _ctx: ws.JobContext) -> None:
        raise BadRequest("odd extra", thing=object())  # not JSON-encodable

    def fine(_worker: ws.Worker, ctx: ws.JobContext) -> None:
        ctx.emit(Event.RESULT, {"ok": True})

    monkeypatch.setitem(ws._HANDLERS, Command.EMBED, exits)
    monkeypatch.setitem(ws._HANDLERS, Command.TRANSCRIBE, odd)
    monkeypatch.setitem(ws._HANDLERS, Command.RAG_QUERY, fine)
    _start_lane(worker)
    for rid, cmd in (("exit", "EMBED"), ("odd", "TRANSCRIBE"), ("ok", "RAG_QUERY")):
        worker._handle(b"a", frame(cmd, {}, rid=rid))
    wait_for(lambda: events(worker, "ok", "RESULT"))
    assert events(worker, "exit", "ERROR")[0][3]["code"] == "INTERNAL"
    assert events(worker, "odd", "ERROR")[0][3]["code"] == "BAD_REQUEST"
    assert worker.lane_alive() and worker.safe_heartbeat_payload()["lane_alive"] is True


def test_a_failing_failure_report_still_sends_one_terminal_error(worker: ws.Worker,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_report(_job: ws.Job, _exc: BaseException) -> None:
        raise RuntimeError("report failed")

    monkeypatch.setattr(worker, "_report_failure", broken_report)
    job = ws.Job(b"a", "j", Command.EMBED, {})
    worker._report_failure_safe(job, ValueError("boom"))
    (_i, rid, event, payload), = worker.sent  # type: ignore[attr-defined]
    assert (rid, event, payload["code"]) == ("j", "ERROR", "INTERNAL") and "boom" in payload["message"]
    worker._report_failure_safe(job, ValueError("again"))  # already finished: nothing more is sent
    assert len(worker.sent) == 1  # type: ignore[attr-defined]


def test_a_dead_lane_is_restarted_and_its_job_failed(worker: ws.Worker) -> None:
    worker.runtime_ready.set()
    worker._lane_started = True
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    worker._gpu_thread = dead
    job = ws.Job(b"chat", "orphan", Command.GENERATE_STREAM, {})
    job.started_at = time.monotonic()
    worker.current = worker._lane_job = job
    assert worker.safe_heartbeat_payload()["lane_alive"] is False
    worker._check_lane()
    (_i, rid, event, payload), = events(worker, "orphan")
    assert (event, payload["code"]) == ("ERROR", "INTERNAL") and worker.current is None
    assert worker.lane_alive() and worker.lane_restarts == 1
    heartbeat = worker.safe_heartbeat_payload()
    assert heartbeat["lane_alive"] is True and heartbeat["lane_restarts"] == 1


# --------------------------------------------------------------------------- heartbeats
def test_heartbeat_reports_lane_current_queue_and_protocol(worker: ws.Worker) -> None:
    worker._handle(b"a", frame("EMBED", {}, rid="q1"))
    worker._handle(b"a", frame("EMBED", {}, rid="q2"))
    worker.stop("q2", identity=b"a")
    running = ws.Job(b"a", "run", Command.GENERATE_STREAM, {})
    running.started_at = time.monotonic() - 2.0
    worker.current = running
    data = worker.heartbeat_payload()
    assert data["protocol_version"] == PROTOCOL_VERSION and data["lane_alive"] is False
    assert data["queue_depth"] == 1  # the cancelled job is not counted
    assert data["current"]["request_id"] == "run" and data["current"]["cmd"] == "GENERATE_STREAM"
    assert data["current"]["elapsed_s"] >= 2.0 and data["busy"] == "GENERATE_STREAM"


def test_heartbeat_guard_falls_back_to_a_minimal_payload(worker: ws.Worker, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> dict[str, Any]:
        raise RuntimeError("telemetry exploded")

    monkeypatch.setattr(worker, "heartbeat_payload", broken)
    worker.subscribers[b"ui"] = time.time()
    worker._tick()  # must not raise
    (_i, rid, event, payload), = events(worker, event="HEARTBEAT")
    assert rid is None and "telemetry exploded" in payload["error"]
    assert payload["pid"] == os.getpid() and payload["protocol_version"] == PROTOCOL_VERSION
    assert "lane_alive" in payload and "queue_depth" in payload


def test_job_heartbeats_reach_clients_that_never_sent_hello(worker: ws.Worker) -> None:
    worker.subscribers[b"desktop"] = time.time()
    worker._handle(b"desktop", frame("EMBED", {}, rid="d1"))
    worker._handle(b"api", frame("EMBED", {}, rid="a1"))
    worker._send_heartbeats()
    beats = events(worker, event="HEARTBEAT")
    by_identity = {identity: payload for identity, _rid, _event, payload in beats}
    assert set(by_identity) == {b"desktop", b"api"}
    assert by_identity[b"api"]["scope"] == "job" and by_identity[b"api"]["pid"] == os.getpid()
    assert "scope" not in by_identity[b"desktop"]  # the subscriber gets the full heartbeat only


def test_slow_job_watchdog_logs_without_killing(worker: ws.Worker, caplog: pytest.LogCaptureFixture) -> None:
    worker.slow_job_s = 0.5
    job = ws.Job(b"a", "slow", Command.GENERATE_STREAM, {})
    job.started_at = time.monotonic() - 1.0
    worker.current = job
    with caplog.at_level(logging.WARNING, logger="noelle.worker"):
        worker._check_slow_jobs()
        worker._check_slow_jobs()  # logged once per threshold interval
    messages = [r.getMessage() for r in caplog.records if "slow job" in r.getMessage()]
    assert len(messages) == 1 and "slow" in messages[0] and "GENERATE_STREAM" in messages[0]
    assert not job.stop_event.is_set()


# --------------------------------------------------------------------------- HELLO / runtime facts
def test_hello_is_answered_off_the_io_thread(worker: ws.Worker, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = threading.Event()
    calls: list[int] = []

    def slow_caps() -> dict[str, Any]:
        calls.append(1)
        gate.wait(5)
        return {"all_model_types": ["llama"]}

    monkeypatch.setattr(ws.Worker, "_collect_caps", staticmethod(slow_caps))
    started = time.monotonic()
    worker._handle(b"ui", frame("HELLO", {}, rid="h1"))
    worker._handle(b"ui2", frame("HELLO", {}, rid="h2"))
    assert time.monotonic() - started < 1.0 and b"ui" in worker.subscribers  # subscribed at once
    worker._flush_hello_waiters()
    assert not events(worker, event="RESULT")  # facts not ready yet
    gate.set()
    wait_for(lambda: not worker._caps_thread.is_alive())  # type: ignore[union-attr]
    worker._flush_hello_waiters()
    results = {rid: payload for _i, rid, event, payload in worker.sent if event == "RESULT"}  # type: ignore[attr-defined]
    assert set(results) == {"h1", "h2"} and len(calls) == 1  # one helper thread for both
    assert results["h1"]["protocol_version"] == PROTOCOL_VERSION and "version" in results["h1"]
    assert results["h1"]["runtime_caps"] == {"all_model_types": ["llama"]}
    worker._handle(b"ui", frame("HELLO", {}, rid="h3"))  # cached facts: answered inline
    assert events(worker, "h3", "RESULT")


def test_hello_refresh_and_backend_changes_clear_the_runtime_facts(worker: ws.Worker,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.runtime import capabilities, runnability

    cleared: list[int] = []
    monkeypatch.setattr(runnability, "clear_runtime_facts_cache", lambda: cleared.append(1))
    monkeypatch.setattr(ws.Worker, "_collect_caps", staticmethod(lambda: {"rev": len(cleared)}))
    worker._handle(b"ui", frame("HELLO", {}, rid="h1"))
    wait_for(lambda: worker._caps is not None and not worker._caps_thread.is_alive())  # type: ignore[union-attr]
    worker._handle(b"ui", frame("HELLO", {"refresh": True}, rid="h2"))
    wait_for(lambda: cleared and not worker._caps_thread.is_alive())  # type: ignore[union-attr]
    worker._flush_hello_waiters()
    assert events(worker, "h2", "RESULT")[0][3]["runtime_caps"] == {"rev": 1}

    states = iter([{"llama_server": False}, {"llama_server": True}])
    monkeypatch.setattr(capabilities, "detect_backends", lambda: next(states))
    worker.backends()
    worker._backends_at = 0.0  # due for the 30 s refresh
    assert worker.backends() == {"llama_server": True}
    wait_for(lambda: len(cleared) == 2 and not worker._caps_thread.is_alive())  # type: ignore[union-attr]
    assert worker._caps_rev >= 3


# --------------------------------------------------------------------------- failure reports
def test_error_payloads_carry_noelle_code_and_survive_unencodable_extras() -> None:
    worker = ws.Worker(port=0)
    frames: list[list[bytes]] = []

    class Router:
        def send_multipart(self, parts: list[bytes]) -> None:
            frames.append(parts)

    real_router, worker.router = worker.router, Router()  # type: ignore[assignment]
    try:
        worker.send(b"ui", "r", Event.ERROR, {"code": "OOM", "message": "x", "blob": object()})
        worker.send(b"ui", "r2", Event.ERROR, {"code": "BUSY", "message": "y"})
    finally:
        real_router.close(linger=0)
        worker.outbox.close(linger=0)
    first, second = (decode(parts[1])["payload"] for parts in frames)
    assert first["noelle_code"] == "NOELLE-GPU-001" and "object" in first["blob"]
    assert second["noelle_code"] == "NOELLE-IPC-005"


def test_failure_mapping_disk_full_memory_error_and_redacted_internal(worker: ws.Worker) -> None:
    def report(rid: str, exc: BaseException) -> dict[str, Any]:
        worker._report_failure(ws.Job(b"a", rid, Command.EMBED, {}), exc)
        return events(worker, rid, "ERROR")[0][3]

    assert report("disk", OSError(errno.ENOSPC, "No space left on device"))["code"] == "DISK_FULL"
    oom = report("mem", MemoryError())
    assert oom["code"] == "OOM" and oom["recovered"] is False  # nothing measured: never claimed
    secret = "hf_" + "A" * 30
    internal = report("internal", RuntimeError(f"token {secret} leaked"))
    assert internal["code"] == "INTERNAL" and secret not in internal["message"] and secret not in internal["detail"]


def test_oom_reports_recovered_only_when_memory_came_back(worker: ws.Worker, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.runtime import devices

    class Budget:
        usable_bytes = 1000

    class Models:
        def budget(self) -> Budget:
            return Budget()

    worker.models = Models()
    worker.device = "mps"
    readings = iter([5000, 4000, 5000, 5000])
    flushed: list[str | None] = []
    monkeypatch.setattr(devices, "allocated_bytes", lambda _device: next(readings))
    monkeypatch.setattr(devices, "empty_cache", lambda device=None: flushed.append(device))
    monkeypatch.setattr(devices, "memory_snapshot", lambda device: {"device": device})
    assert worker._oom_payload()["recovered"] is True  # 5000 -> 4000
    stuck = worker._oom_payload()
    assert stuck["recovered"] is False and stuck["allocated_after"] == 5000 and flushed == ["mps", "mps"]


def test_oom_releases_the_failed_jobs_frames_before_flushing(worker: ws.Worker, monkeypatch: pytest.MonkeyPatch) -> None:
    import weakref

    from noelle.runtime import devices

    class Tensor:
        pass

    alive: list[Any] = []

    def failing() -> None:
        tensor = Tensor()  # noqa: F841 - held only by this frame
        alive.append(weakref.ref(tensor))
        raise MemoryError("out of memory")

    def flush(device: str | None = None) -> None:
        import gc

        gc.collect()
        alive.append(alive[0]() is None)

    monkeypatch.setattr(devices, "empty_cache", flush)
    try:
        failing()
    except MemoryError as exc:
        worker.device = "cpu"
        worker._report_failure(ws.Job(b"a", "oom", Command.GENERATE_STREAM, {}), exc)
    assert alive[1] is True  # the tensor was gone when the cache was flushed


# --------------------------------------------------------------------------- lifecycle
def test_discovery_file_is_written_atomically(worker: ws.Worker) -> None:
    from noelle import paths

    worker._write_discovery_file()
    data = json.loads((paths.runtime_dir() / "worker.json").read_text(encoding="utf-8"))
    assert data["pid"] == os.getpid() and data["port"] == worker.port and data["protocol_version"] == PROTOCOL_VERSION
    assert not [p for p in paths.runtime_dir().iterdir() if p.name.endswith(".noelle-tmp")]


def test_crash_handlers_log_uncaught_errors_and_enable_faulthandler(tmp_path: Any) -> None:
    import subprocess

    native_crash = sys.platform != "win32"  # Windows reports access violations differently
    script = ("import threading\n"
              "from noelle.runtime import worker_service as ws\n"
              "ws.install_crash_handlers()\n"
              "t = threading.Thread(target=lambda: 1 / 0, name='doomed')\n"
              "t.start(); t.join()\n"
              + ("import faulthandler; faulthandler._sigsegv()\n" if native_crash else ""))
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "NOELLE_HOME": str(tmp_path),
           "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH", "")]))}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert "uncaught exception in thread doomed" in result.stderr and "ZeroDivisionError" in result.stderr
    crash_log = (tmp_path / "logs" / "worker-crash.log").read_text(encoding="utf-8")
    assert "--- worker pid" in crash_log
    if native_crash:
        assert result.returncode != 0 and "Fatal Python error" in crash_log


# --------------------------------------------------------------------------- real worker processes
@pytest.fixture()
def live_worker() -> Iterator[Any]:
    proc = spawn_worker(parent_pid=os.getpid(), extra_env={"NOELLE_FAULT_INJECTION": "1"}, ready_timeout=60)
    try:
        yield proc
    finally:
        if proc.process.poll() is None and hasattr(signal, "SIGCONT"):
            try:
                os.kill(proc.process.pid, signal.SIGCONT)
            except OSError:
                pass
        proc.stop(timeout=10)


def _dealer(endpoint: str) -> zmq.Socket:
    sock = zmq.Context.instance().socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(endpoint)
    return sock


def _recv_until(sock: zmq.Socket, rid: str, event: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sock.poll(100):
            message = decode(sock.recv())
            if message.get("id") == rid and message.get("event") == event:
                return message
    raise AssertionError(f"no {event} for {rid}")


def test_real_worker_protocol_mismatch_and_stop_scoping(live_worker: Any) -> None:
    assert looks_like_worker(live_worker.process.pid)  # a worker.json naming it is trusted
    a, b = _dealer(live_worker.endpoint), _dealer(live_worker.endpoint)
    token = live_worker.token
    try:
        a.send(encode({"v": 2, "id": "future", "cmd": "PING", "auth": token, "payload": {}}))
        mismatch = _recv_until(a, "future", "ERROR")["payload"]
        assert mismatch["code"] == "PROTOCOL_MISMATCH" and mismatch["noelle_code"] == "NOELLE-IPC-003"
        a.send(encode({"id": "legacy", "cmd": "PING", "auth": token, "payload": {}}))  # no "v"
        assert _recv_until(a, "legacy", "RESULT")["payload"]["pong"] is True

        hang = {"query": "x", "_inject": "hang", "_hang_s": 30}
        a.send(make_request(Command.WEB_SEARCH, hang, auth=token, request_id="a-job")[1])
        b.send(make_request(Command.WEB_SEARCH, hang, auth=token, request_id="b-job")[1])
        assert _recv_until(a, "a-job", "ACK")["payload"]["heartbeats"] is True
        _recv_until(b, "b-job", "ACK")
        a.send(make_request(Command.WEB_SEARCH, hang, auth=token, request_id="a-job")[1])  # duplicate
        assert _recv_until(a, "a-job", "ERROR")["payload"]["code"] == "DUPLICATE_REQUEST"
        # A non-HELLO socket with a running job receives job-scoped heartbeats.
        deadline = time.monotonic() + 5
        beat = None
        while beat is None and time.monotonic() < deadline:
            if b.poll(100):
                message = decode(b.recv())
                if message.get("id") is None and message.get("event") == "HEARTBEAT":
                    beat = message["payload"]
        assert beat is not None and beat["scope"] == "job"

        a.send(make_request(Command.STOP_GENERATION, {"target_id": None}, auth=token, request_id="stop-a")[1])
        assert _recv_until(a, "stop-a", "RESULT")["payload"]["stopped"] == ["a-job"]
        assert _recv_until(a, "a-job", "ERROR")["payload"]["code"] == "CANCELLED"
        deadline = time.monotonic() + 3
        while True:  # b's job keeps running
            stats = live_worker.client().call(Command.HARDWARE_STATS, timeout=5)
            running = [job["request_id"] for job in stats["network_jobs"]]
            if running == ["b-job"] or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        assert running == ["b-job"]
        assert stats["lane_alive"] is True and stats["protocol_version"] == PROTOCOL_VERSION

        a.send(make_request(Command.STOP_GENERATION, {"target_id": "*", "scope": "all"}, auth=token,
                            request_id="stop-all")[1])
        assert _recv_until(a, "stop-all", "RESULT")["payload"]["stopped"] == ["b-job"]
        assert _recv_until(b, "b-job", "ERROR")["payload"]["code"] == "CANCELLED"

        hello = live_worker.client().call(Command.HELLO, timeout=60)
        assert hello["protocol_version"] == PROTOCOL_VERSION and isinstance(hello["runtime_caps"], dict)
    finally:
        a.close(linger=0)
        b.close(linger=0)


def test_client_reports_worker_crashed_quickly_when_killed_mid_request(live_worker: Any) -> None:
    client = WorkerClient(live_worker.endpoint, live_worker.token)  # no pid given: learned from the ACK
    stream = client.stream(Command.WEB_SEARCH, {"query": "x", "_inject": "hang"}, timeout=120)
    assert next(stream)["event"] == "ACK"
    live_worker.process.kill()  # SIGKILL / TerminateProcess: no chance to say goodbye
    started = time.monotonic()
    with pytest.raises(WorkerError) as info:
        list(stream)
    assert info.value.code == "WORKER_CRASHED" and time.monotonic() - started < 5.0
    assert info.value.payload["noelle_code"] == "NOELLE-RUNTIME-002"


@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs SIGSTOP to freeze the worker")
def test_client_reports_an_unresponsive_worker(live_worker: Any) -> None:
    client = WorkerClient(live_worker.endpoint, live_worker.token, pid=live_worker.process.pid,
                          heartbeat_timeout=1.5)
    stream = client.stream(Command.WEB_SEARCH, {"query": "x", "_inject": "hang"}, timeout=120)
    assert next(stream)["event"] == "ACK"
    os.kill(live_worker.process.pid, signal.SIGSTOP)  # alive but silent
    started = time.monotonic()
    try:
        with pytest.raises(WorkerError) as info:
            list(stream)
    finally:
        os.kill(live_worker.process.pid, signal.SIGCONT)
    assert info.value.code == "WORKER_UNRESPONSIVE" and time.monotonic() - started < 6.0
