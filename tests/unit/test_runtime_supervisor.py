"""Runtime supervisor + IPC reliability against a scriptable fake worker process (no torch, runs in CI).

Scenarios from the stability roadmap: worker crash -> automatic restart (< 10 s), restart
circuit breaker, start timeout, wedged worker (no heartbeats) -> killed and restarted,
request inactivity timeouts (paused while queued), malformed / duplicated / out-of-order
traffic, token flood coalescing, protocol mismatch, IPC reconnect, and task tracking.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from noelle.app.ipc import runtime_client as rc
from noelle.config.settings import Settings
from noelle.runtime.protocol import Command
from noelle.tasks import TaskRegistry, TaskState, get_registry, set_registry

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
FAKE = Path(__file__).resolve().parents[1] / "fixtures" / "fake_worker.py"


@pytest.fixture()
def registry() -> Any:
    reg = TaskRegistry()
    set_registry(reg)
    yield reg
    set_registry(None)


@pytest.fixture()
def make_client(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: Any):
    clients: list[rc.RuntimeClient] = []
    monkeypatch.setattr(rc, "worker_command", lambda _python=None: [sys.executable, str(FAKE)])
    monkeypatch.setenv("FAKE_STATE_DIR", str(tmp_path))

    def make(mode: str = "", **settings: Any) -> rc.RuntimeClient:
        monkeypatch.setenv("FAKE_MODE", mode)
        store = Settings(tmp_path / "settings.json")
        values = {"runtime.restart_backoff_s": 0.1, "runtime.restart_backoff_max_s": 0.5,
                  "runtime.heartbeat_timeout_s": 20, "runtime.offline": True}
        values.update({key.replace("__", "."): value for key, value in settings.items()})
        store.update(values)
        client = rc.RuntimeClient(store)
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.stop(timeout_ms=1000)


def _wait_ready(qtbot: Any, client: rc.RuntimeClient, timeout: int = 15_000) -> None:
    qtbot.waitUntil(lambda: client.state == "ready", timeout=timeout)


def test_crash_is_followed_by_an_automatic_restart(make_client: Any, qtbot: Any) -> None:
    client = make_client("crash_once")
    crashes: list[tuple[int, str]] = []
    scheduled: list[float] = []
    client.worker_crashed.connect(lambda code, why: crashes.append((code, why)))
    client.restart_scheduled.connect(scheduled.append)
    began = time.monotonic()
    client.start()
    qtbot.waitUntil(lambda: bool(crashes), timeout=15_000)
    _wait_ready(qtbot, client)
    assert time.monotonic() - began < 10, "recovery after a worker crash must take less than 10 s"
    assert scheduled and scheduled[0] <= 0.5
    status = client.supervisor_status()
    assert status["restarts"] == 1 and not status["circuit_open"]
    assert status["last_crash"]["noelle_code"] == "NOELLE-RUNTIME-002"
    done: list[dict[str, Any]] = []
    client.request(Command.PING).finished.connect(done.append)
    qtbot.waitUntil(lambda: bool(done), timeout=5_000)
    assert done[0]["pong"] is True


def test_repeated_crashes_open_the_restart_circuit(make_client: Any, qtbot: Any) -> None:
    client = make_client("crash_after_hello", runtime__max_restarts=2)
    opened: list[str] = []
    client.circuit_opened.connect(opened.append)
    client.start()
    qtbot.waitUntil(lambda: client.state == "failed", timeout=20_000)
    assert opened and "paused" in opened[0]
    assert client.supervisor_status()["restarts"] == 2
    failures: list[dict[str, Any]] = []
    client.request(Command.PING).failed.connect(failures.append)
    qtbot.waitUntil(lambda: bool(failures), timeout=2_000)
    assert failures[0]["noelle_code"] == "NOELLE-RUNTIME-004"
    assert client.state == "failed", "a refused request must not restart a tripped circuit"


def test_manual_restart_resets_the_circuit(make_client: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client = make_client("crash_after_hello", runtime__max_restarts=0)
    client.start()
    qtbot.waitUntil(lambda: client.state == "failed", timeout=10_000)
    monkeypatch.setenv("FAKE_MODE", "")
    client.restart()
    _wait_ready(qtbot, client)
    assert not client.circuit_open


def test_no_automatic_restart_after_a_user_stop(make_client: Any, qtbot: Any) -> None:
    client = make_client("")
    client.start()
    _wait_ready(qtbot, client)
    client.stop()
    qtbot.wait(400)
    assert client.state == "stopped" and client.supervisor_status()["restarts"] == 0


def test_start_timeout_stops_a_worker_that_never_gets_ready(make_client: Any, qtbot: Any) -> None:
    client = make_client("no_ready", runtime__start_timeout_s=1, runtime__auto_restart=False)
    crashes: list[str] = []
    client.worker_crashed.connect(lambda _code, why: crashes.append(why))
    client.start()
    qtbot.waitUntil(lambda: bool(crashes), timeout=8_000)
    assert "did not start within" in crashes[0] and client.state == "crashed"
    assert client.supervisor_status()["last_crash"]["noelle_code"] == "NOELLE-RUNTIME-008"


def test_wedged_worker_is_killed_and_restarted(make_client: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client = make_client("silent", runtime__heartbeat_timeout_s=1, runtime__unresponsive_kill_s=1.5)
    client._watchdog.setInterval(200)
    states: list[str] = []
    client.state_changed.connect(states.append)
    client.start()
    qtbot.waitUntil(lambda: "unresponsive" in states, timeout=10_000)
    monkeypatch.setenv("FAKE_MODE", "")  # the restarted worker behaves
    qtbot.waitUntil(lambda: "restarting" in states, timeout=10_000)
    _wait_ready(qtbot, client)
    assert client.supervisor_status()["last_crash"]["code"] == "WORKER_UNRESPONSIVE"


def test_request_inactivity_timeout_stops_the_job(make_client: Any, qtbot: Any, registry: Any) -> None:
    client = make_client("slow", runtime__request_timeouts={"GENERATE_STREAM": 1})
    stops: list[str] = []
    client.log_line.connect(lambda line: stops.append(line) if line.startswith("STOP_SEEN") else None)
    client.start()
    _wait_ready(qtbot, client)
    failures: list[dict[str, Any]] = []
    handle = client.request(Command.GENERATE_STREAM, {"model_id": "m", "messages": []})
    handle.failed.connect(failures.append)
    qtbot.waitUntil(lambda: bool(failures), timeout=6_000)
    assert failures[0]["code"] == "TIMEOUT" and failures[0]["noelle_code"] == "NOELLE-IPC-002"
    qtbot.waitUntil(lambda: any(handle.request_id in line for line in stops), timeout=3_000)
    record = registry.get(handle.request_id)
    assert record is not None and record.state == TaskState.FAILED
    assert record.error["noelle_code"] == "NOELLE-IPC-002"


def test_a_queued_request_does_not_time_out_while_waiting(make_client: Any, qtbot: Any) -> None:
    client = make_client("queued", runtime__request_timeouts={"GENERATE_STREAM": 1})
    client.start()
    _wait_ready(qtbot, client)
    failures: list[dict[str, Any]] = []
    handle = client.request(Command.GENERATE_STREAM, {"model_id": "m", "messages": []})
    handle.failed.connect(failures.append)
    qtbot.wait(2500)
    assert not failures and handle.queued
    # The worker reports the job as running: the clock starts now.
    client._on_message({"id": None, "event": "HEARTBEAT",
                        "payload": {"runtime_ready": True, "current": {"request_id": handle.request_id}}})
    qtbot.waitUntil(lambda: bool(failures), timeout=5_000)
    assert failures[0]["code"] == "TIMEOUT"


def test_malformed_duplicate_and_out_of_order_traffic(make_client: Any, qtbot: Any, registry: Any) -> None:
    client = make_client("chaos")
    client.start()
    _wait_ready(qtbot, client)
    tokens: list[str] = []
    finished: list[dict[str, Any]] = []
    handle = client.request(Command.GENERATE_STREAM, {"model_id": "m", "messages": []})
    handle.token.connect(tokens.append)
    handle.finished.connect(finished.append)
    qtbot.waitUntil(lambda: bool(finished), timeout=5_000)
    qtbot.wait(300)
    assert len(finished) == 1 and finished[0]["text"] == "Hello"
    assert "".join(tokens) == "Hello" and "BAD" not in "".join(tokens)
    stats = client.ipc_stats
    assert stats["invalid"] >= 3, stats  # wrong version, non-string id, empty event (+ undecodable frames)
    assert stats["late"] >= 2, stats  # duplicate terminal + late token + unknown request
    assert registry.get(handle.request_id).state == TaskState.COMPLETED
    assert client.state == "ready"


def test_token_floods_are_coalesced_without_losing_text(make_client: Any, qtbot: Any) -> None:
    client = make_client("burst=2000")
    client.start()
    _wait_ready(qtbot, client)
    tokens: list[str] = []
    finished: list[dict[str, Any]] = []
    handle = client.request(Command.GENERATE_STREAM, {"model_id": "m", "messages": []})
    handle.token.connect(tokens.append)
    handle.finished.connect(finished.append)
    qtbot.waitUntil(lambda: bool(finished), timeout=10_000)
    assert "".join(tokens) == finished[0]["text"]
    assert len(tokens) < 2000 and client.ipc_stats["coalesced"] > 0


def test_protocol_mismatch_is_a_configuration_error(make_client: Any, qtbot: Any) -> None:
    client = make_client("protocol=99")
    crashes: list[str] = []
    client.worker_crashed.connect(lambda _code, why: crashes.append(why))
    client.start()
    qtbot.waitUntil(lambda: bool(crashes), timeout=10_000)
    qtbot.wait(500)
    assert "protocol version 99" in crashes[0]
    assert client.state == "crashed", "a protocol mismatch must not be restarted in a loop"
    assert client.supervisor_status()["last_crash"]["noelle_code"] == "NOELLE-IPC-003"


def test_lost_connection_reconnects_to_a_live_worker(make_client: Any, qtbot: Any) -> None:
    client = make_client("")
    client.start()
    _wait_ready(qtbot, client)
    pid = client.pid
    failures: list[dict[str, Any]] = []
    handle = client.request(Command.GENERATE_STREAM, {"model_id": "m", "messages": []})
    handle.failed.connect(failures.append)
    client._on_ipc_error("simulated socket failure")
    assert client.state == "reconnecting"
    _wait_ready(qtbot, client)
    assert client.pid == pid, "a live worker must be reused, not restarted"
    done: list[dict[str, Any]] = []
    client.request(Command.PING).finished.connect(done.append)
    qtbot.waitUntil(lambda: bool(done), timeout=5_000)


def test_crash_fails_pending_requests_and_their_tasks(make_client: Any, qtbot: Any, registry: Any) -> None:
    client = make_client("slow", runtime__auto_restart=False)
    client.start()
    _wait_ready(qtbot, client)
    failures: list[dict[str, Any]] = []
    handle = client.request(Command.GENERATE_STREAM, {"model_id": "m", "messages": []})
    handle.failed.connect(failures.append)
    qtbot.wait(200)
    client.kill_for_test()
    qtbot.waitUntil(lambda: bool(failures), timeout=10_000)
    assert failures[0]["code"] == "WORKER_CRASHED"
    record = registry.get(handle.request_id)
    assert record.state == TaskState.FAILED and record.error["noelle_code"] == "NOELLE-RUNTIME-002"


def test_cancelling_the_task_stops_the_worker_request(make_client: Any, qtbot: Any, registry: Any) -> None:
    client = make_client("slow")
    stops: list[str] = []
    client.log_line.connect(lambda line: stops.append(line) if line.startswith("STOP_SEEN") else None)
    client.start()
    _wait_ready(qtbot, client)
    handle = client.request(Command.GENERATE_STREAM, {"model_id": "m", "messages": []})
    qtbot.wait(200)
    assert get_registry().cancel(handle.request_id)
    qtbot.waitUntil(lambda: any(handle.request_id in line for line in stops), timeout=3_000)


def test_light_requests_are_not_tracked_as_tasks(make_client: Any, qtbot: Any, registry: Any) -> None:
    client = make_client("")
    client.start()
    _wait_ready(qtbot, client)
    done: list[dict[str, Any]] = []
    handle = client.request(Command.PING)
    handle.finished.connect(done.append)
    qtbot.waitUntil(lambda: bool(done), timeout=5_000)
    assert registry.get(handle.request_id) is None


def test_new_runtime_facts_are_fetched_without_a_refresh_loop(make_client: Any, qtbot: Any,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    client = make_client("")
    sent: list[tuple[str, Any]] = []
    original = client.request

    def spy(cmd: Any, payload: Any = None, **kwargs: Any) -> Any:
        sent.append((str(cmd), payload))
        return original(cmd, payload, **kwargs)

    monkeypatch.setattr(client, "request", spy)
    beat = {"runtime_ready": True, "runtime_caps_rev": 1, "lane_alive": True}
    client._on_message({"id": None, "event": "HEARTBEAT", "payload": dict(beat)})
    client._on_message({"id": None, "event": "HEARTBEAT", "payload": dict(beat)})
    assert sent == [], "an unchanged revision must not fetch anything"
    client._on_message({"id": None, "event": "HEARTBEAT", "payload": {**beat, "runtime_caps_rev": 2}})
    assert [cmd for cmd, _ in sent] == ["HELLO"]
    assert not (sent[0][1] or {}).get("refresh"), "a refresh would bump the revision again and loop"
    client._on_message({"id": None, "event": "HEARTBEAT", "payload": {**beat, "runtime_caps_rev": 2,
                                                                       "lane_alive": False, "lane_restarts": 1}})
    assert client.supervisor_status()["worker"]["lane_alive"] is False


def test_worker_errors_without_a_hint_get_one_from_the_code_table(make_client: Any, qtbot: Any) -> None:
    client = make_client("")
    handle = rc.RequestHandle("r1", Command.GENERATE_STREAM, client)
    failures: list[dict[str, Any]] = []
    handle.failed.connect(failures.append)
    handle._dispatch("ERROR", {"code": "BUSY", "message": "queue full"})
    assert failures[0]["noelle_code"] == "NOELLE-IPC-005" and "Wait for running jobs" in failures[0]["hint"]
    other = rc.RequestHandle("r2", Command.GENERATE_STREAM, client)
    other.failed.connect(failures.append)
    other._dispatch("ERROR", {"code": "SOMETHING_NEW", "message": "x", "hint": None})
    assert failures[1]["hint"] is None, "unknown codes keep the worker's own (missing) hint"
