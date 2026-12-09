"""Stability scenarios against a real worker and a real (small) model from the local HF cache.

Roadmap scenarios covered here: a worker killed mid-generation, model loading cancelled midway,
repeated load/unload cycles without memory growth, and several concurrent long tasks.
(The desktop-side restart is covered by tests/unit/test_runtime_supervisor.py.)
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from noelle.runtime.client import WorkerError, spawn_worker
from noelle.runtime.hub_cache import cached_snapshot_path
from noelle.runtime.protocol import Command, Event

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.soak_test import Soak, parse_args  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.skipif(os.name == "nt", reason="uses SIGKILL")]

SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture()
def worker() -> Any:
    if cached_snapshot_path(SMALL) is None:
        pytest.skip(f"{SMALL} is not in the local Hugging Face cache")
    proc = spawn_worker(parent_pid=os.getpid())
    yield proc
    proc.stop()


def test_worker_killed_mid_generation_fails_the_request_fast(worker: Any) -> None:
    client = worker.client()
    client.call(Command.LOAD_MODEL, {"model_id": SMALL}, timeout=300)
    killed_at: list[float] = []
    with pytest.raises(WorkerError) as info:
        for message in client.stream(Command.GENERATE_STREAM, {
                "model_id": SMALL, "messages": [{"role": "user", "content": "Count from 1 to 500."}],
                "params": {"temperature": 0, "max_new_tokens": 400}}, timeout=120):
            if message["event"] == Event.TOKEN_STREAM and not killed_at:
                os.kill(worker.process.pid, signal.SIGKILL)
                killed_at.append(time.monotonic())
    assert info.value.payload["code"] == "WORKER_CRASHED"
    assert time.monotonic() - killed_at[0] < 5, "a dead worker must be noticed within seconds, not at the timeout"


def test_cancelled_model_load_leaves_nothing_resident(worker: Any) -> None:
    client = worker.client()
    outcome: dict[str, Any] = {}
    request_id = "load-to-cancel"

    def load() -> None:
        try:
            outcome["result"] = client.call(Command.LOAD_MODEL, {"model_id": SMALL}, timeout=300,
                                            request_id=request_id)
        except WorkerError as exc:
            outcome["error"] = exc.payload

    thread = threading.Thread(target=load)
    thread.start()
    time.sleep(0.2)  # the load is under way
    worker.client().stop(request_id)
    thread.join(300)
    assert not thread.is_alive(), "a cancelled load must end"
    loaded = worker.client().call(Command.PING, timeout=10)
    assert loaded["pong"] is True, "the worker keeps serving after a cancelled load"
    if "error" in outcome:  # stopped in time: it must not stay in memory
        assert outcome["error"]["code"] == "CANCELLED"
        result = worker.client().call(Command.UNLOAD_MODEL, {"all": True}, timeout=60)
        assert result["unloaded"] == []
    # Either way a normal load and generation still work afterwards.
    worker.client().call(Command.LOAD_MODEL, {"model_id": SMALL}, timeout=300)


def test_short_soak_cycles_cancels_and_concurrency(tmp_path: Path) -> None:
    if cached_snapshot_path(SMALL) is None:
        pytest.skip(f"{SMALL} is not in the local Hugging Face cache")
    args = parse_args(["--duration", "45", "--model", SMALL, "--cancel-every", "2", "--concurrent", "3",
                       "--kill-every", "12", "--warmup-cycles", "3", "--leak-threshold", "0.25",
                       "--progress", "0"])
    report = Soak(args).run()
    assert report["passed"], report
    assert report["hangs"] == 0 and report["cancels"] >= 1 and report["kills"] >= 1
    assert max(report["recovery_s"]) < 10
