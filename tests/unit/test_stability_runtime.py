"""Runtime reliability (stability package W) outside the worker loop: the child-process registry,
LocalProvider cancellation and crash mapping, client liveness, OOM detection, the model manager's
limits and measured unloads, the download integrity preflight and the quantization disk check.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from collections import namedtuple
from pathlib import Path
from typing import Any, Iterator

import psutil
import pytest

from noelle.runtime import children, devices, hub_cache
from noelle.runtime import quantization_engine as qe
from noelle.runtime.client import WorkerError, _Liveness, looks_like_worker
from noelle.runtime.errors import DiskFull, ModelIncomplete, PreflightRejected
from noelle.runtime.model_manager import ModelManager, ModelSpec
from noelle.runtime.protocol import Command, ErrorCode, Event


# --------------------------------------------------------------------------- children registry
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]
SYMLINKS = pytest.mark.skipif(sys.platform == "win32", reason="symlinks need extra privileges on Windows")


@pytest.fixture()
def sleeper() -> Iterator[subprocess.Popen]:
    proc = subprocess.Popen(SLEEP)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _gone(proc: subprocess.Popen) -> bool:
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        return False
    return True


def test_sweep_kills_children_of_a_dead_owner(sleeper: subprocess.Popen) -> None:
    path = children.register(sleeper, kind="test", owner_pid=dead_pid())
    assert path is not None and path.parent == children.registry_dir()
    record = json.loads(path.read_text(encoding="utf-8"))
    expected_signature = Path(psutil.Process(sleeper.pid).cmdline()[0]).name.lower()
    assert record["pid"] == sleeper.pid and record["signature"] == expected_signature and record["create_time"] > 0
    assert children.sweep_orphans() == [sleeper.pid]
    assert _gone(sleeper) and not path.exists()


def test_sweep_leaves_children_of_a_live_owner(sleeper: subprocess.Popen) -> None:
    owner = subprocess.Popen(SLEEP)
    try:
        path = children.register(sleeper, kind="test", owner_pid=owner.pid)
        assert children.sweep_orphans() == [] and path is not None and path.exists()
        assert sleeper.poll() is None
    finally:
        owner.kill()
        owner.wait(timeout=5)
    assert children.sweep_orphans() == [sleeper.pid] and _gone(sleeper)


def test_sweep_never_kills_a_reused_pid(sleeper: subprocess.Popen) -> None:
    path = children.register(sleeper, kind="test", owner_pid=dead_pid())
    assert path is not None
    record = json.loads(path.read_text(encoding="utf-8"))
    record["create_time"] -= 120.0  # the recorded child started earlier: this pid is another process now
    path.write_text(json.dumps(record), encoding="utf-8")
    assert children.sweep_orphans() == []
    assert sleeper.poll() is None and not path.exists()  # stale record dropped, process untouched

    path = children.register(sleeper, kind="test", owner_pid=dead_pid())
    assert path is not None
    record = json.loads(path.read_text(encoding="utf-8"))
    record["signature"] = "llama-server"  # same pid and start time, different program
    path.write_text(json.dumps(record), encoding="utf-8")
    assert children.sweep_orphans() == [] and sleeper.poll() is None


def test_kill_owned_stops_this_processes_children(sleeper: subprocess.Popen) -> None:
    other = subprocess.Popen(SLEEP)
    try:
        children.register(sleeper, kind="test")  # owner: this process
        children.register(other, kind="test", owner_pid=other.pid)
        assert children.kill_owned() == [sleeper.pid] and _gone(sleeper)
        assert other.poll() is None and [r["pid"] for r in children.records()] == [other.pid]
        children.unregister(other)
        assert children.records() == []
    finally:
        other.kill()
        other.wait(timeout=5)


def test_registry_ignores_garbage(sleeper: subprocess.Popen) -> None:
    children.registry_dir().mkdir(parents=True, exist_ok=True)
    (children.registry_dir() / "123.json").write_text("{not json", encoding="utf-8")
    assert children.records() == [] and not (children.registry_dir() / "123.json").exists()
    assert children.register(dead_pid(), kind="gone") is None  # nothing to record for a dead child


# --------------------------------------------------------------------------- LocalProvider
class FakeClient:
    def __init__(self) -> None:
        self.stops: list[str | None] = []
        self.streams: list[str] = []
        self.provider: Any = None

    def stream(self, cmd, payload, timeout=None, request_id=None):  # type: ignore[no-untyped-def]
        self.streams.append(request_id)
        yield {"event": Event.ACK, "payload": {}}
        yield {"event": Event.TOKEN_STREAM, "payload": {"text": "Hi"}}
        self.provider.cancel()  # the user presses Stop mid-stream
        yield {"event": Event.GENERATION_COMPLETE, "payload": {"text": "Hi", "metrics": {}}}

    def stop(self, target_id=None):  # type: ignore[no-untyped-def]
        self.stops.append(target_id)
        return {"stopped": [target_id]}


def _provider(monkeypatch: pytest.MonkeyPatch, client: Any) -> Any:
    from noelle.providers import local_provider as module

    monkeypatch.setattr(module, "WorkerClient", lambda *_a, **_k: client)
    runtime = type("Runtime", (), {"state": "ready", "endpoint": "tcp://127.0.0.1:1", "token": None, "pid": 4242,
                                   "loaded_models": [], "runtime_caps": {}})()
    provider = module.LocalProvider(runtime_client=runtime)
    client.provider = provider
    return provider


def test_local_provider_cancel_targets_its_own_request(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeClient()
    provider = _provider(monkeypatch, client)
    provider.cancel()  # nothing in flight: nothing is sent (a bare STOP used to cancel every job)
    assert client.stops == []
    assert list(provider.stream_chat([{"role": "user", "content": "x"}], model="org/m")) == ["Hi"]
    (request_id,) = client.streams
    assert isinstance(request_id, str) and request_id and client.stops == [request_id]
    assert provider._active == set()


def test_local_provider_maps_a_worker_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.providers.provider import ProviderError

    class Crashing(FakeClient):
        def stream(self, cmd, payload, timeout=None, request_id=None):  # type: ignore[no-untyped-def]
            yield {"event": Event.ACK, "payload": {}}
            raise WorkerError({"code": "WORKER_CRASHED", "message": "gone"})

    provider = _provider(monkeypatch, Crashing())
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat([{"role": "user", "content": "x"}], model="org/m"))
    assert info.value.code == "WORKER_CRASHED" and info.value.info.recoverable
    assert "restart_runtime" in info.value.info.suggested_actions and provider.state == "WORKER_CRASHED"
    assert provider._active == set()


# --------------------------------------------------------------------------- client liveness
def test_liveness_reports_a_dead_worker_at_once() -> None:
    live = _Liveness(dead_pid(), 20.0)
    error = live.check()
    assert error is not None and error["code"] == ErrorCode.WORKER_CRASHED


def test_liveness_needs_proven_heartbeats_before_reporting_silence() -> None:
    live = _Liveness(os.getpid(), 0.05)
    time.sleep(0.1)
    assert live.check() is None  # an old worker (or a test fake) that never sends heartbeats
    live.saw({"id": "r", "event": Event.ACK, "payload": {"heartbeats": True, "pid": os.getpid()}})
    time.sleep(0.1)
    live._next_check = 0.0
    error = live.check()
    assert error is not None and error["code"] == ErrorCode.WORKER_UNRESPONSIVE
    learned = _Liveness(None, 20.0)
    learned.saw({"id": None, "event": Event.HEARTBEAT, "payload": {"pid": 77}})
    assert learned.pid == 77 and learned.heartbeats


def test_looks_like_worker_rejects_other_processes() -> None:
    assert not looks_like_worker(os.getpid())  # pytest, not a worker
    assert not looks_like_worker(dead_pid())
    assert not looks_like_worker(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(("argv", "expected"), [
    ([sys.executable, "-m", "noelle", "worker", "--port", "0"], True),  # source install
    ([str(Path("/Applications/Noelle.app/Contents/MacOS/Noelle")), "worker", "--parent-pid", "1"], True),
    (["Noelle.exe", "worker", "--parent-pid", "1"], True),  # frozen Windows bundle
    ([str(Path("/opt/noelle/Noelle")), "worker"], True),
    ([sys.executable, "-m", "noelle", "server"], False),  # another Noelle process
    ([sys.executable, str(Path("/src/NoelleApp/.venv/bin/pytest")), "tests/unit/test_worker.py"], False),
    ([str(Path("/usr/bin/worker"))], False),
])
def test_looks_like_worker_matches_source_and_frozen_command_lines(monkeypatch: pytest.MonkeyPatch,
                                                                    argv: list[str], expected: bool) -> None:
    class Proc:
        def __init__(self, _pid: int) -> None:
            pass

        def status(self) -> str:
            return psutil.STATUS_RUNNING

        def create_time(self) -> float:
            return 100.0

        def cmdline(self) -> list[str]:
            return argv

    monkeypatch.setattr(psutil, "Process", Proc)
    assert looks_like_worker(1234) is expected
    assert looks_like_worker(1234, started=50.0) is False  # created after worker.json: a reused pid


# --------------------------------------------------------------------------- devices
def test_is_oom_recognises_mlx_metal_and_memory_error() -> None:
    assert devices.is_oom(RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory "
                                       "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"))
    assert devices.is_oom(RuntimeError("[metal::malloc] Attempting to allocate 9000000000 bytes"))
    assert devices.is_oom(MemoryError())
    assert devices.is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert not devices.is_oom(ValueError("shape mismatch"))


def test_empty_cache_flushes_mlx_only_when_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    fake = type(sys)("mlx.core")
    fake.clear_cache = lambda: calls.append("clear")  # type: ignore[attr-defined]
    fake.get_active_memory = lambda: 1234  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx.core", fake)
    devices.empty_cache("cpu")
    assert calls == ["clear"] and devices.mlx_active_bytes() == 1234
    monkeypatch.delitem(sys.modules, "mlx.core")
    devices.empty_cache("cpu")
    assert calls == ["clear"] and devices.mlx_active_bytes() is None


# --------------------------------------------------------------------------- model manager
class FakeEngine:
    def release(self) -> None:
        pass


def _load(manager: ModelManager, tmp_path: Path, model_id: str, **spec: Any) -> str:
    folder = tmp_path / model_id.replace("/", "_")
    folder.mkdir(exist_ok=True)
    manager._load_engine = lambda *_a: (FakeEngine(), "fake")  # type: ignore[method-assign]
    return manager.ensure(ModelSpec(model_id=model_id, local_path=str(folder), **spec)).key


def test_cache_key_includes_revision_remote_code_and_engine() -> None:
    plain = ModelSpec(model_id="org/m").key("cpu")
    assert plain == "org/m|auto|cpu"  # ordinary keys are unchanged
    assert ModelSpec(model_id="org/m", revision="main").key("cpu") == plain
    keys = {plain, ModelSpec(model_id="org/m", revision="abc123").key("cpu"),
            ModelSpec(model_id="org/m", trust_remote_code=True).key("cpu"),
            ModelSpec(model_id="org/m", engine="llama_server").key("cpu")}
    assert len(keys) == 4


def test_max_loaded_models_evicts_the_least_recently_used(tmp_path: Path) -> None:
    manager = ModelManager("cpu", max_loaded=2)
    a = _load(manager, tmp_path, "org/a")
    b = _load(manager, tmp_path, "org/b")
    _load(manager, tmp_path, "org/a")  # a used again: b is now the oldest
    c = _load(manager, tmp_path, "org/c")
    assert [m["key"] for m in manager.snapshot()] == [a, c] and b not in manager.keys_matching()
    with manager.pinned(a, c):  # every resident model is in use: the job still gets its model
        _load(manager, tmp_path, "org/d")
    assert len(manager.snapshot()) == 3


def test_make_room_refuses_when_only_pinned_models_remain(tmp_path: Path) -> None:
    manager = ModelManager("cpu")
    a = _load(manager, tmp_path, "org/a")
    resident = manager.resident_bytes()
    with manager.pinned(a):
        with pytest.raises(PreflightRejected) as info:
            manager.make_room(10**9, resident + 1000, keep=set(), model_id="org/big")
        assert info.value.extra["preflight"] is True and info.value.extra["pinned"] == [a]
        assert info.value.code == ErrorCode.OOM
        assert manager.make_room(10**9, resident + 1000, force=True) == []  # "Load anyway"
        assert manager.make_room(100, resident + 1000) == []  # fits next to the pinned model
    assert manager.make_room(10**9, resident + 1000) == [a]  # unpinned: evicted


def test_unload_reports_measured_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = ModelManager("cpu")
    key = _load(manager, tmp_path, "org/a")
    readings = iter([{"device": "mps", "allocated": 5000, "process_rss": 9000},
                     {"device": "mps", "allocated": 1000, "process_rss": 8000}])
    monkeypatch.setattr(manager, "measure_memory", lambda device=None: next(readings))
    report = manager.unload_keys([key])
    assert report["unloaded"] == [key] and report["freed_bytes"] == 4000 and report["freed_metric"] == "allocated"
    assert report["memory_after"]["allocated"] == 1000

    key = _load(manager, tmp_path, "org/b")
    blind = {"device": "cpu", "allocated": None, "process_rss": None}
    monkeypatch.setattr(manager, "measure_memory", lambda device=None: blind)
    report = manager.unload_keys([key])
    assert report["unloaded"] == [key] and report["freed_bytes"] is None  # never claimed without a measurement

    key = _load(manager, tmp_path, "org/c")
    monkeypatch.undo()
    report = manager.unload_keys([key])
    assert report["freed_metric"] == "process_rss" and report["freed_bytes"] >= 0
    assert report["memory_after"]["process_rss"] > 0


# --------------------------------------------------------------------------- integrity preflight
def _hf_snapshot(root: Path) -> tuple[Path, Path]:
    repo = root / "models--org--m"
    blobs = repo / "blobs"
    snapshot = repo / "snapshots" / "abc123"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    index = {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
    (blobs / "idx").write_text(json.dumps(index), encoding="utf-8")
    (snapshot / "model.safetensors.index.json").symlink_to(blobs / "idx")
    (blobs / "etag1").write_bytes(b"x")
    (snapshot / "model-00001-of-00002.safetensors").symlink_to(blobs / "etag1")
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    return repo, snapshot


@SYMLINKS
def test_integrity_preflight_detects_missing_and_dangling_shards(tmp_path: Path) -> None:
    repo, snapshot = _hf_snapshot(tmp_path)
    assert hub_cache.snapshot_problems(snapshot) == ["model-00002-of-00002.safetensors"]
    (snapshot / "model-00002-of-00002.safetensors").symlink_to(repo / "blobs" / "etag2")  # blob never finished
    assert hub_cache.snapshot_problems(snapshot) == ["model-00002-of-00002.safetensors"]
    (repo / "blobs" / "etag2").write_bytes(b"y")
    assert hub_cache.snapshot_problems(snapshot) == []


@SYMLINKS
def test_integrity_preflight_detects_partial_blobs_of_this_snapshot(tmp_path: Path) -> None:
    repo, snapshot = _hf_snapshot(tmp_path)
    (repo / "blobs" / "etag2").write_bytes(b"y")
    (snapshot / "model-00002-of-00002.safetensors").symlink_to(repo / "blobs" / "etag2")
    partial = repo / "blobs" / "etag3.incomplete"
    partial.write_bytes(b"z")
    assert hub_cache.snapshot_problems(snapshot) == ["partial download etag3.incomplete"]
    assert hub_cache.snapshot_problems(snapshot, check_incomplete_blobs=False) == []
    old = snapshot.stat().st_mtime - 3600  # left over from an older revision
    os.utime(partial, (old, old))
    assert hub_cache.snapshot_problems(snapshot) == []


def test_model_manager_refuses_an_incomplete_download(tmp_path: Path) -> None:
    folder = tmp_path / "local"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8")
    manager = ModelManager("cpu")
    manager._load_engine = lambda *_a: pytest.fail("must not load")  # type: ignore[method-assign]
    with pytest.raises(ModelIncomplete) as info:
        manager.ensure(ModelSpec(model_id="org/m", local_path=str(folder)))
    assert info.value.code == ErrorCode.MODEL_INCOMPLETE and info.value.hint
    assert info.value.extra["missing"] == ["model-00001-of-00001.safetensors"]
    with pytest.raises(ModelIncomplete):
        manager.ensure(ModelSpec(model_id="org/g", local_path=str(folder), gguf_file="m-Q4_K_M.gguf"))


# --------------------------------------------------------------------------- quantization disk check
def test_quantize_refuses_when_the_disk_is_too_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "src"
    source.mkdir()
    with (source / "model.safetensors").open("wb") as handle:
        handle.truncate(40 * 1024**2)  # 20 M params stored as FP16
    target = tmp_path / "out" / "m-4bit"
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(qe.shutil, "disk_usage", lambda _path: usage(0, 0, 1024**3))
    with pytest.raises(DiskFull) as info:
        qe.check_disk_space(source, target, "mlx_4bit")
    extra = info.value.extra
    assert info.value.code == ErrorCode.DISK_FULL and extra["path"] == str(tmp_path)
    assert extra["estimate_bytes"] == int(20 * 1024**2 * 0.6)
    assert extra["required_bytes"] == int(extra["estimate_bytes"] * 1.1) + qe.DISK_MARGIN_BYTES
    gguf = qe.estimate_output_bytes(source, "gguf_q4_k_m")
    assert gguf > extra["estimate_bytes"]  # the FP16 intermediate counts too
    monkeypatch.setattr(qe.shutil, "disk_usage", lambda _path: usage(0, 0, 5 * 1024**3))
    assert qe.check_disk_space(source, target, "mlx_4bit")["free_bytes"] == 5 * 1024**3


# --------------------------------------------------------------------------- misc
def test_worker_error_codes_exist() -> None:
    for name in ("PROTOCOL_MISMATCH", "BUSY", "DUPLICATE_REQUEST", "DISK_FULL", "MODEL_INCOMPLETE",
                 "WORKER_UNRESPONSIVE"):
        assert ErrorCode[name] == name
    assert Command.STOP_GENERATION == "STOP_GENERATION"
    gc.collect()
    assert psutil.pid_exists(os.getpid())
