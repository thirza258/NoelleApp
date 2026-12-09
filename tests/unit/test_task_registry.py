"""Task lifecycle core + SQLite history: states, late events, dedupe, limits, cancel, timeouts, recovery."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from noelle import error_codes, paths
from noelle.tasks import DuplicateTaskError, TaskRegistry, TaskState
from noelle.tasks.store import SchemaTooNew, TaskStore


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_lifecycle_and_late_events_are_ignored() -> None:
    reg = TaskRegistry()
    seen: list[str] = []
    reg.add_listener(lambda r: seen.append(str(r.state)))
    task = reg.create("job", "Job")
    assert reg.mark_initializing(task.id) and reg.mark_running(task.id)
    assert reg.update(task.id, progress=0.5, message="half")
    assert reg.complete(task.id)
    # Duplicate terminal, out-of-order running and a late progress update after completion are all ignored.
    assert not reg.complete(task.id)
    assert not reg.mark_running(task.id)
    assert not reg.update(task.id, progress=0.9)
    assert not reg.fail(task.id, "OOM", "late")
    record = reg.get(task.id)
    assert record.state == TaskState.COMPLETED and record.progress == 1.0 and record.error is None
    assert seen == ["queued", "initializing", "running", "running", "completed"]


def test_fail_annotates_noelle_code_and_cancel_code_means_cancelled() -> None:
    reg = TaskRegistry()
    a = reg.create("a")
    reg.fail(a.id, "OOM", "out of memory")
    assert reg.get(a.id).error["noelle_code"] == "NOELLE-GPU-001"
    b = reg.create("b")
    reg.fail(b.id, "CANCELLED", "stopped by user")
    assert reg.get(b.id).state == TaskState.CANCELLED


def test_dedupe_key_refuses_a_second_active_task() -> None:
    reg = TaskRegistry()
    first = reg.create("download", dedupe_key="download:x")
    with pytest.raises(DuplicateTaskError) as info:
        reg.create("download", dedupe_key="download:x")
    assert info.value.existing.id == first.id
    reg.complete(first.id)
    assert reg.create("download", dedupe_key="download:x").id != first.id  # free again once finished


def test_concurrency_limit_queues_runner_tasks_fifo() -> None:
    reg = TaskRegistry(limits={"gpu": 1})
    started: list[str] = []
    a = reg.create("a", category="gpu", runner=lambda r: started.append(r.id))
    b = reg.create("b", category="gpu", runner=lambda r: started.append(r.id))
    c = reg.create("c", category="gpu", runner=lambda r: started.append(r.id))
    assert started == [a.id] and reg.get(b.id).state == TaskState.QUEUED
    reg.cancel(c.id)  # a queued task that never started is cancelled immediately
    assert reg.get(c.id).state == TaskState.CANCELLED
    reg.complete(a.id)
    assert started == [a.id, b.id] and reg.get(b.id).state == TaskState.INITIALIZING


def test_runner_exception_fails_only_its_task() -> None:
    reg = TaskRegistry(limits={"x": 2})

    def boom(_record: object) -> None:
        raise MemoryError("no memory")

    task = reg.create("bad", category="x", runner=boom)
    record = reg.get(task.id)
    assert record.state == TaskState.FAILED and record.error["noelle_code"] == "NOELLE-GPU-001"


def test_concurrent_drains_never_oversubscribe() -> None:
    reg = TaskRegistry(limits={"x": 2})
    running: list[str] = []
    lock = threading.Lock()

    def runner(record: object) -> None:
        with lock:
            running.append(record.id)  # type: ignore[attr-defined]

    threads = [threading.Thread(target=lambda: reg.create("t", category="x", runner=runner)) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(running) == 2 and reg.running_count("x") == 2


def test_cancel_waits_for_owner_then_forces_after_grace() -> None:
    clock = Clock()
    reg = TaskRegistry(clock=clock, cancel_grace_s=5)
    asked: list[str] = []
    task = reg.create("gen", on_cancel=lambda r: asked.append(r.id))
    reg.mark_running(task.id)
    assert reg.cancel(task.id)
    assert asked == [task.id] and reg.get(task.id).state == TaskState.RUNNING
    assert reg.get(task.id).cancel_requested
    assert reg.cancel(task.id) and asked == [task.id], "a second cancel must not call the hook again"
    clock.now += 6
    assert reg.tick() == [task.id]
    assert reg.get(task.id).state == TaskState.CANCELLED


def test_owner_confirmed_cancel() -> None:
    reg = TaskRegistry()
    task = reg.create("gen", on_cancel=lambda r: reg.mark_cancelled(r.id, "stopped"))
    reg.mark_running(task.id)
    reg.cancel(task.id)
    assert reg.get(task.id).state == TaskState.CANCELLED


def test_timeout_fails_the_task_and_asks_the_owner_to_stop() -> None:
    clock = Clock()
    reg = TaskRegistry(clock=clock)
    stopped: list[str] = []
    task = reg.create("slow", timeout_s=10, on_cancel=lambda r: stopped.append(r.id))
    reg.mark_running(task.id)
    clock.now += 5
    assert reg.tick() == []
    clock.now += 6
    assert reg.tick() == [task.id]
    record = reg.get(task.id)
    assert record.state == TaskState.FAILED and record.error["noelle_code"] == "NOELLE-TASK-003"
    assert stopped == [task.id]


def test_queued_tasks_do_not_time_out() -> None:
    clock = Clock()
    reg = TaskRegistry(clock=clock)
    task = reg.create("waiting", timeout_s=1)
    clock.now += 100
    assert reg.tick() == [] and reg.get(task.id).state == TaskState.QUEUED


def test_cleanup_hooks_run_exactly_once() -> None:
    reg = TaskRegistry()
    calls: list[str] = []
    task = reg.create("x")
    reg.add_cleanup(task.id, lambda r: calls.append(str(r.state)))
    reg.mark_running(task.id)
    reg.fail(task.id, "INTERNAL", "boom")
    reg.complete(task.id)
    assert calls == ["failed"]
    reg.add_cleanup(task.id, lambda r: calls.append("late"))  # already finished: runs immediately
    assert calls == ["failed", "late"]


def test_bad_listener_does_not_break_the_registry() -> None:
    reg = TaskRegistry()
    reg.add_listener(lambda r: 1 / 0)
    task = reg.create("x")
    assert reg.complete(task.id)


def test_history_is_bounded_in_memory() -> None:
    reg = TaskRegistry(history_limit=10)
    for _ in range(30):
        reg.complete(reg.create("x").id)
    assert len(reg.recent(100)) == 10


# ------------------------------------------------------------------ store
def test_store_persists_and_reports_interrupted_tasks(tmp_path: Path) -> None:
    db = tmp_path / "tasks.db"
    store = TaskStore(db)
    reg = TaskRegistry(store)
    done = reg.create("download", "repo/a")
    reg.complete(done.id)
    running = reg.create("training", "run 1")
    reg.mark_running(running.id)
    chore = reg.create("ui-chore", persist=False)
    reg.mark_running(chore.id)
    store.flush()
    store.close()

    reopened = TaskRegistry(TaskStore(db))
    interrupted = reopened.recover_interrupted()
    assert [r.id for r in interrupted] == [running.id]
    assert interrupted[0].state == TaskState.INTERRUPTED
    assert interrupted[0].error["noelle_code"] == "NOELLE-TASK-002"
    ids = {r.id for r in reopened.recent(50)}
    assert done.id in ids and chore.id not in ids, "ephemeral tasks never reach the history"


def test_damaged_history_is_quarantined_and_recreated(tmp_path: Path) -> None:
    db = tmp_path / "tasks.db"
    db.write_bytes(b"this is not a sqlite database" * 100)
    store = TaskStore(db)
    assert store.recovered_path is not None and store.recovered_path.parent == paths.backups_dir()
    reg = TaskRegistry(store)
    reg.complete(reg.create("x").id)
    store.flush()
    assert store.load_recent(5)


def test_newer_history_schema_is_refused_untouched(tmp_path: Path) -> None:
    db = tmp_path / "tasks.db"
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA user_version=99")
    conn.close()
    before = db.read_bytes()
    with pytest.raises(SchemaTooNew):
        TaskStore(db)
    assert db.read_bytes() == before


def test_progress_writes_are_coalesced(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.db")
    reg = TaskRegistry(store, progress_save_interval_s=3600)
    task = reg.create("gen")
    reg.mark_running(task.id)
    started = time.perf_counter()
    for index in range(2000):
        reg.update(task.id, progress=index / 2000)
    assert time.perf_counter() - started < 2.0
    reg.complete(task.id)
    store.flush()
    assert store.load_recent(1)[0].state == TaskState.COMPLETED


# ------------------------------------------------------------------ error codes
def test_every_mapping_points_at_a_defined_code() -> None:
    for table in (error_codes._WORKER, error_codes._PROVIDER, error_codes._OTHER):
        for target in table.values():
            assert target in error_codes.CODES
    for code, entry in error_codes.CODES.items():
        assert code.startswith("NOELLE-") and entry.area in error_codes.AREAS and entry.hint


def test_classification_by_source() -> None:
    assert error_codes.classify("UNAUTHORIZED").code == "NOELLE-IPC-007"
    assert error_codes.classify("UNAUTHORIZED", source="provider").code == "NOELLE-PROVIDER-002"
    assert error_codes.classify("NOELLE-GPU-002").code == "NOELLE-GPU-002"
    assert error_codes.classify("something new").code == error_codes.DEFAULT
    payload = error_codes.annotate({"code": "TIMEOUT", "message": "slow"})
    assert payload["noelle_code"] == "NOELLE-IPC-002"
    assert error_codes.describe(payload) == "NOELLE-IPC-002: slow"


def test_exception_classification() -> None:
    import errno

    assert error_codes.classify_exception(OSError(errno.ENOSPC, "full")).code == "NOELLE-STORAGE-002"
    assert error_codes.classify_exception(MemoryError()).code == "NOELLE-GPU-001"
    assert error_codes.classify_exception(TimeoutError()).code == "NOELLE-TASK-003"
    assert error_codes.classify_exception(sqlite3.OperationalError("locked")).code == "NOELLE-STORAGE-001"
    assert error_codes.classify_exception(RuntimeError("MPS backend out of memory")).code == "NOELLE-GPU-001"
