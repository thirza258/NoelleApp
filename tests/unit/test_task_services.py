"""Qt task services: TaskRunner tracking (dedupe, supersede, cancel, crash) and TaskManager mirrors."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QObject, QThreadPool, Signal

from noelle.app.services.task_manager import TaskManager
from noelle.app.services.task_runner import TaskRunner
from noelle.tasks import TaskRegistry, TaskState, set_registry
from noelle.tasks.store import TaskStore


@pytest.fixture()
def registry() -> Any:
    reg = TaskRegistry()
    set_registry(reg)
    yield reg
    set_registry(None)


@pytest.fixture()
def runner(qtbot: Any) -> Any:
    pool = QThreadPool()
    pool.setMaxThreadCount(4)
    yield TaskRunner(pool)
    pool.waitForDone(5000)


def test_runner_tracks_success_and_failure(qtbot: Any, runner: TaskRunner, registry: TaskRegistry) -> None:
    results: list[Any] = []
    errors: list[str] = []
    ok = runner.submit(lambda: 42, on_result=results.append, task_kind="test.ok", task_title="ok")
    bad = runner.submit(lambda: 1 / 0, on_error=errors.append, task_kind="test.bad")
    qtbot.waitUntil(lambda: bool(results) and bool(errors), timeout=5000)
    qtbot.waitUntil(lambda: runner.active_count == 0, timeout=5000)
    assert results == [42] and errors == ["division by zero"]
    assert registry.get(ok.task_id).state == TaskState.COMPLETED
    failed = registry.get(bad.task_id)
    assert failed.state == TaskState.FAILED and failed.error["noelle_code"]


def test_dedupe_key_returns_the_running_job(qtbot: Any, runner: TaskRunner, registry: TaskRegistry) -> None:
    gate = threading.Event()
    first = runner.submit(gate.wait, 5, task_dedupe_key="scan")
    second = runner.submit(gate.wait, 5, task_dedupe_key="scan")
    assert second is first
    gate.set()
    qtbot.waitUntil(lambda: runner.active_count == 0, timeout=5000)
    third = runner.submit(lambda: None, task_dedupe_key="scan")
    assert third is not first


def test_latest_key_supersedes_the_previous_job(qtbot: Any, runner: TaskRunner, registry: TaskRegistry) -> None:
    gate = threading.Event()
    results: list[str] = []
    old = runner.submit(lambda: (gate.wait(5), "old")[1], on_result=results.append, latest_key="search")
    new = runner.submit(lambda: "new", on_result=results.append, latest_key="search")
    qtbot.waitUntil(lambda: results == ["new"], timeout=5000)
    gate.set()
    qtbot.waitUntil(lambda: runner.active_count == 0, timeout=5000)
    qtbot.wait(100)
    assert results == ["new"], "a superseded job's late result must be dropped"
    assert registry.get(old.task_id).state == TaskState.CANCELLED
    assert registry.get(new.task_id).state == TaskState.COMPLETED


def test_cancel_through_the_registry_releases_the_ui(qtbot: Any, runner: TaskRunner, registry: TaskRegistry) -> None:
    gate = threading.Event()
    errors: list[str] = []
    finished: list[bool] = []
    task = runner.submit(gate.wait, 5, on_error=errors.append, on_finished=lambda: finished.append(True),
                         task_kind="test.hang")
    qtbot.waitUntil(lambda: registry.get(task.task_id).state == TaskState.RUNNING, timeout=5000)
    registry.cancel(task.task_id)
    qtbot.waitUntil(lambda: bool(finished), timeout=2000)  # the UI is released before the thread ends
    assert errors == ["Cancelled."]
    gate.set()
    qtbot.waitUntil(lambda: runner.active_count == 0, timeout=5000)
    assert registry.get(task.task_id).state == TaskState.CANCELLED
    assert finished == [True], "finished must be delivered exactly once"


def test_timeout_releases_a_hung_job(qtbot: Any, runner: TaskRunner, registry: TaskRegistry) -> None:
    gate = threading.Event()
    errors: list[str] = []
    task = runner.submit(gate.wait, 10, on_error=errors.append, task_timeout_s=0.2)
    qtbot.waitUntil(lambda: registry.get(task.task_id).state == TaskState.RUNNING, timeout=5000)
    qtbot.wait(300)
    registry.tick()
    qtbot.waitUntil(lambda: bool(errors), timeout=2000)
    assert registry.get(task.task_id).error["noelle_code"] == "NOELLE-TASK-003"
    gate.set()


def test_ephemeral_jobs_are_not_persisted(qtbot: Any, runner: TaskRunner, tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.db")
    reg = TaskRegistry(store)
    set_registry(reg)
    try:
        runner.submit(lambda: None)  # an untracked UI chore
        runner.submit(lambda: None, task_kind="model.analyze", task_title="Analyze")
        qtbot.waitUntil(lambda: runner.active_count == 0, timeout=5000)
        store.flush()
        assert [r.kind for r in store.load_recent(10)] == ["model.analyze"]
    finally:
        set_registry(None)
        store.close()


# ------------------------------------------------------------------ TaskManager mirrors
@dataclass
class FakeJob:
    status: str = "planning"
    download_bytes: int = 0
    fraction: float = 0.0
    path: str | None = None
    error: str | None = None
    error_code: str | None = None
    revision: str = "main"

    @property
    def active(self) -> bool:
        return self.status in ("planning", "downloading")


class FakeDownloads(QObject):
    job_added = Signal(str)
    job_updated = Signal(str)
    job_finished = Signal(str, bool)

    def __init__(self) -> None:
        super().__init__()
        self.jobs: dict[str, FakeJob] = {}
        self.cancelled: list[str] = []

    def job(self, repo_id: str) -> FakeJob | None:
        return self.jobs.get(repo_id)

    def cancel(self, repo_id: str) -> None:
        self.cancelled.append(repo_id)
        self.jobs[repo_id].status = "cancelled"
        self.job_finished.emit(repo_id, False)


@pytest.fixture()
def manager(qtbot: Any) -> Any:
    mgr = TaskManager(None, store=None)
    yield mgr
    mgr.shutdown()
    set_registry(None)


def test_downloads_are_mirrored_as_tasks(manager: TaskManager) -> None:
    downloads = FakeDownloads()
    manager.attach_downloads(downloads)
    downloads.jobs["org/a"] = FakeJob()
    downloads.job_added.emit("org/a")
    downloads.jobs["org/a"].status, downloads.jobs["org/a"].download_bytes, downloads.jobs["org/a"].fraction = (
        "downloading", 100, 0.5)
    downloads.job_updated.emit("org/a")
    [record] = manager.registry.active()
    assert record.kind == "download" and record.progress == 0.5
    downloads.jobs["org/a"].status = "done"
    downloads.job_finished.emit("org/a", True)
    assert manager.registry.get(record.id).state == TaskState.COMPLETED


def test_download_errors_carry_storage_codes_and_cancel_reaches_the_manager(manager: TaskManager) -> None:
    downloads = FakeDownloads()
    manager.attach_downloads(downloads)
    downloads.jobs["org/a"] = FakeJob()
    downloads.job_added.emit("org/a")
    task_id = manager.registry.active()[0].id
    downloads.jobs["org/a"].status, downloads.jobs["org/a"].error_code = "error", "DISK_FULL"
    downloads.jobs["org/a"].error = "No space left"
    downloads.job_finished.emit("org/a", False)
    assert manager.registry.get(task_id).error["noelle_code"] == "NOELLE-STORAGE-002"

    downloads.jobs["org/b"] = FakeJob(status="downloading")
    downloads.job_added.emit("org/b")
    b = next(r for r in manager.registry.active() if r.title == "org/b")
    assert manager.cancel(b.id)
    assert downloads.cancelled == ["org/b"]
    assert manager.registry.get(b.id).state == TaskState.CANCELLED


def test_a_retried_download_gets_a_fresh_task(manager: TaskManager) -> None:
    downloads = FakeDownloads()
    manager.attach_downloads(downloads)
    downloads.jobs["org/a"] = FakeJob(status="error", error="boom")
    downloads.job_added.emit("org/a")  # already failed before we saw it: nothing to track
    assert manager.registry.active() == []
    downloads.jobs["org/a"] = FakeJob()
    downloads.job_added.emit("org/a")
    first = manager.registry.active()[0].id
    downloads.jobs["org/a"].status = "paused"
    downloads.job_updated.emit("org/a")
    downloads.jobs["org/a"].status = "downloading"
    downloads.job_updated.emit("org/a")
    second = manager.registry.active()[0].id
    assert first != second and manager.registry.get(first).state == TaskState.CANCELLED
