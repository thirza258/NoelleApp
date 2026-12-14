"""Desktop adapter around the task registry (:mod:`noelle.tasks`).

Owns the process-wide :class:`~noelle.tasks.core.TaskRegistry` backed by ``tasks.db``,
re-emits every change as a Qt signal on the GUI thread, enforces timeouts once a
second, and mirrors the download and training managers' own job models into tasks so
the diagnostics page and the task history see every long operation in one place.
Worker requests register themselves (``RuntimeClient.request``) and background
thread jobs through ``TaskRunner.submit``.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from noelle.app.i18n import tr
from noelle.tasks import TaskRecord, TaskRegistry, set_registry
from noelle.tasks.core import DuplicateTaskError

log = logging.getLogger("noelle.tasks")


class TaskManager(QObject):
    task_changed = Signal(dict)  # TaskRecord.to_dict(), delivered on the GUI thread

    def __init__(self, settings: Any = None, *, store: Any = "default", parent: QObject | None = None) -> None:
        super().__init__(parent)
        if store == "default":
            store = _open_store()
        limits = settings.get("tasks.limits") if settings is not None else None
        grace = settings.get("tasks.cancel_grace_s", 10.0) if settings is not None else 10.0
        self.registry = TaskRegistry(store, limits=limits if isinstance(limits, dict) else None,
                                     cancel_grace_s=float(grace or 10.0))
        self.store = store
        set_registry(self.registry)
        self.registry.add_listener(self._on_record)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self._downloads: dict[str, str] = {}  # repo_id -> task id
        self._training: dict[str, str] = {}  # run id -> task id
        self.interrupted: list[TaskRecord] = []

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> list[TaskRecord]:
        """Report tasks a previous session left unfinished and start the timeout clock."""
        self.interrupted = self.registry.recover_interrupted()
        self._timer.start()
        return self.interrupted

    def shutdown(self) -> None:
        self._timer.stop()
        try:
            self.registry.flush(3.0)
            self.registry.close()
        except Exception:  # noqa: BLE001 - never block quitting
            log.debug("task history close failed", exc_info=True)

    def cancel(self, task_id: str) -> bool:
        return self.registry.cancel(task_id)

    # ------------------------------------------------------------------ mirrors
    def attach_downloads(self, downloads: Any) -> None:
        downloads.job_added.connect(lambda repo: self._download_changed(downloads, repo, added=True))
        downloads.job_updated.connect(lambda repo: self._download_changed(downloads, repo))
        downloads.job_finished.connect(lambda repo, _ok: self._download_changed(downloads, repo))

    def attach_training(self, training: Any) -> None:
        if training is None:
            return
        training.job_added.connect(lambda run_id: self._training_changed(training, run_id))
        training.job_updated.connect(lambda run_id: self._training_changed(training, run_id))
        training.job_finished.connect(lambda run_id, _ok: self._training_changed(training, run_id))

    # ------------------------------------------------------------------ internals
    def _on_record(self, record: TaskRecord) -> None:
        try:
            self.task_changed.emit(record.to_dict())
        except RuntimeError:  # the manager is being destroyed during shutdown
            pass

    def _tick(self) -> None:
        try:
            self.registry.tick()
        except Exception:  # noqa: BLE001 - the clock must keep running
            log.exception("task timeout check failed")

    def _download_changed(self, downloads: Any, repo_id: str, *, added: bool = False) -> None:
        job = downloads.job(repo_id)
        if job is None:
            return
        task_id = self._downloads.get(repo_id)
        record = self.registry.get(task_id) if task_id else None
        if job.active and (record is None or record.terminal):
            try:
                record = self.registry.create(
                    "download", getattr(job, "display_name", None) or repo_id, category="download",
                    dedupe_key=f"download:{repo_id}", task_id=f"download-{uuid.uuid4().hex[:12]}",
                    on_cancel=lambda _r, repo=repo_id: downloads.cancel(repo),
                    metadata={"repo_id": repo_id, "revision": job.revision, "source": getattr(job, "source", "hf")})
            except DuplicateTaskError as exc:
                record = exc.existing
            self._downloads[repo_id] = record.id
            task_id = record.id
        if task_id is None:
            return
        status = job.status
        if status in ("planning", "downloading"):
            self.registry.update(task_id, progress=job.fraction if job.download_bytes else None,
                                 message=tr("task_manager.planning", "Planning") if status == "planning" else None)
        elif status == "done":
            self.registry.complete(task_id, message=job.path or "")
        elif status == "cancelled":
            self.registry.mark_cancelled(task_id, tr("task_manager.download_cancelled", "Download cancelled."))
        elif status == "paused":
            self.registry.mark_cancelled(task_id, tr("task_manager.download_paused",
                                                     "Download paused; resume it from Storage."))
        elif status == "error":
            self.registry.fail(task_id, job.error_code or "DOWNLOAD_ERROR",
                               job.error or tr("task_manager.download_failed", "The download failed."),
                               source="download")

    def _training_changed(self, training: Any, run_id: str) -> None:
        try:
            run = training.get(run_id)
        except Exception:  # noqa: BLE001
            return
        if not run:
            return
        status = str(run.get("status") or "")
        task_id = self._training.get(run_id)
        record = self.registry.get(task_id) if task_id else None
        active = status in ("queued", "preparing", "training", "stopping")
        if active and (record is None or record.terminal):
            try:
                record = self.registry.create(
                    "training", str(run.get("name") or run_id), category="training",
                    dedupe_key=f"training:{run_id}", task_id=f"training-{uuid.uuid4().hex[:12]}",
                    on_cancel=lambda _r, rid=run_id: training.stop(rid),
                    metadata={"run_id": run_id, "model_id": run.get("model_id")})
            except DuplicateTaskError as exc:
                record = exc.existing
            self._training[run_id] = record.id
            task_id = record.id
        if task_id is None:
            return
        if status == "preparing":
            self.registry.mark_initializing(task_id, tr("task_manager.preparing", "Preparing"))
        elif status in ("training", "stopping"):
            step, total = run.get("step"), run.get("total_steps")
            progress = float(step) / float(total) if isinstance(step, (int, float)) and total else None
            self.registry.update(task_id, progress=progress,
                                 message=tr("task_manager.stopping", "Stopping") if status == "stopping" else None)
        elif status == "completed":
            self.registry.complete(task_id, message=str(run.get("output_path") or ""))
        elif status in ("stopped", "interrupted"):
            self.registry.mark_cancelled(task_id, tr("task_manager.training_stopped",
                                                     "Training stopped; it can resume from its last checkpoint."))
        elif status in ("failed", "oom"):
            self.registry.fail(task_id, "OOM" if status == "oom" else "TRAINING_FAILED",
                               str(run.get("error") or tr("task_manager.training_failed", "Training failed.")))


def _open_store() -> Any:
    try:
        from noelle.tasks.store import TaskStore

        return TaskStore()
    except Exception as exc:  # noqa: BLE001 - history is optional; tasks still work in memory
        log.warning("task history unavailable (%s); tasks are tracked in memory only", exc)
        return None
