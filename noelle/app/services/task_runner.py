"""QThreadPool helpers: run blocking I/O off the GUI thread, deliver results via signals.

Every submitted job is also a task in the process-wide registry (:mod:`noelle.tasks`):
in memory only for short UI chores, persisted to the task history when the caller
names it with ``task_kind``. Optional reliability controls (all keyword-only and
prefixed so they never collide with the job's own keyword arguments):

``task_timeout_s``   the job is reported failed (``on_error``) after this long and its
                     late result is dropped. A Python thread cannot be killed, so the
                     function itself keeps running to completion in the background.
``task_dedupe_key``  refuse to start a second job with the same key while one is active;
                     ``submit`` returns the running job instead.
``latest_key``       stale-response guard: submitting a new job with the same key
                     supersedes the previous one, whose result/error/finished are dropped
                     (e.g. search-as-you-type).
"""

from __future__ import annotations

import logging
import threading
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from noelle import error_codes
from noelle.app.i18n import tr

log = logging.getLogger("noelle.tasks")


class WorkerSignals(QObject):
    result = Signal(object)
    error = Signal(str)
    progress = Signal(object)
    finished = Signal()
    done = Signal()  # internal: the thread really ended (even when the job was abandoned)


class Task(QRunnable):
    """Wraps ``fn(*args, **kwargs)``. If ``fn`` accepts ``progress``, it receives an emitter."""

    def __init__(self, fn: Callable[..., Any], *args: Any, with_progress: bool = False, **kwargs: Any) -> None:
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.with_progress = with_progress
        self.signals = WorkerSignals()
        self.task_id: str | None = None
        self._lock = threading.Lock()
        self._abandoned = False  # timed out, cancelled or superseded: drop whatever the thread returns
        self._delivered = False

    @property
    def abandoned(self) -> bool:
        return self._abandoned

    def abandon(self, message: str | None = None) -> bool:
        """Stop delivering this job's outcome. With ``message`` the caller still gets ``error`` + ``finished``
        now (timeout / cancel); without it the job disappears silently (superseded)."""
        with self._lock:
            if self._abandoned or self._delivered:
                return False
            self._abandoned = True
        if message is not None:
            _emit(self.signals.error, message)
            _emit(self.signals.finished)
        return True

    def run(self) -> None:
        registry = _registry()
        if registry is not None and self.task_id is not None:
            registry.mark_running(self.task_id)
        outcome: tuple[str, Any] = ("result", None)
        try:
            if self.with_progress:
                self.kwargs["progress"] = self._progress
            value = self.fn(*self.args, **self.kwargs)
            outcome = ("result", value)
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI
            message = f"{exc}" if str(exc) else type(exc).__name__
            outcome = ("error", message)
            _log_failure(traceback.format_exc())
            if registry is not None and self.task_id is not None:
                if self._abandoned:
                    registry.mark_cancelled(self.task_id, tr("task_runner.cancelled", "Cancelled."))
                else:
                    registry.fail(self.task_id, error_codes.classify_exception(exc).code, message)
        else:
            if registry is not None and self.task_id is not None:
                if self._abandoned:
                    registry.mark_cancelled(self.task_id, tr("task_runner.cancelled", "Cancelled."))
                else:
                    registry.complete(self.task_id)
        finally:
            with self._lock:
                deliver = not self._abandoned
                self._delivered = True
            if deliver:
                kind, value = outcome
                if kind == "error":
                    _emit(self.signals.error, value)
                else:
                    _emit(self.signals.result, value)
                _emit(self.signals.finished)
            _emit(self.signals.done)

    def _progress(self, value: Any) -> None:
        if not self._abandoned:
            _emit(self.signals.progress, value)


def _emit(signal: Any, *args: Any) -> None:
    try:
        signal.emit(*args)
    except RuntimeError:
        pass  # receiver already deleted


def _registry() -> Any:
    try:
        from noelle.tasks import get_registry

        return get_registry()
    except Exception:  # noqa: BLE001
        return None


def _log_failure(text: str) -> None:
    log.warning("background task failed:\n%s", text)


def _guard(callback: Callable[..., None]) -> Callable[..., None]:
    """Drop a result whose receiving widget was closed while the task ran (a page or dialog that is gone)."""

    def call(*args: Any) -> None:
        try:
            callback(*args)
        except RuntimeError as exc:
            if "already deleted" not in str(exc):
                raise

    return call


class TaskRunner(QObject):
    """Submits tasks and keeps them (and their signal objects) alive until ``finished``
    has been delivered on the GUI thread; otherwise queued signals to plain-function
    slots are dropped when the sender is garbage-collected."""

    def __init__(self, pool: QThreadPool | None = None) -> None:
        super().__init__()
        self.pool = pool or QThreadPool.globalInstance()
        self._live: set[Task] = set()
        self._latest: dict[str, Task] = {}
        self._dedupe: dict[str, Task] = {}

    def submit(self, fn: Callable[..., Any], *args: Any, on_result: Callable[[Any], None] | None = None,
               on_error: Callable[[str], None] | None = None, on_progress: Callable[[Any], None] | None = None,
               on_finished: Callable[[], None] | None = None, task_kind: str | None = None,
               task_title: str | None = None, task_category: str = "background",
               task_timeout_s: float | None = None, task_dedupe_key: str | None = None,
               latest_key: str | None = None, **kwargs: Any) -> Task:
        name = getattr(fn, "__name__", type(fn).__name__)
        if task_dedupe_key:
            running = self._dedupe.get(task_dedupe_key)
            if running is not None and running in self._live and not running.abandoned:
                log.info("not starting %s again: %r is still running", name, task_dedupe_key)
                return running
        task = Task(fn, *args, with_progress=on_progress is not None, **kwargs)
        task.setAutoDelete(False)
        if on_result:
            task.signals.result.connect(_guard(on_result))
        if on_error:
            task.signals.error.connect(_guard(on_error))
        if on_progress:
            task.signals.progress.connect(_guard(on_progress))
        if on_finished:
            task.signals.finished.connect(_guard(on_finished))
        task.signals.done.connect(lambda t=task: self._forget(t))
        self._live.add(task)
        if task_dedupe_key:
            self._dedupe[task_dedupe_key] = task
        if latest_key:
            previous = self._latest.get(latest_key)
            if previous is not None and previous.abandon():
                log.debug("superseded the previous %r job", latest_key)
                registry = _registry()
                if registry is not None and previous.task_id is not None:
                    registry.mark_cancelled(previous.task_id, tr("task_runner.superseded",
                                                                 "Superseded by a newer request."))
            self._latest[latest_key] = task
        self._register(task, name, task_kind, task_title, task_category, task_timeout_s, task_dedupe_key)
        log.debug("submitted %s (%d active)", name, len(self._live))
        self.pool.start(task)
        return task

    def cancel(self, task: Task, message: str | None = None) -> bool:
        """Deliver ``on_error(message)`` now and drop the job's late outcome (default: "Cancelled.")."""
        if message is None:
            message = tr("task_runner.cancelled", "Cancelled.")
        if not task.abandon(message):
            return False
        registry = _registry()
        if registry is not None and task.task_id is not None:
            registry.mark_cancelled(task.task_id, message)
        return True

    @property
    def active_count(self) -> int:
        return len(self._live)

    # ------------------------------------------------------------------ internals
    def _register(self, task: Task, name: str, kind: str | None, title: str | None, category: str,
                  timeout_s: float | None, dedupe_key: str | None) -> None:
        registry = _registry()
        if registry is None:
            return
        try:
            record = registry.create(kind or f"background.{name}", title or name, category=category,
                                     timeout_s=timeout_s, persist=kind is not None,
                                     on_cancel=lambda r, t=task: t.abandon(
                                         r.error.get("message") if r.error else tr("task_runner.cancelled",
                                                                                   "Cancelled.")),
                                     metadata={"dedupe_key": dedupe_key} if dedupe_key else None)
            task.task_id = record.id
        except Exception:  # noqa: BLE001 - tracking must never stop the job
            log.debug("could not register %s as a task", name, exc_info=True)

    def _forget(self, task: Task) -> None:
        self._live.discard(task)
        for table in (self._latest, self._dedupe):
            for key, value in list(table.items()):
                if value is task:
                    table.pop(key, None)


_runner: TaskRunner | None = None


def runner() -> TaskRunner:
    global _runner
    if _runner is None:
        _runner = TaskRunner()
    return _runner
