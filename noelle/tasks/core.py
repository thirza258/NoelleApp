"""Centralised task lifecycle: one state machine for every long-running operation.

Every long operation (a worker request, a background thread job, a download, a training
run, a cloud stream) can be represented by a :class:`TaskRecord` owned by one
:class:`TaskRegistry`::

    QUEUED -> INITIALIZING -> RUNNING -> COMPLETED | FAILED | CANCELLED
                                           (INTERRUPTED: found unfinished after a restart)

Guarantees:

* **Explicit, monotonic states.** Illegal or late transitions (an event that arrives
  after the task already finished, a duplicate terminal event, an out-of-order
  "running" after "completed") are ignored and return ``False``; terminal states are
  final.
* **Correlation.** Every task has an id and a correlation id; worker requests use the
  wire request id so log lines on both sides of the IPC can be matched.
* **Cancellation.** :meth:`TaskRegistry.cancel` calls the owner's cancel hook. The task
  becomes CANCELLED when the owner confirms, or after ``cancel_grace_s`` at the latest,
  so a stuck owner can never leave the UI in a permanently "cancelling" state.
* **Timeouts.** :meth:`TaskRegistry.tick` fails tasks that outlive ``timeout_s`` and asks
  their owner to stop. A Python thread cannot be killed: a timed-out thread job is
  marked failed and its late result is dropped by the owner.
* **Duplicate prevention.** A ``dedupe_key`` that matches an active task raises
  :class:`DuplicateTaskError` (the caller decides whether to reuse the existing task).
* **Concurrency limits.** Tasks created with a ``runner`` start only when their category
  has a free slot; the rest wait in QUEUED, FIFO per category.
* **Cleanup.** Hooks added with :meth:`TaskRegistry.add_cleanup` run exactly once when the
  task reaches any terminal state.
* **History.** With a :class:`noelle.tasks.store.TaskStore`, every state change is
  persisted; :meth:`TaskRegistry.recover_interrupted` reports tasks that were active when
  the previous session ended.

Pure Python (no Qt): the desktop adapter lives in ``noelle.app.services.task_manager``.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Iterable, Mapping

from noelle import error_codes

log = logging.getLogger("noelle.tasks")


class TaskState(StrEnum):
    QUEUED = "queued"
    INITIALIZING = "initializing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


ACTIVE_STATES = frozenset({TaskState.QUEUED, TaskState.INITIALIZING, TaskState.RUNNING})
TERMINAL_STATES = frozenset({TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED, TaskState.INTERRUPTED})
_ALLOWED: Mapping[TaskState, frozenset[TaskState]] = {
    TaskState.QUEUED: frozenset({TaskState.INITIALIZING, TaskState.RUNNING, TaskState.COMPLETED,
                                 TaskState.FAILED, TaskState.CANCELLED}),
    TaskState.INITIALIZING: frozenset({TaskState.RUNNING, TaskState.COMPLETED, TaskState.FAILED,
                                       TaskState.CANCELLED}),
    TaskState.RUNNING: frozenset({TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED}),
}

# Default per-category concurrency limits for tasks started through ``runner=`` (INITIALIZING + RUNNING).
DEFAULT_LIMITS: dict[str, int] = {
    "inference": 8,
    "vision": 4,
    "embedding": 8,
    "stt": 4,
    "tts": 4,
    "image": 2,
    "rag": 8,
    "evaluation": 2,
    "quantization": 1,
    "training": 1,
    "download": 2,
    "network": 6,
    "background": 16,
}


class DuplicateTaskError(RuntimeError):
    """Raised by :meth:`TaskRegistry.create` when ``dedupe_key`` matches an active task."""

    code = "DUPLICATE_TASK"

    def __init__(self, existing: TaskRecord) -> None:
        super().__init__(f"'{existing.title or existing.kind}' is already running.")
        self.existing = existing


@dataclass
class TaskRecord:
    id: str
    kind: str
    title: str = ""
    category: str = "background"
    state: TaskState = TaskState.QUEUED
    correlation_id: str = ""
    dedupe_key: str | None = None
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    updated_at: float = 0.0
    progress: float | None = None  # 0..1 when known
    message: str = ""
    error: dict[str, Any] | None = None  # {"code", "noelle_code", "message", "hint"}
    timeout_s: float | None = None
    cancel_requested: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    @property
    def duration_s(self) -> float | None:
        if self.started_at is None:
            return None
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(end - self.started_at, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "kind": self.kind, "title": self.title, "category": self.category,
            "state": str(self.state), "correlation_id": self.correlation_id, "dedupe_key": self.dedupe_key,
            "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at,
            "updated_at": self.updated_at, "progress": self.progress, "message": self.message,
            "error": dict(self.error) if self.error else None, "timeout_s": self.timeout_s,
            "cancel_requested": self.cancel_requested, "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskRecord:
        try:
            state = TaskState(str(data.get("state") or "queued"))
        except ValueError:
            state = TaskState.FAILED
        error = data.get("error")
        metadata = data.get("metadata")
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex), kind=str(data.get("kind") or "task"),
            title=str(data.get("title") or ""), category=str(data.get("category") or "background"),
            state=state, correlation_id=str(data.get("correlation_id") or ""),
            dedupe_key=data.get("dedupe_key") or None, created_at=float(data.get("created_at") or 0.0),
            started_at=_opt_float(data.get("started_at")), finished_at=_opt_float(data.get("finished_at")),
            updated_at=float(data.get("updated_at") or 0.0), progress=_opt_float(data.get("progress")),
            message=str(data.get("message") or ""), error=dict(error) if isinstance(error, Mapping) else None,
            timeout_s=_opt_float(data.get("timeout_s")), cancel_requested=bool(data.get("cancel_requested")),
            metadata=dict(metadata) if isinstance(metadata, Mapping) else {},
        )

    def copy(self) -> TaskRecord:
        return TaskRecord.from_dict(self.to_dict())


def _opt_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class _Hooks:
    on_cancel: Callable[[TaskRecord], None] | None = None
    runner: Callable[[TaskRecord], None] | None = None
    cleanups: list[Callable[[TaskRecord], None]] = field(default_factory=list)
    cancel_deadline: float | None = None
    last_saved: float = 0.0


Listener = Callable[[TaskRecord], None]


class TaskRegistry:
    """Thread-safe registry of task records. Listeners receive copies, outside the lock."""

    def __init__(self, store: Any = None, *, clock: Callable[[], float] = time.time,
                 limits: Mapping[str, int] | None = None, history_limit: int = 300,
                 cancel_grace_s: float = 10.0, progress_save_interval_s: float = 2.0) -> None:
        self._store = store
        self._clock = clock
        self._lock = threading.RLock()
        self._tasks: dict[str, TaskRecord] = {}
        self._hooks: dict[str, _Hooks] = {}
        self._queues: dict[str, deque[str]] = {}
        self._finished_order: deque[str] = deque()
        self._ephemeral: set[str] = set()  # tracked in memory only (not written to the history)
        self._listeners: list[Listener] = []
        self._limits = dict(DEFAULT_LIMITS)
        if limits:
            self.set_limits(limits)
        self.history_limit = max(int(history_limit), 10)
        self.cancel_grace_s = float(cancel_grace_s)
        self.progress_save_interval_s = float(progress_save_interval_s)

    # ------------------------------------------------------------------ configuration
    def set_limits(self, limits: Mapping[str, Any]) -> None:
        with self._lock:
            for category, value in limits.items():
                try:
                    number = int(value)
                except (TypeError, ValueError):
                    continue
                self._limits[str(category)] = max(number, 1)
        self._drain_all()

    def limit(self, category: str) -> int | None:
        return self._limits.get(category)

    def add_listener(self, listener: Listener) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(listener)

        def remove() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return remove

    # ------------------------------------------------------------------ queries
    def get(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            record = self._tasks.get(task_id)
            return record.copy() if record else None

    def active(self, category: str | None = None) -> list[TaskRecord]:
        with self._lock:
            return [r.copy() for r in self._tasks.values()
                    if r.active and (category is None or r.category == category)]

    def recent(self, limit: int = 100) -> list[TaskRecord]:
        """Finished tasks, newest first."""
        with self._lock:
            ids = list(self._finished_order)[-limit:]
            return [self._tasks[i].copy() for i in reversed(ids) if i in self._tasks]

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            records = sorted(self._tasks.values(), key=lambda r: r.created_at, reverse=True)
            return [r.to_dict() for r in records]

    def find_active(self, dedupe_key: str) -> TaskRecord | None:
        with self._lock:
            for record in self._tasks.values():
                if record.active and record.dedupe_key == dedupe_key:
                    return record.copy()
        return None

    def running_count(self, category: str) -> int:
        with self._lock:
            return sum(1 for r in self._tasks.values() if r.category == category
                       and r.state in (TaskState.INITIALIZING, TaskState.RUNNING) and self._is_scheduled(r.id))

    def has_capacity(self, category: str) -> bool:
        limit = self._limits.get(category)
        return limit is None or self.running_count(category) < limit

    # ------------------------------------------------------------------ creation
    def create(self, kind: str, title: str = "", *, category: str = "background", dedupe_key: str | None = None,
               correlation_id: str | None = None, timeout_s: float | None = None,
               metadata: Mapping[str, Any] | None = None, on_cancel: Callable[[TaskRecord], None] | None = None,
               runner: Callable[[TaskRecord], None] | None = None, task_id: str | None = None,
               state: TaskState = TaskState.QUEUED, persist: bool = True) -> TaskRecord:
        """Register a task.

        Without ``runner`` the owner drives the state with the ``mark_*`` methods.
        With ``runner`` the registry calls ``runner(record)`` (after moving the task to
        INITIALIZING) as soon as the category has a free slot; until then it stays QUEUED.
        ``persist=False`` keeps the task out of the on-disk history (short UI chores).
        """
        now = self._clock()
        with self._lock:
            if dedupe_key:
                for existing in self._tasks.values():
                    if existing.active and existing.dedupe_key == dedupe_key:
                        raise DuplicateTaskError(existing.copy())
            tid = task_id or uuid.uuid4().hex
            if tid in self._tasks and self._tasks[tid].active:
                raise DuplicateTaskError(self._tasks[tid].copy())
            record = TaskRecord(id=tid, kind=kind, title=title or kind, category=category,
                                state=state if state in ACTIVE_STATES else TaskState.QUEUED,
                                correlation_id=correlation_id or tid, dedupe_key=dedupe_key, created_at=now,
                                updated_at=now, timeout_s=timeout_s if timeout_s and timeout_s > 0 else None,
                                metadata=dict(metadata or {}))
            if record.state in (TaskState.INITIALIZING, TaskState.RUNNING):
                record.started_at = now
            self._tasks[tid] = record
            self._hooks[tid] = _Hooks(on_cancel=on_cancel, runner=runner)
            if not persist:
                self._ephemeral.add(tid)
            if runner is not None:
                self._queues.setdefault(category, deque()).append(tid)
            snapshot = record.copy()
        log.debug("task %s created: %s (%s, %s)", tid, kind, category, snapshot.state)
        self._persist(snapshot, force=True)
        self._notify(snapshot)
        if runner is not None:
            self._drain(category)
        return snapshot

    # ------------------------------------------------------------------ owner transitions
    def mark_initializing(self, task_id: str, message: str | None = None) -> bool:
        return self._transition(task_id, TaskState.INITIALIZING, message=message)

    def mark_running(self, task_id: str, message: str | None = None) -> bool:
        return self._transition(task_id, TaskState.RUNNING, message=message)

    def complete(self, task_id: str, message: str | None = None,
                 metadata: Mapping[str, Any] | None = None) -> bool:
        return self._transition(task_id, TaskState.COMPLETED, message=message, progress=1.0, metadata=metadata)

    def fail(self, task_id: str, code: str | None, message: str, hint: str | None = None, *,
             source: str = "worker", **extra: Any) -> bool:
        error = {"code": str(code or "RUNTIME_ERROR"), "message": message, "hint": hint, **extra}
        error_codes.annotate(error, source=source)
        if error["noelle_code"] == "NOELLE-TASK-004":  # the owner reports a cancellation as an error
            return self._transition(task_id, TaskState.CANCELLED, message=message, error=error)
        return self._transition(task_id, TaskState.FAILED, message=message, error=error)

    def mark_cancelled(self, task_id: str, message: str = "Cancelled.") -> bool:
        error = error_codes.annotate({"code": "CANCELLED", "message": message, "hint": None})
        return self._transition(task_id, TaskState.CANCELLED, message=message, error=error)

    def update(self, task_id: str, *, progress: float | None = None, message: str | None = None,
               metadata: Mapping[str, Any] | None = None) -> bool:
        """Progress / activity update. Moves QUEUED/INITIALIZING tasks to RUNNING."""
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.terminal:
                return False
            now = self._clock()
            if record.state != TaskState.RUNNING:
                record.state = TaskState.RUNNING
                record.started_at = record.started_at or now
            if progress is not None:
                record.progress = min(max(float(progress), 0.0), 1.0)
            if message is not None:
                record.message = message
            if metadata:
                record.metadata.update(metadata)
            record.updated_at = now
            snapshot = record.copy()
            hooks = self._hooks.get(task_id)
            force = hooks is None or now - hooks.last_saved >= self.progress_save_interval_s
        self._persist(snapshot, force=force)
        self._notify(snapshot)
        return True

    def add_cleanup(self, task_id: str, cleanup: Callable[[TaskRecord], None]) -> None:
        """Run ``cleanup(record)`` once when the task ends (immediately if it already has)."""
        with self._lock:
            record = self._tasks.get(task_id)
            hooks = self._hooks.get(task_id)
            if record is not None and not record.terminal and hooks is not None:
                hooks.cleanups.append(cleanup)
                return
            snapshot = record.copy() if record else None
        if snapshot is not None:
            _safe_call(cleanup, snapshot, "cleanup")

    def set_cancel_hook(self, task_id: str, on_cancel: Callable[[TaskRecord], None] | None) -> None:
        with self._lock:
            hooks = self._hooks.get(task_id)
            if hooks is not None:
                hooks.on_cancel = on_cancel

    # ------------------------------------------------------------------ cancellation / timeouts
    def cancel(self, task_id: str, reason: str = "Cancelled by the user.") -> bool:
        """Request cancellation. Returns False when the task is unknown or already finished."""
        with self._lock:
            record = self._tasks.get(task_id)
            hooks = self._hooks.get(task_id)
            if record is None or record.terminal:
                return False
            queue = self._queues.get(record.category)
            waiting = record.state == TaskState.QUEUED and queue is not None and task_id in queue
            if waiting:
                queue.remove(task_id)  # never started: nothing to stop
            callback = None if waiting else (hooks.on_cancel if hooks else None)
            if record.cancel_requested and callback is not None:
                return True  # already asked; the grace deadline still applies
            record.cancel_requested = True
            record.updated_at = self._clock()
            if callback is not None and hooks is not None:
                hooks.cancel_deadline = self._clock() + self.cancel_grace_s
            snapshot = record.copy()
        log.info("task %s cancellation requested: %s", task_id, reason)
        if callback is None:
            self.mark_cancelled(task_id, reason)
            return True
        self._notify(snapshot)
        _safe_call(callback, snapshot, "cancel hook")
        return True

    def tick(self, now: float | None = None) -> list[str]:
        """Enforce timeouts and cancellation grace periods; returns the ids it ended."""
        now = self._clock() if now is None else now
        timed_out: list[tuple[str, Callable[[TaskRecord], None] | None, float]] = []
        overdue_cancel: list[str] = []
        with self._lock:
            for tid, record in self._tasks.items():
                if record.terminal:
                    continue
                hooks = self._hooks.get(tid)
                if record.cancel_requested and hooks is not None and hooks.cancel_deadline is not None \
                        and now >= hooks.cancel_deadline:
                    overdue_cancel.append(tid)
                    continue
                if record.timeout_s and record.state != TaskState.QUEUED:
                    started = record.started_at or record.created_at
                    if now - started > record.timeout_s:
                        timed_out.append((tid, hooks.on_cancel if hooks else None, record.timeout_s))
        ended: list[str] = []
        for tid in overdue_cancel:
            if self.mark_cancelled(tid, "Cancelled (the operation did not confirm in time)."):
                log.warning("task %s did not confirm cancellation within %.0fs; marked cancelled",
                            tid, self.cancel_grace_s)
                ended.append(tid)
        for tid, callback, limit in timed_out:
            if self.fail(tid, "TASK_TIMEOUT", f"Timed out after {limit:g} s.",
                         hint=error_codes.lookup("NOELLE-TASK-003").hint, source="workflow"):
                log.warning("task %s timed out after %.0fs", tid, limit)
                record = self.get(tid)
                if callback is not None and record is not None:
                    _safe_call(callback, record, "cancel hook")
                ended.append(tid)
        return ended

    # ------------------------------------------------------------------ recovery
    def recover_interrupted(self) -> list[TaskRecord]:
        """Mark tasks left active by a previous session as INTERRUPTED and load recent history."""
        if self._store is None:
            return []
        try:
            interrupted = self._store.interrupt_active(self._clock())
            history = self._store.load_recent(min(self.history_limit, 200))
        except Exception as exc:  # noqa: BLE001 - history is a convenience; never block start-up
            log.warning("could not read the task history: %s", exc)
            return []
        with self._lock:
            for record in reversed(history):
                if record.id not in self._tasks and record.terminal:
                    self._tasks[record.id] = record
                    self._finished_order.append(record.id)
            self._prune()
        for record in interrupted:
            log.warning("task %s (%s) was interrupted by the previous shutdown", record.id, record.kind)
            self._notify(record.copy())
        return interrupted

    def flush(self, timeout: float = 5.0) -> None:
        if self._store is not None and hasattr(self._store, "flush"):
            self._store.flush(timeout)

    def close(self) -> None:
        if self._store is not None and hasattr(self._store, "close"):
            self._store.close()

    # ------------------------------------------------------------------ internals
    def _transition(self, task_id: str, state: TaskState, *, message: str | None = None,
                    progress: float | None = None, error: dict[str, Any] | None = None,
                    metadata: Mapping[str, Any] | None = None) -> bool:
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                return False
            if state == record.state and state in (TaskState.INITIALIZING, TaskState.RUNNING):
                if message is not None:
                    record.message = message
                return True
            if state not in _ALLOWED.get(record.state, frozenset()):
                log.debug("ignored %s -> %s for task %s", record.state, state, task_id)
                return False
            now = self._clock()
            record.state = state
            record.updated_at = now
            if state in (TaskState.INITIALIZING, TaskState.RUNNING) and record.started_at is None:
                record.started_at = now
            if message is not None:
                record.message = message
            if progress is not None:
                record.progress = progress
            if error is not None:
                record.error = error
            if metadata:
                record.metadata.update(metadata)
            cleanups: list[Callable[[TaskRecord], None]] = []
            if state in TERMINAL_STATES:
                record.finished_at = now
                if record.started_at is None:
                    record.started_at = now
                hooks = self._hooks.pop(task_id, None)
                if hooks is not None:
                    cleanups = hooks.cleanups
                queue = self._queues.get(record.category)
                if queue is not None and task_id in queue:
                    queue.remove(task_id)
                self._finished_order.append(task_id)
                self._prune()
            snapshot = record.copy()
        level = logging.WARNING if state == TaskState.FAILED else logging.DEBUG
        log.log(level, "task %s %s -> %s%s", task_id, snapshot.kind, state,
                f" [{snapshot.error.get('noelle_code')}] {snapshot.error.get('message')}"
                if state == TaskState.FAILED and snapshot.error else "")
        self._persist(snapshot, force=True)
        for cleanup in cleanups:
            _safe_call(cleanup, snapshot, "cleanup")
        self._notify(snapshot)
        if state in TERMINAL_STATES:
            self._drain(snapshot.category)
        return True

    def _is_scheduled(self, task_id: str) -> bool:
        hooks = self._hooks.get(task_id)
        return hooks is not None and hooks.runner is not None

    def _drain_all(self) -> None:
        for category in list(self._queues):
            self._drain(category)

    def _drain(self, category: str) -> None:
        """Start queued runner tasks of ``category`` while it has free slots."""
        while True:
            with self._lock:
                queue = self._queues.get(category)
                if not queue or not self.has_capacity(category):
                    return
                tid = queue.popleft()
                record = self._tasks.get(tid)
                hooks = self._hooks.get(tid)
                if record is None or hooks is None or record.state != TaskState.QUEUED or hooks.runner is None:
                    continue
                runner = hooks.runner
                # Take the slot under the lock so two threads draining at once cannot over-subscribe it.
                now = self._clock()
                record.state = TaskState.INITIALIZING
                record.started_at = record.started_at or now
                record.updated_at = now
                current = record.copy()
            self._persist(current, force=True)
            self._notify(current)
            try:
                runner(current)
            except Exception as exc:  # noqa: BLE001 - a runner that raises fails its own task only
                log.exception("task %s runner raised", tid)
                code = error_codes.classify_exception(exc)
                self.fail(tid, code.code, f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__)

    def _prune(self) -> None:
        while len(self._finished_order) > self.history_limit:
            old = self._finished_order.popleft()
            record = self._tasks.get(old)
            if record is not None and record.terminal:
                self._tasks.pop(old, None)
                self._ephemeral.discard(old)

    def _persist(self, record: TaskRecord, *, force: bool) -> None:
        if self._store is None or not force or record.id in self._ephemeral:
            return
        with self._lock:
            hooks = self._hooks.get(record.id)
            if hooks is not None:
                hooks.last_saved = self._clock()
        try:
            self._store.save(record)
        except Exception as exc:  # noqa: BLE001 - history must never break the task itself
            log.warning("could not persist task %s: %s", record.id, exc)

    def _notify(self, record: TaskRecord) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            _safe_call(listener, record, "listener")


def _safe_call(fn: Callable[[TaskRecord], None], record: TaskRecord, what: str) -> None:
    try:
        fn(record)
    except Exception:  # noqa: BLE001 - one bad callback must not break the registry
        log.exception("task %s %s raised", record.id, what)


def summarize(records: Iterable[TaskRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        counts[str(record.state)] = counts.get(str(record.state), 0) + 1
    return counts
