"""SQLite task history (``~/.noelle/tasks.db``).

Writes go through one background thread so the GUI thread never waits on the disk;
:meth:`TaskStore.flush` waits for them (tests, shutdown). The history is a diagnostic
convenience: every failure here is logged and swallowed, and a damaged database is
moved to ``backups/`` and recreated instead of stopping the application.
"""

from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from noelle import paths
from noelle.tasks.core import ACTIVE_STATES, TaskRecord, TaskState

log = logging.getLogger("noelle.tasks")

SCHEMA_VERSION = 1
MAX_ROWS = 5000
MAX_AGE_S = 30 * 24 * 3600

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'background',
    state TEXT NOT NULL,
    correlation_id TEXT NOT NULL DEFAULT '',
    dedupe_key TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    updated_at REAL NOT NULL,
    progress REAL,
    message TEXT NOT NULL DEFAULT '',
    error_json TEXT,
    timeout_s REAL,
    metadata_json TEXT
);
CREATE INDEX IF NOT EXISTS tasks_state ON tasks(state);
CREATE INDEX IF NOT EXISTS tasks_created ON tasks(created_at);
"""

_STOP = object()


class SchemaTooNew(RuntimeError):
    code = "SCHEMA_TOO_NEW"


class TaskStore:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else paths.tasks_db_path()
        self._lock = threading.Lock()
        self.recovered_path: Path | None = None
        self._conn = self._open()
        self._queue: queue.Queue[Any] = queue.Queue()
        self._writer = threading.Thread(target=self._write_loop, name="noelle-task-store", daemon=True)
        self._writer.start()

    # ------------------------------------------------------------------ public API
    def save(self, record: TaskRecord) -> None:
        self._queue.put(record.copy())

    def flush(self, timeout: float = 5.0) -> bool:
        done = threading.Event()
        self._queue.put(done)
        return done.wait(timeout)

    def close(self) -> None:
        self._queue.put(_STOP)
        self._writer.join(5.0)
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def load_recent(self, limit: int = 200) -> list[TaskRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (int(limit),)).fetchall()
        return [_row_to_record(row) for row in rows]

    def interrupt_active(self, now: float | None = None) -> list[TaskRecord]:
        """Mark tasks a previous session left active as INTERRUPTED; returns them."""
        self.flush()
        now = time.time() if now is None else now
        active = tuple(str(s) for s in ACTIVE_STATES)
        marks = ",".join("?" * len(active))
        with self._lock:
            rows = self._conn.execute(f"SELECT * FROM tasks WHERE state IN ({marks})", active).fetchall()
            records = [_row_to_record(row) for row in rows]
            error = {"code": "INTERRUPTED", "noelle_code": "NOELLE-TASK-002",
                     "message": "Noelle closed or crashed while this was running.", "hint": None}
            for record in records:
                record.state = TaskState.INTERRUPTED
                record.finished_at = now
                record.updated_at = now
                record.error = dict(error)
                record.message = error["message"]
            with self._conn:
                self._conn.executemany(
                    "UPDATE tasks SET state=?, finished_at=?, updated_at=?, error_json=?, message=? WHERE id=?",
                    [(str(TaskState.INTERRUPTED), now, now, json.dumps(error), error["message"], r.id)
                     for r in records])
        return records

    # ------------------------------------------------------------------ internals
    def _open(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            return self._connect()
        except SchemaTooNew:
            raise
        except sqlite3.OperationalError:
            raise  # locked / read-only / disk full: a healthy file must never be moved aside
        except sqlite3.DatabaseError as exc:
            target = _quarantine(self.path)
            self.recovered_path = target
            log.error("task history %s was damaged (%s); moved to %s and recreated", self.path, exc, target)
            return self._connect()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=10, check_same_thread=False)
        try:
            conn.row_factory = sqlite3.Row
            # Check the version before anything that writes (journal_mode=WAL rewrites the file header):
            # a database from a newer Noelle is refused and left exactly as it was.
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise SchemaTooNew(f"{self.path} was written by a newer Noelle (schema {version}).")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            with conn:
                conn.executescript(_SCHEMA)
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        except BaseException:
            conn.close()  # an open handle would stop Windows from moving a damaged file aside
            raise
        return conn

    def _write_loop(self) -> None:
        last_prune = 0.0
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            if isinstance(item, threading.Event):
                item.set()
                continue
            batch = [item]
            stop_after = False
            events: list[threading.Event] = []
            while True:  # coalesce bursts (streaming progress) into one transaction
                try:
                    extra = self._queue.get_nowait()
                except queue.Empty:
                    break
                if extra is _STOP:
                    stop_after = True
                    break
                if isinstance(extra, threading.Event):
                    events.append(extra)
                    continue
                batch.append(extra)
            latest: dict[str, TaskRecord] = {}
            for record in batch:
                latest[record.id] = record
            try:
                with self._lock, self._conn:
                    self._conn.executemany(
                        "INSERT OR REPLACE INTO tasks (id, kind, title, category, state, correlation_id, dedupe_key, "
                        "created_at, started_at, finished_at, updated_at, progress, message, error_json, timeout_s, "
                        "metadata_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        [_record_to_row(r) for r in latest.values()])
                    now = time.time()
                    if now - last_prune > 600:
                        last_prune = now
                        self._prune(now)
            except sqlite3.Error as exc:
                log.warning("could not write %d task record(s): %s", len(latest), exc)
            for event in events:
                event.set()
            if stop_after:
                return

    def _prune(self, now: float) -> None:
        terminal = tuple(str(s) for s in TaskState if s not in ACTIVE_STATES)
        marks = ",".join("?" * len(terminal))
        self._conn.execute(f"DELETE FROM tasks WHERE state IN ({marks}) AND created_at < ?",
                           (*terminal, now - MAX_AGE_S))
        self._conn.execute(
            f"DELETE FROM tasks WHERE state IN ({marks}) AND id NOT IN "
            "(SELECT id FROM tasks ORDER BY created_at DESC LIMIT ?)", (*terminal, MAX_ROWS))


def _quarantine(path: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backups = paths.backups_dir()
    backups.mkdir(parents=True, exist_ok=True)
    target = backups / f"{path.name}.corrupt-{stamp}"
    for suffix in ("", "-wal", "-shm"):
        source = Path(f"{path}{suffix}")
        if source.exists():
            try:
                source.replace(Path(f"{target}{suffix}"))
            except OSError:
                source.unlink(missing_ok=True)
    return target


def _record_to_row(record: TaskRecord) -> tuple[Any, ...]:
    return (record.id, record.kind, record.title, record.category, str(record.state), record.correlation_id,
            record.dedupe_key, record.created_at, record.started_at, record.finished_at, record.updated_at,
            record.progress, record.message[:2000], json.dumps(record.error, default=str) if record.error else None,
            record.timeout_s, json.dumps(record.metadata, default=str) if record.metadata else None)


def _row_to_record(row: sqlite3.Row) -> TaskRecord:
    data = dict(row)
    for key, target in (("error_json", "error"), ("metadata_json", "metadata")):
        raw = data.pop(key, None)
        try:
            data[target] = json.loads(raw) if raw else None
        except ValueError:
            data[target] = None
    return TaskRecord.from_dict(data)
