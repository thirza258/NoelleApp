"""SQLite artifacts for batch workflow replay: runs, cases and per-node telemetry.

The database lives at ``<NOELLE_HOME>/workflow_runs.db`` (computed on each call so tests can
redirect ``NOELLE_HOME``). The schema version is SQLite's ``PRAGMA user_version``; each entry
of :data:`MIGRATIONS` upgrades the file by one version inside a transaction, so an older file is
brought forward step by step and a file written by a newer Noelle is refused instead of damaged.

Inputs and outputs of cases are stored because a replay is only reproducible with them; they are
never written to the logs.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from noelle import paths

log = logging.getLogger("noelle.workflow.store")

DB_NAME = "workflow_runs.db"
MAX_TEXT_CHARS = 200_000  # per stored JSON/text column, so a pathological output cannot bloat the file

MIGRATIONS: tuple[tuple[str, ...], ...] = (
    # version 1
    (
        """CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY,
            workflow_id TEXT NOT NULL,
            workflow_name TEXT NOT NULL,
            manifest_json TEXT,
            dataset_path TEXT,
            dataset_sha256 TEXT,
            privacy_mode TEXT,
            consent INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            started_at REAL NOT NULL,
            finished_at REAL,
            total_cases INTEGER NOT NULL DEFAULT 0,
            completed_cases INTEGER NOT NULL DEFAULT 0,
            passed_cases INTEGER NOT NULL DEFAULT 0,
            scored_cases INTEGER NOT NULL DEFAULT 0,
            error_cases INTEGER NOT NULL DEFAULT 0,
            options_json TEXT,
            summary_json TEXT,
            error TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS cases (
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            case_index INTEGER NOT NULL,
            case_id TEXT,
            status TEXT NOT NULL,
            passed INTEGER,
            score REAL,
            input_json TEXT,
            expected_json TEXT,
            output_text TEXT,
            result_json TEXT,
            latency_ms REAL NOT NULL DEFAULT 0,
            cost_usd REAL NOT NULL DEFAULT 0,
            cost_known INTEGER NOT NULL DEFAULT 1,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            energy_wh REAL NOT NULL DEFAULT 0,
            energy_source TEXT,
            attempts INTEGER NOT NULL DEFAULT 1,
            error TEXT,
            error_code TEXT,
            started_at REAL,
            finished_at REAL,
            PRIMARY KEY (run_id, case_index)
        )""",
        """CREATE TABLE IF NOT EXISTS node_telemetry (
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            case_index INTEGER NOT NULL,
            node_id TEXT NOT NULL,
            node_type TEXT,
            provider_id TEXT,
            model_id TEXT,
            is_cloud INTEGER NOT NULL DEFAULT 0,
            latency_ms REAL NOT NULL DEFAULT 0,
            cost_usd REAL NOT NULL DEFAULT 0,
            cost_known INTEGER NOT NULL DEFAULT 1,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            energy_wh REAL NOT NULL DEFAULT 0,
            power_w REAL NOT NULL DEFAULT 0,
            power_source TEXT,
            retries INTEGER NOT NULL DEFAULT 0,
            telemetry_json TEXT,
            PRIMARY KEY (run_id, case_index, node_id)
        )""",
        "CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at)",
        "CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(run_id, status)",
    ),
)
SCHEMA_VERSION = len(MIGRATIONS)


class WorkflowStoreError(RuntimeError):
    """The run database cannot be used (written by a newer Noelle, unwritable location...)."""


def default_path() -> Path:
    return paths.home() / DB_NAME


def _dumps(value: Any) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "…[truncated]"
    return text


def _loads(text: str | None) -> Any:
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


class WorkflowRunStore:
    """Thread-safe access to the batch-run database."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else default_path()
        self.recovered_path: Path | None = None
        self._lock = threading.RLock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise WorkflowStoreError(f"cannot create {self.path.parent}: {exc}") from exc
        try:
            self._open()
        except sqlite3.OperationalError as exc:  # locked, read-only, disk full: never discard a healthy file
            self.close()
            raise WorkflowStoreError(f"cannot open {self.path}: {exc}") from exc
        except sqlite3.DatabaseError as exc:  # "file is not a database", malformed image
            self.recovered_path = self._quarantine()
            log.error("The workflow run database %s was unreadable (%s); it was moved to %s.",
                      self.path, exc, self.recovered_path)
            self._open()

    # ------------------------------------------------------------ lifecycle
    def _open(self) -> None:
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._migrate()

    def _migrate(self) -> None:
        version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            self._conn.close()
            raise WorkflowStoreError(
                f"{self.path} was written by a newer Noelle (schema {version}, this build knows {SCHEMA_VERSION}).")
        for target in range(version + 1, SCHEMA_VERSION + 1):
            statements = MIGRATIONS[target - 1]
            try:
                self._conn.execute("BEGIN")
                for statement in statements:
                    self._conn.execute(statement)
                self._conn.execute(f"PRAGMA user_version = {target}")
                self._conn.execute("COMMIT")
            except sqlite3.Error:
                self._conn.execute("ROLLBACK")
                raise
            log.info("workflow run database migrated to schema %d", target)

    @property
    def schema_version(self) -> int:
        with self._lock:
            return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def _quarantine(self) -> Path:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = self.path.with_name(f"{self.path.name}.corrupt-{stamp}-{os.getpid()}")
        for suffix in ("", "-wal", "-shm"):
            source = self.path.with_name(self.path.name + suffix)
            if source.exists():
                try:
                    source.replace(target.with_name(target.name + suffix))
                except OSError as exc:
                    raise WorkflowStoreError(f"could not move the unreadable database aside: {exc}") from exc
        return target

    def close(self) -> None:
        with self._lock:
            conn = getattr(self, "_conn", None)
            if conn is None:
                return
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> WorkflowRunStore:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # --------------------------------------------------------------- writes
    def create_run(self, run_id: str, *, workflow_id: str, workflow_name: str, manifest: Any = None,
                   dataset_path: str | None = None, dataset_sha256: str | None = None,
                   privacy_mode: str | None = None, consent: bool = False, total_cases: int = 0,
                   options: Any = None, started_at: float | None = None) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO runs (id, workflow_id, workflow_name, manifest_json, dataset_path, dataset_sha256,
                                     privacy_mode, consent, status, started_at, total_cases, options_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)""",
                (run_id, workflow_id, workflow_name, _dumps(manifest), dataset_path, dataset_sha256,
                 privacy_mode, int(bool(consent)), started_at or time.time(), int(total_cases), _dumps(options)))
            self._conn.commit()

    def record_case(self, run_id: str, case: dict[str, Any], nodes: Iterable[dict[str, Any]] = ()) -> None:
        """Insert (or replace) one case and its node telemetry, and bump the run counters."""
        with self._lock:
            index = int(case["index"])
            self._conn.execute("DELETE FROM node_telemetry WHERE run_id=? AND case_index=?", (run_id, index))
            self._conn.execute(
                """INSERT OR REPLACE INTO cases (run_id, case_index, case_id, status, passed, score, input_json,
                       expected_json, output_text, result_json, latency_ms, cost_usd, cost_known, input_tokens,
                       output_tokens, energy_wh, energy_source, attempts, error, error_code, started_at, finished_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, index, case.get("case_id"), case.get("status", "ok"),
                 None if case.get("passed") is None else int(bool(case["passed"])), case.get("score"),
                 _dumps(case.get("input")), _dumps(case.get("expected")), _dumps(case.get("output_text")),
                 _dumps(case.get("result")), float(case.get("latency_ms") or 0.0), float(case.get("cost_usd") or 0.0),
                 int(case.get("cost_known", True) is not False), int(case.get("input_tokens") or 0), int(case.get("output_tokens") or 0),
                 float(case.get("energy_wh") or 0.0), case.get("energy_source") or "", int(case.get("attempts") or 1),
                 case.get("error"), case.get("error_code"), case.get("started_at"), case.get("finished_at")))
            for node in nodes:
                self._conn.execute(
                    """INSERT OR REPLACE INTO node_telemetry (run_id, case_index, node_id, node_type, provider_id,
                           model_id, is_cloud, latency_ms, cost_usd, cost_known, input_tokens, output_tokens, energy_wh,
                           power_w, power_source, retries, telemetry_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (run_id, index, node["node_id"], node.get("node_type"), node.get("provider_id"),
                     node.get("model_id"), int(bool(node.get("is_cloud"))), float(node.get("latency_ms") or 0.0),
                     float(node.get("cost_usd") or 0.0), int(node.get("cost_known", True) is not False),
                     int(node.get("input_tokens") or 0),
                     int(node.get("output_tokens") or 0), float(node.get("energy_wh") or 0.0),
                     float(node.get("power_w") or 0.0), node.get("power_source") or "",
                     int(node.get("retries") or 0), _dumps(node.get("telemetry"))))
            self._refresh_counters(run_id)
            self._conn.commit()

    def _refresh_counters(self, run_id: str) -> None:
        self._conn.execute(
            """UPDATE runs SET
                   completed_cases = (SELECT COUNT(*) FROM cases WHERE run_id = :id),
                   passed_cases = (SELECT COUNT(*) FROM cases WHERE run_id = :id AND passed = 1),
                   scored_cases = (SELECT COUNT(*) FROM cases WHERE run_id = :id AND passed IS NOT NULL),
                   error_cases = (SELECT COUNT(*) FROM cases WHERE run_id = :id AND status = 'error')
               WHERE id = :id""", {"id": run_id})

    def finish_run(self, run_id: str, status: str, summary: Any = None, error: str | None = None) -> None:
        with self._lock:
            self._conn.execute("UPDATE runs SET status=?, finished_at=?, summary_json=?, error=? WHERE id=?",
                               (status, time.time(), _dumps(summary), error, run_id))
            self._conn.commit()

    def delete_run(self, run_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM runs WHERE id=?", (run_id,))
            self._conn.commit()

    # ---------------------------------------------------------------- reads
    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return self._run_dict(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (int(limit),)).fetchall()
        return [self._run_dict(row) for row in rows]

    def cases(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM cases WHERE run_id=? ORDER BY case_index", (run_id,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            # output_text is stored verbatim (not JSON), so it must be read back as text:
            # json.loads("42") would turn an answer into an int and change its type.
            for key in ("input_json", "expected_json", "result_json"):
                item[key.removesuffix("_json")] = _loads(item.pop(key))
            item["passed"] = None if item["passed"] is None else bool(item["passed"])
            item["cost_known"] = bool(item["cost_known"])
            result.append(item)
        return result

    def node_telemetry(self, run_id: str, case_index: int | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM node_telemetry WHERE run_id=?"
        params: tuple[Any, ...] = (run_id,)
        if case_index is not None:
            sql += " AND case_index=?"
            params += (int(case_index),)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY case_index, node_id", params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["telemetry"] = _loads(item.pop("telemetry_json"))
            item["is_cloud"] = bool(item["is_cloud"])
            item["cost_known"] = bool(item["cost_known"])
            result.append(item)
        return result

    @staticmethod
    def _run_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["manifest"] = _loads(item.pop("manifest_json"))
        item["options"] = _loads(item.pop("options_json"))
        item["summary"] = _loads(item.pop("summary_json"))
        item["consent"] = bool(item["consent"])
        return item
