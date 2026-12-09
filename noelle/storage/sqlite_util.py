"""One way to open a Noelle SQLite database safely.

:func:`open_database` gives every store the same guarantees:

* the schema version lives in ``PRAGMA user_version``; a file written by a newer Noelle is
  refused with :class:`SchemaTooNew` and left byte-for-byte unchanged (the version is read
  before anything, even the WAL switch, writes to the file);
* a copy is taken (:func:`noelle.storage.backups.backup_sqlite`) before the first migration
  step runs, and each step runs in its own ``BEGIN IMMEDIATE``/``COMMIT`` with a rollback on
  failure, so an interrupted upgrade leaves the previous version intact;
* a damaged file ("file is not a database", "database disk image is malformed") is moved into
  ``~/.noelle/backups`` with its ``-wal``/``-shm`` sidecars and recreated, and the report says
  where it went. Every other error, in particular ``OperationalError`` (locked, disk full,
  read-only), propagates: a healthy file is never moved aside.
"""

from __future__ import annotations

import itertools
import logging
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Union

from noelle.storage import backups

log = logging.getLogger("noelle.storage")

SQLITE_CORRUPT = 11
SQLITE_NOTADB = 26
_CORRUPTION_TEXT = ("file is not a database", "malformed", "database corrupt")

Migration = Union[str, Callable[[sqlite3.Connection], None]]
LegacyVersion = Union[int, Callable[[sqlite3.Connection], "int | None"], None]
_savepoints = itertools.count(1)
_reports: dict[str, "OpenReport"] = {}
_reports_lock = threading.Lock()


class SchemaTooNew(RuntimeError):
    """The database was written by a newer Noelle; it was not modified."""

    code = "SCHEMA_TOO_NEW"

    def __init__(self, path: Path | str, found: int, supported: int, name: str | None = None) -> None:
        self.path = Path(path)
        self.found = int(found)
        self.supported = int(supported)
        self.name = name or self.path.name
        super().__init__(
            f"{self.name} at {self.path} was written by a newer version of Noelle (schema {self.found}; this "
            f"version understands up to {self.supported}). It was left unchanged: update Noelle to use it.")


@dataclass
class OpenReport:
    name: str
    path: Path
    schema_version: int
    from_version: int = 0
    created: bool = False
    migrated: bool = False
    backup_path: Path | None = None
    recovered_path: Path | None = None
    corruption: str | None = None

    @property
    def recovered(self) -> bool:
        return self.recovered_path is not None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "path": str(self.path), "schema_version": self.schema_version,
                "from_version": self.from_version, "created": self.created, "migrated": self.migrated,
                "backup_path": str(self.backup_path) if self.backup_path else None,
                "recovered_path": str(self.recovered_path) if self.recovered_path else None,
                "corruption": self.corruption}


def is_corruption(exc: BaseException) -> bool:
    """True only for a damaged file (SQLITE_CORRUPT / SQLITE_NOTADB), never for locks, I/O or bugs."""
    if not isinstance(exc, sqlite3.DatabaseError) or isinstance(exc, sqlite3.OperationalError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        return (code & 0xFF) in (SQLITE_CORRUPT, SQLITE_NOTADB)
    return type(exc) is sqlite3.DatabaseError and any(text in str(exc).lower() for text in _CORRUPTION_TEXT)


def open_database(path: Path | str, *, schema_version: int, migrations: Mapping[int, Migration],
                  name: str | None = None, wal: bool = True, synchronous: str = "NORMAL",
                  foreign_keys: bool = False, timeout: float = 10.0, check_same_thread: bool = False,
                  row_factory: Any = None, legacy_version: LegacyVersion = None,
                  isolation_level: str | None = "") -> tuple[sqlite3.Connection, OpenReport]:
    """Open (creating, upgrading or recovering) a database; returns the connection and what happened.

    ``migrations`` maps a target version to the step that reaches it: an SQL script, or a
    callable taking the connection (it must not commit). ``legacy_version`` tells which version
    a file with ``user_version = 0`` but existing tables is (files written before the version was
    stamped): an int or a callable reading the old marker. ``isolation_level`` is applied to the
    returned connection (``""`` keeps sqlite3's implicit transactions, ``None`` is autocommit).
    """
    target = Path(path)
    label = name or target.name
    target.parent.mkdir(parents=True, exist_ok=True)
    options = dict(schema_version=int(schema_version), migrations=migrations, wal=wal, synchronous=synchronous,
                   foreign_keys=foreign_keys, timeout=timeout, check_same_thread=check_same_thread,
                   legacy_version=legacy_version)
    report = OpenReport(name=label, path=target, schema_version=int(schema_version))
    try:
        conn = _open(target, report, **options)
    except SchemaTooNew:
        raise
    except sqlite3.Error as exc:
        if not is_corruption(exc):
            raise
        try:
            recovered = backups.quarantine(target)
        except OSError as move_error:
            raise sqlite3.OperationalError(
                f"{label} at {target} is damaged ({exc}) and could not be moved aside ({move_error}); "
                "it was left in place") from exc
        log.error("%s at %s was damaged (%s); moved to %s and recreated", label, target, exc, recovered)
        report = OpenReport(name=label, path=target, schema_version=int(schema_version),
                            recovered_path=recovered, corruption=str(exc))
        conn = _open(target, report, **options)
    if row_factory is not None:
        conn.row_factory = row_factory
    conn.isolation_level = isolation_level
    if report.recovered or report.migrated:
        with _reports_lock:
            _reports[str(target)] = report  # the start-up integrity report tells the user
    return conn, report


def recent_reports() -> list[OpenReport]:
    """Recoveries and upgrades performed by :func:`open_database` in this process."""
    with _reports_lock:
        return list(_reports.values())


def _open(path: Path, report: OpenReport, *, schema_version: int, migrations: Mapping[int, Migration], wal: bool,
          synchronous: str, foreign_keys: bool, timeout: float, check_same_thread: bool,
          legacy_version: LegacyVersion) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=timeout, check_same_thread=check_same_thread, isolation_level=None)
    try:
        # Read-only probes first: a refused file must stay byte-identical (the WAL switch writes).
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        tables = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        if version == 0 and tables and legacy_version is not None:
            legacy = legacy_version(conn) if callable(legacy_version) else legacy_version
            version = int(legacy or 0)
        report.from_version = version
        report.created = not tables
        if version > schema_version:
            raise SchemaTooNew(path, version, schema_version, report.name)
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"PRAGMA synchronous={synchronous}")
        if foreign_keys:
            conn.execute("PRAGMA foreign_keys=ON")
        pending = sorted(v for v in migrations if version < int(v) <= schema_version)
        if pending and tables:
            try:
                report.backup_path = backups.backup_sqlite(conn, f"pre_v{pending[-1]}", name=path.name,
                                                           raise_errors=True)
            except OSError as exc:
                raise sqlite3.OperationalError(
                    f"could not back up {report.name} before upgrading it ({exc}); it was not changed") from exc
        for step_version in pending:
            _apply(conn, int(step_version), migrations[step_version])
            log.info("%s upgraded to schema %d", report.name, step_version)
        report.migrated = bool(pending) and bool(tables)
        if int(conn.execute("PRAGMA user_version").fetchone()[0]) != schema_version:
            conn.execute(f"PRAGMA user_version = {int(schema_version)}")
        return conn
    except BaseException:
        conn.close()
        raise


def _apply(conn: sqlite3.Connection, version: int, step: Migration) -> None:
    conn.execute("BEGIN IMMEDIATE")
    try:
        # Another process may have upgraded the file while we waited for the write lock.
        if int(conn.execute("PRAGMA user_version").fetchone()[0]) >= version:
            conn.execute("ROLLBACK")
            return
        if isinstance(step, str):
            # Statement by statement: executescript() would COMMIT the open transaction first.
            for statement in split_statements(step):
                conn.execute(statement)
        else:
            step(conn)
        conn.execute(f"PRAGMA user_version = {int(version)}")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise


def split_statements(script: str) -> list[str]:
    """Split an SQL script into complete statements (``CREATE TRIGGER … END;`` stays whole)."""
    statements: list[str] = []
    buffer: list[str] = []
    for char in script:
        buffer.append(char)
        if char == ";":
            text = "".join(buffer)
            if sqlite3.complete_statement(text):  # not inside a string, comment or trigger body
                if text.strip().strip(";").strip():
                    statements.append(text.strip())
                buffer = []
    rest = "".join(buffer).strip()
    if rest.strip(";").strip():
        statements.append(rest)
    return statements


def quick_check(conn: sqlite3.Connection, max_errors: int = 20) -> list[str]:
    """``PRAGMA quick_check``: an empty list when the file is sound, else the problems found."""
    try:
        rows = conn.execute(f"PRAGMA quick_check({max(int(max_errors), 1)})").fetchall()
    except sqlite3.DatabaseError as exc:
        return [str(exc)]
    messages = [str(row[0]) for row in rows]
    return [] if messages == ["ok"] else messages


@contextmanager
def transaction(conn: sqlite3.Connection, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
    """``BEGIN IMMEDIATE`` … ``COMMIT``, rolled back on any exception (a SAVEPOINT when nested)."""
    if conn.in_transaction:
        name = f"noelle_sp_{next(_savepoints)}"
        conn.execute(f"SAVEPOINT {name}")
        try:
            yield conn
        except BaseException:
            try:
                conn.execute(f"ROLLBACK TO {name}")
                conn.execute(f"RELEASE {name}")
            except sqlite3.Error:
                pass
            raise
        else:
            conn.execute(f"RELEASE {name}")
        return
    conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
    try:
        yield conn
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    else:
        conn.execute("COMMIT")
