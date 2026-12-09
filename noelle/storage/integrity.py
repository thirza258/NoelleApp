"""Start-up integrity checks: what Noelle found (and fixed) in its own data, for the UI.

:func:`run_startup_checks` is meant for a background thread right after the main window
appears. It is read-only towards the databases (they are opened with ``mode=ro`` and never
moved: the stores themselves recover a damaged file when they open it, and their recoveries
are reported here), removes only stale temporary files and day-old leftovers, and never
raises. Each result is a :class:`Finding`.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from noelle import paths
from noelle.storage import atomic, backups, sqlite_util

log = logging.getLogger("noelle.storage")

SEVERITIES = ("info", "warning", "error")
LOW_SPACE_BYTES = 5 * 1024 ** 3
TEMP_MAX_AGE_S = 3600.0  # a temporary file this old belongs to a writer that was killed
LEFTOVER_MAX_AGE_S = 86400.0  # uploads, replaced installs and staging folders
QUICK_CHECK_MAX_BYTES = 128 * 1024 ** 2  # larger files only get the header/schema probe
TIME_BUDGET_S = 1.5  # stop running quick_check once the checks have taken this long


@dataclass
class Finding:
    code: str
    severity: str  # info | warning | error
    title: str
    detail: str = ""
    path: str | None = None
    recovered_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["noelle_code"] = None  # informational codes (CLEANUP, MIGRATED) have no error classification
        if self.code in _CLASSIFIED:
            try:
                from noelle import error_codes

                data["noelle_code"] = error_codes.classify(self.code, source="worker").code
            except Exception:  # noqa: BLE001 - the classification is a convenience
                pass
        return data


_CLASSIFIED = frozenset({"CORRUPT_RECOVERED", "SCHEMA_TOO_NEW", "STORAGE_ERROR", "DISK_FULL"})


@dataclass(frozen=True)
class _Database:
    label: str
    path: Callable[[], Path]
    schema_version: Callable[[], int]
    meta_version: bool = False  # version kept in a ``meta`` table instead of ``user_version``
    legacy_meta: bool = False  # user_version 0 + meta.schema_version: registries before the stamp


def _registry_version() -> int:
    from noelle.app.services import model_registry

    return model_registry.SCHEMA_VERSION


def _workflow_version() -> int:
    from noelle.workflow import store

    return store.SCHEMA_VERSION


def _tasks_version() -> int:
    from noelle.tasks import store

    return store.SCHEMA_VERSION


def _rag_version() -> int:
    from noelle.runtime import rag_engine

    return rag_engine.SCHEMA_VERSION


DATABASES: tuple[_Database, ...] = (
    _Database("Model registry", paths.registry_path, _registry_version, legacy_meta=True),
    _Database("Chat history", lambda: paths.home() / "chats.db", lambda: 1),
    _Database("Training history", lambda: paths.home() / "training.db", lambda: 1),
    _Database("Cost ledger", lambda: paths.home() / "cost_ledger.db", lambda: 1),
    _Database("Workflow runs", lambda: paths.home() / "workflow_runs.db", _workflow_version),
    _Database("Task history", paths.tasks_db_path, _tasks_version),
    _Database("Knowledge base", lambda: paths.vector_store_dir() / "rag.db", _rag_version, meta_version=True),
)


def run_startup_checks(settings: Any = None) -> list[Finding]:
    """Inspect Noelle's data; returns findings (never raises, read-only towards databases)."""
    started = time.monotonic()
    findings: list[Finding] = []
    for step in (_settings_findings, _recovery_findings, _database_findings, _cleanup_findings,
                 _disk_findings):
        try:
            findings.extend(step(settings, started))
        except Exception:  # noqa: BLE001 - a check that fails must not hide the others
            log.exception("start-up check %s failed", step.__name__)
    elapsed = time.monotonic() - started
    log.info("start-up integrity checks: %d finding(s) in %.2fs", len(findings), elapsed)
    return findings


# --------------------------------------------------------------------------- settings
def _settings_findings(settings: Any, _started: float) -> list[Finding]:
    if settings is None:
        try:
            from noelle.config import get_settings

            settings = get_settings()
        except Exception:  # noqa: BLE001
            return []
    problem = getattr(settings, "load_problem", None)
    if not problem:
        return []
    code = str(problem.get("code") or "STORAGE_ERROR")
    recovered = code == "CORRUPT_RECOVERED"
    return [Finding(code, "warning" if recovered else "error",
                    "Settings were reset to defaults" if recovered else "Settings could not be read",
                    str(problem.get("message") or ""), path=str(getattr(settings, "path", "") or "") or None,
                    recovered_path=str(problem.get("path")) if recovered else None)]


# --------------------------------------------------------------------------- recoveries
def _recovery_findings(_settings: Any, _started: float) -> list[Finding]:
    findings: list[Finding] = []
    reported: set[str] = set()
    home = _resolved(paths.home())
    for report in sqlite_util.recent_reports():
        if not _resolved(report.path).is_relative_to(home):
            continue  # opened under another data folder earlier in this process
        if report.recovered_path is not None:
            reported.add(str(report.recovered_path))
            findings.append(Finding(
                "CORRUPT_RECOVERED", "warning", f"{report.name} was damaged and has been reset",
                f"Noelle could not read {report.path.name} ({report.corruption}). The damaged file was moved to "
                f"{report.recovered_path} and a new, empty one was created.",
                path=str(report.path), recovered_path=str(report.recovered_path)))
        elif report.migrated:
            findings.append(Finding(
                "MIGRATED", "info", f"{report.name} was upgraded",
                f"Upgraded from schema {report.from_version} to {report.schema_version}."
                + (f" A copy of the previous version is in {report.backup_path}." if report.backup_path else ""),
                path=str(report.path)))
    for item in backups.recent_quarantined(backups.PROCESS_STARTED):
        if str(item) in reported or item.name.startswith("settings.json."):
            continue  # stores already reported (settings come from load_problem)
        source = item.name.split(".corrupt-")[0]
        findings.append(Finding("CORRUPT_RECOVERED", "warning", f"{source} was damaged and has been reset",
                                f"The damaged file was moved to {item}.", path=str(_source_path(source)),
                                recovered_path=str(item)))
    return findings


def _resolved(path: Path) -> Path:
    try:
        return Path(path).resolve()
    except OSError:
        return Path(path)


def _source_path(name: str) -> Path:
    """Where a quarantined file used to live (the databases this module knows, else the data root)."""
    for database in DATABASES:
        try:
            candidate = database.path()
        except Exception:  # noqa: BLE001
            continue
        if candidate.name == name:
            return candidate
    return paths.home() / name


# --------------------------------------------------------------------------- databases
def _database_findings(_settings: Any, started: float) -> list[Finding]:
    findings: list[Finding] = []
    for database in DATABASES:
        try:
            path = database.path()
            if not path.is_file():
                continue
            deep = time.monotonic() - started < TIME_BUDGET_S
            findings.extend(_probe(database, path, deep=deep))
        except Exception as exc:  # noqa: BLE001
            log.debug("could not check %s: %s", database.label, exc)
    return findings


def _probe(database: _Database, path: Path, *, deep: bool) -> list[Finding]:
    """Read-only look at one database: version, and ``quick_check`` when small enough."""
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error as exc:
        return [Finding("STORAGE_ERROR", "warning", f"{database.label} could not be checked", str(exc),
                        path=str(path))]
    try:
        version = _stored_version(conn, database)
        supported = int(database.schema_version())
        if version > supported:
            return [Finding("SCHEMA_TOO_NEW", "error", f"{database.label} is from a newer Noelle",
                            f"{path.name} uses schema {version}; this version understands up to {supported}. It "
                            "was left unchanged: update Noelle to use it.", path=str(path))]
        problems: list[str] = []
        if deep and _size(path) <= QUICK_CHECK_MAX_BYTES:
            problems = sqlite_util.quick_check(conn, max_errors=5)
        if problems:
            return [_damaged(database, path, "; ".join(problems[:3]))]
        return []
    except sqlite3.Error as exc:
        if sqlite_util.is_corruption(exc):
            return [_damaged(database, path, str(exc))]
        return [Finding("STORAGE_ERROR", "warning", f"{database.label} could not be checked", str(exc),
                        path=str(path))]
    finally:
        conn.close()


def _stored_version(conn: sqlite3.Connection, database: _Database) -> int:
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    conn.execute("SELECT count(*) FROM sqlite_master").fetchone()  # a damaged schema fails here
    if not (database.meta_version or (database.legacy_meta and version == 0)):
        return version
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    except sqlite3.OperationalError:  # no meta table (yet)
        row = None
    if row is None:
        return 0 if database.meta_version else version
    try:
        return int(row[0])
    except (TypeError, ValueError):
        return 0


def _damaged(database: _Database, path: Path, detail: str) -> Finding:
    return Finding("STORAGE_ERROR", "error", f"{database.label} is damaged",
                   f"{path.name} failed its integrity check ({detail}). Noelle will move it to "
                   f"{paths.backups_dir()} and start a new one the next time it opens it; restart Noelle to do "
                   "that now.", path=str(path))


# --------------------------------------------------------------------------- cleanup
def _cleanup_findings(_settings: Any, _started: float) -> list[Finding]:
    removed: list[Path] = []
    folders = [paths.home(), paths.runtime_dir(), paths.projects_dir(), paths.models_dir(), paths.exports_dir(),
               paths.vector_store_dir()]
    folders += _children(paths.projects_dir() / "training", nested=("datasets", "logs"))
    folders += _children(paths.environments_dir())
    folders += _children(paths.projects_dir() / "labs")
    folders += _children(paths.projects_dir() / "labs" / "tts_ab")  # A/B listening sessions
    try:
        from noelle.runtime.llama_tools import install_root

        tools = install_root()
    except Exception:  # noqa: BLE001
        tools = paths.home() / "tools" / "llama.cpp"
    folders.append(tools)
    removed += atomic.sweep_temp_files(folders, older_than_s=TEMP_MAX_AGE_S)
    cutoff = time.time() - LEFTOVER_MAX_AGE_S
    removed += _remove_old(paths.projects_dir() / "uploads", ("transcribe-*",), cutoff)
    removed += _remove_old(paths.models_dir(), (".*.old-*",), cutoff)  # quantization output replaced mid-way
    removed += _remove_old(tools, (".staging-*", ".old-*"), cutoff)  # interrupted llama.cpp install / swap
    if not removed:
        return []
    names = ", ".join(item.name for item in removed[:5]) + (" …" if len(removed) > 5 else "")
    return [Finding("CLEANUP", "info", f"Removed {len(removed)} leftover temporary item(s)",
                    f"Left behind by an interrupted write or install: {names}")]


def _children(folder: Path, nested: Iterable[str] = ()) -> list[Path]:
    try:
        entries = [item for item in folder.iterdir() if item.is_dir() and not item.is_symlink()]
    except OSError:
        return []
    found = list(entries)
    for entry in entries:
        found += [entry / name for name in nested]
    return found


def _remove_old(folder: Path, patterns: Iterable[str], cutoff: float) -> list[Path]:
    removed: list[Path] = []
    if not folder.is_dir():
        return removed
    for pattern in patterns:
        for item in folder.glob(pattern):
            try:
                if item.is_symlink() or item.lstat().st_mtime >= cutoff:
                    continue
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
                removed.append(item)
            except OSError as exc:
                log.debug("could not remove leftover %s: %s", item, exc)
    return removed


# --------------------------------------------------------------------------- disk space
def _disk_findings(settings: Any, _started: float) -> list[Finding]:
    targets: dict[str, Path] = {"Noelle data folder": paths.home()}
    hf_home = None
    try:
        if settings is None:
            from noelle.config import get_settings

            settings = get_settings()
        hf_home = settings.get("storage.hf_home")
    except Exception:  # noqa: BLE001
        pass
    targets["Hugging Face model cache"] = paths.hf_hub_cache(str(hf_home) if hf_home else None)
    findings: list[Finding] = []
    seen: set[int] = set()
    for label, folder in targets.items():
        probe = _existing(folder)
        if probe is None:
            continue
        try:
            device = probe.stat().st_dev
            usage = shutil.disk_usage(probe)
        except OSError:
            continue
        if device in seen:
            continue
        seen.add(device)
        if usage.free < LOW_SPACE_BYTES:
            findings.append(Finding(
                "DISK_FULL", "error" if usage.free < LOW_SPACE_BYTES // 5 else "warning", "Low disk space",
                f"Only {usage.free / 1e9:.1f} GB is free for the {label.lower()} ({folder}). Downloads, training "
                "and saving may fail; free some space or move the folder in Settings.", path=str(folder)))
    return findings


def _existing(folder: Path) -> Path | None:
    probe = folder
    while not probe.exists():
        if probe.parent == probe:
            return None
        probe = probe.parent
    return probe


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0
