"""Timestamped copies of user data in ``~/.noelle/backups``.

Two kinds of files live there:

* routine backups (``<name>.<reason>-<stamp>``), taken before a schema migration or before a
  file is replaced; :func:`prune` keeps the newest :data:`KEEP_PER_SOURCE` per source file and
  trims the oldest ones when the folder grows past :data:`MAX_TOTAL_BYTES`;
* damaged files set aside at start-up (``<name>.corrupt-<stamp>``). They are the only copy of
  whatever could still be rescued from them, so retention never deletes them.

Nothing here raises into the caller unless it passes ``raise_errors=True``: a backup that
cannot be taken is logged and reported as ``None``.
"""

from __future__ import annotations

import logging
import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Iterable

from noelle import paths

log = logging.getLogger("noelle.storage")

PROCESS_STARTED = time.time()  # imported early (settings): files quarantined after this belong to this run
KEEP_PER_SOURCE = 5
MAX_TOTAL_BYTES = 2 * 1024 ** 3  # routine backups only; quarantined (corrupt) files are never pruned
CORRUPT_REASON = "corrupt"
_SIDECARS = ("-wal", "-shm", "-journal")
_NAME_RE = re.compile(r"^(?P<source>.+?)\.(?P<reason>[a-z0-9_]+)-(?P<stamp>\d{8}-\d{6})(?:-(?P<n>\d+))?$")


def backups_dir() -> Path:
    folder = paths.backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _slug(reason: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", (reason or "backup").lower()).strip("_")
    return cleaned or "backup"


def unique_target(name: str, reason: str, folder: Path | None = None) -> Path:
    """``<folder>/<name>.<reason>-<YYYYmmdd-HHMMSS>`` with a numeric suffix when taken."""
    folder = folder or backups_dir()
    base = f"{name}.{_slug(reason)}-{time.strftime('%Y%m%d-%H%M%S')}"
    # Counters only grow within a second, even after retention deleted a lower one, so the
    # name always sorts as the newest copy.
    counter = 0
    pattern = re.compile(re.escape(base) + r"(?:-(\d+))?(?:" + "|".join(map(re.escape, _SIDECARS)) + r")?$")
    try:
        for item in folder.iterdir():
            match = pattern.match(item.name)
            if match:
                counter = max(counter, int(match.group(1) or 1))
    except OSError:
        pass
    target = folder / (base if counter == 0 else f"{base}-{counter + 1}")
    while target.exists():  # a writer in another process got there first
        counter += 1
        target = folder / f"{base}-{counter + 1}"
    return target


def backup_file(path: Path | str, reason: str, *, raise_errors: bool = False,
                keep: int = KEEP_PER_SOURCE) -> Path | None:
    """Copy ``path`` (contents and timestamps) into the backups folder; returns the copy."""
    source = Path(path)
    try:
        target = unique_target(source.name, reason)
        shutil.copy2(source, target)
    except OSError as exc:
        log.warning("could not back up %s (%s): %s", source, reason, exc)
        if raise_errors:
            raise
        return None
    log.info("backed up %s to %s (%s)", source, target, reason)
    _prune_quietly(source.name, keep=keep, protect=target)
    return target


def backup_sqlite(path_or_conn: Path | str | sqlite3.Connection, reason: str, *, name: str | None = None,
                  raise_errors: bool = False, keep: int = KEEP_PER_SOURCE) -> Path | None:
    """Consistent copy of a SQLite database through the backup API (safe while it is open in WAL mode).

    Pass an open connection, or a path (opened read-only for the copy). ``name`` names the
    copy when a connection is given; it defaults to the connection's main database file name.
    """
    source_conn: sqlite3.Connection | None = None
    own = False
    target: Path | None = None
    try:
        if isinstance(path_or_conn, sqlite3.Connection):
            source_conn = path_or_conn
            if name is None:
                row = source_conn.execute("PRAGMA database_list").fetchone()
                name = Path(str(row[2])).name if row and row[2] else "database.db"
        else:
            source_path = Path(path_or_conn)
            name = name or source_path.name
            if not source_path.is_file():
                raise FileNotFoundError(f"no database at {source_path}")
            source_conn = sqlite3.connect(f"{source_path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
            own = True
        target = unique_target(str(name), reason)
        destination = sqlite3.connect(str(target))
        try:
            source_conn.backup(destination)
        finally:
            destination.close()
    except (OSError, sqlite3.Error) as exc:
        if target is not None:
            for tail in ("", *_SIDECARS):
                Path(f"{target}{tail}").unlink(missing_ok=True)
        log.warning("could not back up database %s (%s): %s", name or path_or_conn, reason, exc)
        if raise_errors:
            raise
        return None
    finally:
        if own and source_conn is not None:
            source_conn.close()
    log.info("backed up database %s to %s (%s)", name, target, reason)
    _prune_quietly(str(name), keep=keep, protect=target)
    return target


def quarantine(path: Path | str, *, sidecars: Iterable[str] = ("-wal", "-shm")) -> Path:
    """Move a damaged file (and its SQLite sidecars) into the backups folder; returns the new path.

    Raises :class:`OSError` when the main file cannot be moved: the caller must then leave it
    where it is instead of recreating it on top of the user's data.
    """
    source = Path(path)
    target = unique_target(source.name, CORRUPT_REASON)
    _move(source, target)
    for tail in sidecars:
        extra = Path(f"{source}{tail}")
        if extra.exists():
            try:
                _move(extra, Path(f"{target}{tail}"))
            except OSError as exc:
                # A stale WAL next to a recreated database would be replayed into it: never keep it.
                log.warning("could not move %s aside (%s); removing it", extra, exc)
                extra.unlink(missing_ok=True)
    log.error("moved damaged file %s to %s", source, target)
    return target


def _move(source: Path, target: Path) -> None:
    try:
        source.replace(target)
    except OSError:
        shutil.move(str(source), str(target))  # another volume (EXDEV): copy, then delete


def list_backups(source_name: str | None = None) -> list[Path]:
    folder = paths.backups_dir()
    if not folder.is_dir():
        return []
    found = []
    for item in folder.iterdir():
        if not item.is_file() or item.name.endswith(_SIDECARS):
            continue
        match = _NAME_RE.match(item.name)
        if match and (source_name is None or match.group("source") == source_name):
            found.append(item)
    return sorted(found, key=_age_key, reverse=True)


def recent_quarantined(since: float) -> list[Path]:
    """Damaged files set aside at or after ``since`` (epoch seconds), by any Noelle process."""
    result = []
    for item in list_backups():
        match = _NAME_RE.match(item.name)
        if match and match.group("reason") == CORRUPT_REASON and _age_key(item)[0] >= since - 1:
            result.append(item)
    return result


def prune(source_name: str | None = None, *, keep: int = KEEP_PER_SOURCE, max_total_bytes: int = MAX_TOTAL_BYTES,
          protect: Path | None = None) -> list[Path]:
    """Apply retention to routine backups; returns what was deleted. Corrupt copies are never pruned."""
    removed: list[Path] = []
    routine = [p for p in list_backups() if _reason(p) != CORRUPT_REASON]
    groups: dict[str, list[Path]] = {}
    for item in routine:
        groups.setdefault(_source(item), []).append(item)
    for source, items in groups.items():
        if source_name is not None and source != source_name:
            continue
        for stale in items[max(keep, 1):]:  # items are newest first
            if protect is None or stale != protect:
                _delete(stale, removed)
    remaining = [p for p in routine if p not in removed]
    total = sum(_size(p) for p in remaining)
    for item in sorted(remaining, key=_age_key):  # oldest first
        if total <= max_total_bytes:
            break
        if protect is not None and item == protect:
            continue
        total -= _size(item)
        _delete(item, removed)
    return removed


def _prune_quietly(source_name: str, *, keep: int, protect: Path | None) -> None:
    try:
        prune(source_name, keep=keep, protect=protect)
    except OSError as exc:  # retention is housekeeping; it never fails a backup
        log.debug("backup retention skipped: %s", exc)


def _delete(item: Path, removed: list[Path]) -> None:
    try:
        item.unlink()
        for tail in _SIDECARS:
            Path(f"{item}{tail}").unlink(missing_ok=True)
        removed.append(item)
    except OSError as exc:
        log.debug("could not delete old backup %s: %s", item, exc)


def _source(item: Path) -> str:
    match = _NAME_RE.match(item.name)
    return match.group("source") if match else item.name


def _reason(item: Path) -> str:
    match = _NAME_RE.match(item.name)
    return match.group("reason") if match else ""


def _age_key(item: Path) -> tuple[float, int]:
    """When the copy was made: the stamp in its name (a rename into backups/ keeps the source's
    old mtime, so the mtime is only a fallback), then the collision counter."""
    match = _NAME_RE.match(item.name)
    if match:
        try:
            made = time.mktime(time.strptime(match.group("stamp"), "%Y%m%d-%H%M%S"))
            return made, int(match.group("n") or 1)
        except (OverflowError, ValueError):
            pass
    return _mtime(item), 0


def _mtime(item: Path) -> float:
    try:
        return item.stat().st_mtime
    except OSError:
        return 0.0


def _size(item: Path) -> int:
    try:
        return item.stat().st_size
    except OSError:
        return 0
