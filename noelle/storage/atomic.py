"""Crash-safe file writes.

``atomic_write_*`` write to a uniquely named temporary file in the target's folder,
flush and ``fsync`` it, then ``os.replace`` it over the target and (on POSIX) fsync the
folder. A crash, kill or power loss at any point leaves either the old file or the new
one, never a torn mix. Temporary files end in :data:`TMP_SUFFIX` so
:func:`sweep_temp_files` can remove the ones a killed process left behind.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger("noelle.storage")

TMP_SUFFIX = ".noelle-tmp"


def sync_directory(directory: Path | str) -> None:
    """Best-effort directory fsync so a rename survives a power loss (POSIX only)."""
    if os.name != "posix":
        return
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass  # some filesystems (network mounts) refuse directory fsync
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path | str, data: bytes, *, fsync: bool = True, mode: int | None = None) -> Path:
    """Replace ``path`` with ``data`` atomically; returns the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=TMP_SUFFIX, dir=target.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        elif target.exists():
            try:
                os.chmod(tmp, target.stat().st_mode & 0o7777)  # keep the original permissions
            except OSError:
                pass
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if fsync:
        sync_directory(target.parent)
    return target


def atomic_write_text(path: Path | str, text: str, *, encoding: str = "utf-8", fsync: bool = True,
                      mode: int | None = None) -> Path:
    return atomic_write_bytes(path, text.encode(encoding), fsync=fsync, mode=mode)


def atomic_write_json(path: Path | str, obj: Any, *, indent: int | None = 2, sort_keys: bool = False,
                      fsync: bool = True, default: Any = None, mode: int | None = None) -> Path:
    text = json.dumps(obj, indent=indent, sort_keys=sort_keys, ensure_ascii=False, default=default)
    return atomic_write_text(path, text + "\n", fsync=fsync, mode=mode)


def sweep_temp_files(directories: Iterable[Path | str], *, older_than_s: float = 3600.0,
                     recursive: bool = False, extra_patterns: Iterable[str] = ()) -> list[Path]:
    """Delete stale ``*.noelle-tmp`` files (and ``extra_patterns``) older than ``older_than_s``.

    Only files are removed, never folders. Returns what was deleted. Errors are logged
    and skipped: a sweep must never stop the application from starting.
    """
    removed: list[Path] = []
    cutoff = time.time() - max(older_than_s, 0.0)
    patterns = [f"*{TMP_SUFFIX}", *extra_patterns]
    for directory in directories:
        folder = Path(directory)
        if not folder.is_dir():
            continue
        for pattern in patterns:
            matches = folder.rglob(pattern) if recursive else folder.glob(pattern)
            for candidate in matches:
                try:
                    if candidate.is_file() and not candidate.is_symlink() and candidate.stat().st_mtime < cutoff:
                        candidate.unlink()
                        removed.append(candidate)
                except OSError as exc:
                    log.debug("could not remove stale temp file %s: %s", candidate, exc)
    if removed:
        log.info("removed %d stale temporary file(s)", len(removed))
    return removed
