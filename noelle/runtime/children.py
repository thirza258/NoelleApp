"""Registry of the worker's child processes, so none outlive it.

llama-server and isolated-environment bridges (OmniVoice) run as child processes
and can hold gigabytes of VRAM. When the worker exits normally they are stopped
by their engine's ``release()``; this module covers every other exit:

* :func:`register` writes one small JSON record per child under
  ``<runtime_dir>/children/<pid>.json`` (atomic write): the child's pid, its
  ``create_time`` (psutil), a command-line signature and the owner's pid and
  ``create_time``.
* :func:`kill_owned` stops every child the current process registered. The
  worker calls it in ``_shutdown`` and before ``os._exit``; it also runs via
  ``atexit``.
* :func:`sweep_orphans` stops recorded children whose owner process is gone
  (``kill -9``, a crash, a power loss) and removes stale records. The worker
  calls it at start-up; the desktop can call it at application start.

A pid is only ever killed when its ``create_time`` matches the record (and its
command line still matches the signature), so a pid reused by an unrelated
process is never touched.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from noelle import paths

log = logging.getLogger("noelle.children")

_CREATE_TIME_TOLERANCE_S = 0.05
_TERMINATE_GRACE_S = 3.0
_atexit_dirs: set[Path] = set()  # registries this process wrote its own children to (cleaned at exit)
_lock = threading.Lock()


def registry_dir() -> Path:
    return paths.runtime_dir() / "children"


def _record_path(pid: int, folder: Path | None = None) -> Path:
    return (folder or registry_dir()) / f"{int(pid)}.json"


def _signature(cmdline: list[str]) -> str:
    """The executable's file name: enough to tell a reused pid from the original child."""
    if not cmdline:
        return ""
    return Path(cmdline[0]).name.lower()


def _process_info(pid: int) -> tuple[float, list[str]] | None:
    try:
        proc = psutil.Process(pid)
        return proc.create_time(), proc.cmdline()
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return None
    except psutil.AccessDenied:
        try:
            return psutil.Process(pid).create_time(), []
        except psutil.Error:
            return None
    except psutil.Error:
        return None


def register(process: Any, *, kind: str, owner_pid: int | None = None) -> Path | None:
    """Record a child (a ``subprocess.Popen`` or a pid). Never raises: the child runs either way."""
    pid = getattr(process, "pid", process)
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    owner = int(owner_pid or os.getpid())
    info = _process_info(pid)
    if info is None:
        return None
    owner_info = _process_info(owner)
    create_time, cmdline = info
    record = {"pid": pid, "create_time": create_time, "signature": _signature(cmdline), "kind": str(kind),
              "owner_pid": owner, "owner_create_time": owner_info[0] if owner_info else None,
              "registered_at": time.time()}
    folder = registry_dir()
    try:
        from noelle.storage.atomic import atomic_write_json

        path = atomic_write_json(_record_path(pid, folder), record, indent=None, fsync=False)
    except OSError:
        log.warning("could not record child process %s (%s)", pid, kind, exc_info=True)
        return None
    if owner == os.getpid():
        _install_atexit(folder)
    log.info("registered %s child process %s", kind, pid)
    return path


def unregister(process: Any) -> None:
    pid = getattr(process, "pid", process)
    try:
        _record_path(int(pid)).unlink(missing_ok=True)
    except (OSError, TypeError, ValueError):
        pass


def records(folder: Path | None = None) -> list[dict[str, Any]]:
    """Every readable record; unreadable ones are removed."""
    folder = folder or registry_dir()
    if not folder.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for path in folder.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("pid"), int):
                raise ValueError("malformed record")
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            continue
        data["_path"] = str(path)
        found.append(data)
    return found


def _matches(record: dict[str, Any]) -> psutil.Process | None:
    """The live process the record describes, or None when it is gone or the pid was reused."""
    try:
        proc = psutil.Process(int(record["pid"]))
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        created = proc.create_time()
    except (psutil.Error, KeyError, TypeError, ValueError):
        return None
    expected = record.get("create_time")
    if not isinstance(expected, (int, float)) or abs(created - float(expected)) > _CREATE_TIME_TOLERANCE_S:
        return None  # same pid, different process
    signature = record.get("signature")
    if signature:
        try:
            current = _signature(proc.cmdline())
        except psutil.AccessDenied:
            current = signature  # cannot read it; create_time already matched
        except psutil.Error:
            return None
        if current and current != signature:
            return None
    return proc


def _owner_alive(record: dict[str, Any]) -> bool:
    owner = record.get("owner_pid")
    if not isinstance(owner, int) or owner <= 0:
        return False
    try:
        proc = psutil.Process(owner)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
        created = proc.create_time()
    except psutil.AccessDenied:
        return True
    except psutil.Error:
        return False
    expected = record.get("owner_create_time")
    if isinstance(expected, (int, float)) and abs(created - float(expected)) > _CREATE_TIME_TOLERANCE_S:
        return False  # the owner's pid now belongs to another process: the real owner is gone
    return True


def _kill_tree(proc: psutil.Process) -> None:
    try:
        family = proc.children(recursive=True)
    except psutil.Error:
        family = []
    for member in [proc, *family]:
        try:
            member.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs([proc, *family], timeout=_TERMINATE_GRACE_S)
    for member in alive:
        try:
            member.kill()
        except psutil.Error:
            pass
    if alive:
        psutil.wait_procs(alive, timeout=_TERMINATE_GRACE_S)


def _kill_record(record: dict[str, Any]) -> bool:
    proc = _matches(record)
    killed = False
    if proc is not None:
        log.warning("stopping %s child process %s (owner %s)", record.get("kind"), record.get("pid"),
                    record.get("owner_pid"))
        _kill_tree(proc)
        killed = True
    Path(str(record.get("_path") or _record_path(int(record["pid"])))).unlink(missing_ok=True)
    return killed


def kill_owned(owner_pid: int | None = None, *, folder: Path | None = None) -> list[int]:
    """Stop every recorded child of ``owner_pid`` (default: this process); returns the pids stopped."""
    owner = int(owner_pid or os.getpid())
    killed: list[int] = []
    with _lock:
        for record in records(folder):
            if record.get("owner_pid") != owner:
                continue
            try:
                if _kill_record(record):
                    killed.append(int(record["pid"]))
            except Exception:  # noqa: BLE001 - keep going: the other children must still be stopped
                log.warning("could not stop child process %s", record.get("pid"), exc_info=True)
    return killed


def sweep_orphans() -> list[int]:
    """Stop recorded children whose owner is gone and drop stale records; returns the pids stopped.

    Safe to call from any Noelle process at start-up: children of a live owner are left alone.
    """
    killed: list[int] = []
    with _lock:
        for record in records():
            try:
                if _owner_alive(record):
                    continue
                if _kill_record(record):
                    killed.append(int(record["pid"]))
            except Exception:  # noqa: BLE001
                log.warning("could not sweep child process %s", record.get("pid"), exc_info=True)
    if killed:
        log.warning("stopped %d orphaned child process(es): %s", len(killed), killed)
    return killed


def _install_atexit(folder: Path) -> None:
    with _lock:
        first = not _atexit_dirs
        _atexit_dirs.add(folder)
    if first:
        atexit.register(_kill_owned_at_exit)


def _kill_owned_at_exit() -> None:
    # The registry folders recorded at registration time: NOELLE_HOME may differ (or be gone) by now.
    for folder in list(_atexit_dirs):
        try:
            kill_owned(folder=folder)
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass
