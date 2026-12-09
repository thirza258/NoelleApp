"""Central logging configuration for the desktop shell, workers, server and CLI tools.

Every process writes a capped, rotating log file under ``~/.noelle/logs`` (override the data
root with ``NOELLE_HOME``). Dedicated files keep support requests and long sessions readable:

``app.log``            desktop overview (INFO+)
``app.jsonl``          the same records as JSON lines (``worker.jsonl``/``server.jsonl`` for those processes)
``errors.log``         every desktop ERROR/CRITICAL record
``crash.log``          native crash dumps (faulthandler) and UI stall stacks of the desktop process
``ipc.log``            worker supervision, readiness, crashes, request refusals
``downloads.log``      desktop download manager decisions
``download-child.log`` per-file download child (checksums, retries)
``credentials.log``    OS credential-store operations (never the token itself)
``hub.log``            Hugging Face Hub metadata requests (never prompts)
``storage.log``        registry / cache / relocation operations
``models.log``         worker model load/unload/eviction
``worker.log``         inference worker process
``server.log``         OpenAI-compatible API server
``server-access.log``  API access log (written by the server itself)
``mcp.log``            MCP stdio server
``web.log`` / ``rag.log`` / ``quantize.log``  worker subsystems
``tasks.log``          UI background-task failures
``ui.log``             UI/notebook warnings and Qt framework messages
``settings.log``       settings reload/save problems
``debug.log``          opt-in verbose copy of the desktop log (``NOELLE_LOG_DEBUG=1``)

All file handlers use formatters that redact credential-shaped strings before they reach disk.
Records carry the current correlation id / task id (see :func:`correlation`), and the JSON
files carry them as fields. Logging must never break the application: if a file cannot be
opened, that handler is skipped. See ``docs/LOGGING.md``.
"""

from __future__ import annotations

import contextlib
import contextvars
import faulthandler
import json
import logging
import logging.handlers
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from noelle import __version__, paths
from noelle.runtime.errors import redact_secrets

FORMAT = "%(asctime)s %(levelname)-8s %(name)s [pid %(process)d %(threadName)s] %(message)s"
APP_MAX_BYTES = 2_000_000
APP_BACKUPS = 3
COMPONENT_MAX_BYTES = 1_000_000
COMPONENT_BACKUPS = 2
RETENTION_DAYS = 14
CRASH_LOG = "crash.log"
CRASH_LOG_MAX_BYTES = 1_000_000
RECENT_ERRORS_CAPACITY = 200

DESKTOP_COMPONENTS: Mapping[str, str] = {
    "noelle.ipc": "ipc.log",
    "noelle.runtime-client": "ipc.log",
    "noelle.server-manager": "server-manager.log",
    "noelle.downloads": "downloads.log",
    "noelle.credentials": "credentials.log",
    "noelle.setup": "setup.log",
    "noelle.hub": "hub.log",
    "noelle.registry": "storage.log",
    "noelle.storage": "storage.log",
    "noelle.models": "models.log",
    "noelle.tasks": "tasks.log",
    "noelle.ui": "ui.log",
    "noelle.notebook": "ui.log",
    "noelle.settings": "settings.log",
}

WORKER_COMPONENTS: Mapping[str, str] = {
    "noelle.models": "models.log",
    "noelle.web": "web.log",
    "noelle.rag": "rag.log",
    "noelle.quantize": "quantize.log",
}

NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3", "asyncio", "zmq", "PIL")

_handled_loggers: set[str] = set()
_logger_levels: dict[str, int] = {}
_root_level: int | None = None


# ============================================================== correlation ids
_correlation_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("noelle_correlation_id", default=None)
_task_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("noelle_task_id", default=None)


def new_correlation_id() -> str:
    return uuid.uuid4().hex[:12]


def current_correlation() -> dict[str, str | None]:
    """``{"correlation_id": ..., "task_id": ...}`` of the calling thread/task context."""
    return {"correlation_id": _correlation_id.get(), "task_id": _task_id.get()}


def set_correlation(correlation_id: str | None = None,
                    task_id: str | None = None) -> tuple[contextvars.Token[str | None], contextvars.Token[str | None]]:
    """Set (or clear, with ``None``) the ids attached to every log record of this context.

    Returns tokens for :func:`reset_correlation`. Context variables are per thread and per
    asyncio task, so ids set on the GUI thread never leak into worker threads.
    """
    return _correlation_id.set(correlation_id or None), _task_id.set(task_id or None)


def reset_correlation(tokens: tuple[contextvars.Token[str | None], contextvars.Token[str | None]]) -> None:
    cid_token, task_token = tokens
    _correlation_id.reset(cid_token)
    _task_id.reset(task_token)


@contextlib.contextmanager
def correlation(correlation_id: str | None = None, task_id: str | None = None) -> Iterator[str]:
    """Attach a correlation id (and optionally a task id) to every record logged inside the block.

    Without ``correlation_id`` the enclosing id is kept, or a new one is generated. Yields the id.
    """
    cid = correlation_id or _correlation_id.get() or new_correlation_id()
    tokens = set_correlation(cid, task_id if task_id is not None else _task_id.get())
    try:
        yield cid
    finally:
        reset_correlation(tokens)


class CorrelationFilter(logging.Filter):
    """Copy the context's correlation/task ids onto each record (``extra=`` values win)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "correlation_id", None) is None:
            record.correlation_id = _correlation_id.get()
        if getattr(record, "task_id", None) is None:
            record.task_id = _task_id.get()
        return True


_CORRELATION_FILTER = CorrelationFilter()


def _record_ids(record: logging.LogRecord) -> tuple[str | None, str | None]:
    cid = getattr(record, "correlation_id", None) or _correlation_id.get()
    task = getattr(record, "task_id", None) or _task_id.get()
    return (str(cid) if cid else None), (str(task) if task else None)


# ============================================================== formatters
def _iso(created: float) -> str:
    moment = datetime.fromtimestamp(created, tz=timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


class RedactingFormatter(logging.Formatter):
    """Mask token-shaped strings in the message, arguments and traceback text.

    When a correlation or task id is set, the first line ends with ``[cid=… task=…]``.
    """

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802 - logging API
        text = super().formatMessage(record)
        cid, task = _record_ids(record)
        if cid or task:
            parts = ([f"cid={cid}"] if cid else []) + ([f"task={task}"] if task else [])
            text = f"{text} [{' '.join(parts)}]"
        return text

    def format(self, record: logging.LogRecord) -> str:
        return redact_secrets(super().format(record))


class JsonFormatter(logging.Formatter):
    """One JSON object per line; every string field is redacted before serialisation.

    Schema: ``ts`` (ISO-8601 UTC), ``level``, ``logger``, ``pid``, ``thread``, ``msg``, and when
    present ``proc``, ``correlation_id``, ``task_id``, ``noelle_code``, ``exc``, ``stack``.
    """

    def __init__(self, process_name: str | None = None) -> None:
        super().__init__()
        self.process_name = process_name

    def format(self, record: logging.LogRecord) -> str:
        try:
            entry: dict[str, Any] = {
                "ts": _iso(record.created),
                "level": record.levelname,
                "logger": record.name,
                "pid": record.process,
                "thread": record.threadName,
                "msg": redact_secrets(record.getMessage()),
            }
            if self.process_name:
                entry["proc"] = self.process_name
            cid, task = _record_ids(record)
            if cid:
                entry["correlation_id"] = redact_secrets(cid)
            if task:
                entry["task_id"] = redact_secrets(task)
            code = getattr(record, "noelle_code", None)
            if code:
                entry["noelle_code"] = redact_secrets(str(code))
            if record.exc_info:
                entry["exc"] = redact_secrets(self.formatException(record.exc_info))
            elif record.exc_text:
                entry["exc"] = redact_secrets(record.exc_text)
            if record.stack_info:
                entry["stack"] = redact_secrets(self.formatStack(record.stack_info))
            return json.dumps(entry, ensure_ascii=False, default=str)
        except Exception as exc:  # noqa: BLE001 - a bad record must never break logging
            return json.dumps({"ts": _iso(time.time()), "level": "ERROR", "logger": "noelle.logging",
                               "pid": os.getpid(), "thread": threading.current_thread().name,
                               "msg": f"log record from {getattr(record, 'name', '?')} could not be formatted "
                                      f"({type(exc).__name__})"})


# ============================================================== settings / retention
def _setting(settings: Any, key: str, default: Any) -> Any:
    if settings is None:
        return default
    try:
        value = settings.get(key, default)
    except Exception:  # noqa: BLE001 - a broken settings object must not stop logging
        return default
    return default if value is None else value


def _int_setting(settings: Any, key: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(int(_setting(settings, key, default)), high))
    except (TypeError, ValueError):
        return default


def _retention(settings: Any) -> tuple[int, int, int]:
    """``(max_bytes, backups, retention_days)`` for the main process log files."""
    return (_int_setting(settings, "logging.max_bytes", APP_MAX_BYTES, 64_000, 500_000_000),
            _int_setting(settings, "logging.backups", APP_BACKUPS, 1, 50),
            _int_setting(settings, "logging.retention_days", RETENTION_DAYS, 0, 3650))


_ROTATED = re.compile(r"^.+\.(?:log|jsonl)\.\d+$")


def prune_rotated_logs(folder: Path | str | None = None, retention_days: float = RETENTION_DAYS, *,
                       now: float | None = None) -> list[Path]:
    """Delete rotated backups (``*.log.N``, ``*.jsonl.N``) older than ``retention_days``.

    Live files are never touched. ``retention_days <= 0`` disables pruning. Returns what was removed.
    """
    if retention_days is None or retention_days <= 0:
        return []
    root = Path(folder) if folder is not None else paths.logs_dir()
    cutoff = (time.time() if now is None else now) - float(retention_days) * 86400
    removed: list[Path] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return removed
    for entry in entries:
        if not _ROTATED.match(entry.name):
            continue
        try:
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                entry.unlink()
                removed.append(entry)
        except OSError:  # another process rotated or removed it first
            continue
    return removed


# ============================================================== handlers
def _level(value: str | int | None, default: int) -> int:
    if isinstance(value, int):
        return value
    if value:
        parsed = logging.getLevelName(str(value).upper())
        if isinstance(parsed, int):
            return parsed
    return default


def _env_level(default: int) -> int:
    return _level(os.environ.get("NOELLE_LOG_LEVEL"), default)


def _file_handler(filename: str, level: int, *, max_bytes: int = COMPONENT_MAX_BYTES,
                  backups: int = COMPONENT_BACKUPS, formatter: logging.Formatter | None = None) -> logging.Handler | None:
    try:
        paths.logs_dir().mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            paths.logs_dir() / filename, maxBytes=max_bytes, backupCount=backups, encoding="utf-8")
    except OSError:
        return None
    handler.setLevel(level)
    handler.setFormatter(formatter or RedactingFormatter(FORMAT))
    handler.addFilter(_CORRELATION_FILTER)
    handler._noelle_handler = True  # type: ignore[attr-defined]
    return handler


def _json_handler(filename: str, level: int, *, process_name: str, max_bytes: int,
                  backups: int) -> logging.Handler | None:
    return _file_handler(filename, level, max_bytes=max_bytes, backups=backups,
                         formatter=JsonFormatter(process_name))


def _attach(logger_name: str, handler: logging.Handler | None) -> None:
    if handler is None:
        return
    logger = logging.getLogger(logger_name)
    logger.addHandler(handler)
    _handled_loggers.add(logger_name)


def _reset_our_handlers() -> None:
    global _root_level
    for name in list(_handled_loggers):
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            if getattr(handler, "_noelle_handler", False):
                logger.removeHandler(handler)
                try:
                    handler.close()
                except Exception:  # noqa: BLE001 - closing a broken file handler must not raise
                    pass
    _handled_loggers.clear()
    for name, level in _logger_levels.items():
        logging.getLogger(name).setLevel(level)
    _logger_levels.clear()
    if _root_level is not None:
        logging.getLogger().setLevel(_root_level)
        _root_level = None


def _set_level(name: str, level: int) -> None:
    logger = logging.getLogger(name)
    _logger_levels.setdefault(name, logger.level)
    logger.setLevel(level)


def _set_root_level(level: int) -> None:
    global _root_level
    root = logging.getLogger()
    if _root_level is None:
        _root_level = root.level
    root.setLevel(level)


def _install_components(components: Iterable[tuple[str, str]], level: int) -> None:
    by_file: dict[str, list[str]] = {}
    for name, filename in components:
        by_file.setdefault(filename, []).append(name)
    for filename, names in by_file.items():
        handler = _file_handler(filename, level)
        for name in names:
            _set_level(name, level)
            _attach(name, handler)


def _prune_quietly(retention_days: int) -> None:
    try:
        prune_rotated_logs(paths.logs_dir(), retention_days)
    except Exception:  # noqa: BLE001 - housekeeping must never block startup
        pass


# ============================================================== recent errors buffer
class RecentErrorsHandler(logging.Handler):
    """Keeps the last ``capacity`` ERROR+ records as small redacted dicts (for the diagnostics page)."""

    def __init__(self, capacity: int = RECENT_ERRORS_CAPACITY) -> None:
        super().__init__(logging.ERROR)
        self._records: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._buffer_lock = threading.Lock()
        self.addFilter(_CORRELATION_FILTER)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                exc = record.exc_info[1]
                message = f"{message} ({type(exc).__name__}: {exc})"
            cid, task = _record_ids(record)
            entry = {
                "ts": _iso(record.created),
                "created": record.created,
                "level": record.levelname,
                "logger": record.name,
                "message": redact_secrets(message)[:1000],
                "noelle_code": getattr(record, "noelle_code", None),
                "correlation_id": cid,
                "task_id": task,
                "exc_type": type(record.exc_info[1]).__name__ if record.exc_info and record.exc_info[1] else None,
            }
            with self._buffer_lock:
                self._records.append(entry)
        except Exception:  # noqa: BLE001 - the buffer is best effort
            pass

    def snapshot(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._buffer_lock:
            items = list(self._records)
        limit = max(0, int(limit))
        return [dict(item) for item in reversed(items[-limit:] if limit else [])]

    def clear(self) -> None:
        with self._buffer_lock:
            self._records.clear()


_RECENT_ERRORS = RecentErrorsHandler()


def _ensure_recent_errors_handler() -> None:
    root = logging.getLogger()
    if _RECENT_ERRORS not in root.handlers:
        root.addHandler(_RECENT_ERRORS)


def recent_errors(limit: int = 50) -> list[dict[str, Any]]:
    """The newest ERROR/CRITICAL records of this process, newest first (at most ``limit``).

    Each item: ``ts``, ``created``, ``level``, ``logger``, ``message`` (redacted), ``noelle_code``,
    ``correlation_id``, ``task_id``, ``exc_type``.
    """
    return _RECENT_ERRORS.snapshot(limit)


def clear_recent_errors() -> None:
    _RECENT_ERRORS.clear()


# ============================================================== configuration
def configure_desktop_logging(settings: Any = None, *, structured: bool | None = None) -> Path:
    """Install the desktop shell's files: app.log, app.jsonl, errors.log, and one file per subsystem.

    ``settings`` (optional) supplies ``logging.max_bytes``, ``logging.backups``,
    ``logging.retention_days`` and ``logging.json``.
    """
    _reset_our_handlers()
    max_bytes, backups, retention_days = _retention(settings)
    if structured is None:
        structured = bool(_setting(settings, "logging.json", True))
    app_level = _env_level(logging.INFO)
    _set_root_level(app_level)
    _attach("", _file_handler("app.log", app_level, max_bytes=max_bytes, backups=backups))
    if structured:
        _attach("", _json_handler("app.jsonl", app_level, process_name="desktop", max_bytes=max_bytes,
                                  backups=backups))
    _attach("", _file_handler("errors.log", logging.ERROR, max_bytes=COMPONENT_MAX_BYTES,
                              backups=COMPONENT_BACKUPS))
    if os.environ.get("NOELLE_LOG_DEBUG", "").lower() in ("1", "true", "yes", "on"):
        _attach("", _file_handler("debug.log", logging.DEBUG, max_bytes=5_000_000, backups=1))
    _install_components(DESKTOP_COMPONENTS.items(), _env_level(logging.DEBUG))
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    _ensure_recent_errors_handler()
    _prune_quietly(retention_days)
    return paths.logs_dir()


def configure_process_logging(name: str, *, components: Mapping[str, str] | None = None,
                              console: bool = True, console_level: int = logging.INFO,
                              settings: Any = None, structured: bool = False) -> Path:
    """Install file logging for a child process (worker, server, downloader, MCP).

    ``structured`` adds ``<name>.jsonl`` next to ``<name>.log``.
    """
    _reset_our_handlers()
    max_bytes, backups, retention_days = _retention(settings)
    file_level = _env_level(logging.INFO)
    _set_root_level(file_level)
    _attach("", _file_handler(f"{name}.log", file_level, max_bytes=max_bytes, backups=backups))
    if structured:
        _attach("", _json_handler(f"{name}.jsonl", file_level, process_name=name, max_bytes=max_bytes,
                                  backups=backups))
    if components:
        _install_components(components.items(), _env_level(logging.DEBUG))
    if console and sys.stderr is not None:
        stream = logging.StreamHandler(sys.stderr)
        stream.setLevel(console_level)
        stream.setFormatter(RedactingFormatter("[%(name)s] %(levelname)s %(message)s"))
        stream.addFilter(_CORRELATION_FILTER)
        stream._noelle_handler = True  # type: ignore[attr-defined]
        _attach("", stream)
    for noisy in NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _prune_quietly(retention_days)
    return paths.logs_dir()


def configure_worker_logging(settings: Any = None) -> Path:
    return configure_process_logging("worker", components=WORKER_COMPONENTS, console=True, settings=settings,
                                     structured=bool(_setting(settings, "logging.json", True)))


def configure_server_logging(settings: Any = None) -> Path:
    return configure_process_logging("server", console=True, settings=settings,
                                     structured=bool(_setting(settings, "logging.json", True)))


def configure_download_logging() -> Path:
    return configure_process_logging("download-child", console=True)


def configure_mcp_logging() -> Path:
    return configure_process_logging("mcp", console=True, console_level=logging.WARNING)


def configure_cli_logging(name: str = "cli") -> Path:
    return configure_process_logging(name, console=False)


def reset_logging() -> None:
    """Remove handlers installed by this module (tests, or switching data roots)."""
    _reset_our_handlers()
    root = logging.getLogger()
    if _RECENT_ERRORS in root.handlers:
        root.removeHandler(_RECENT_ERRORS)


# ============================================================== desktop crash hooks
_hooks: dict[str, Any] = {}
_crash_file: Any = None
_qt_counts: dict[str, int] = {}
_QT_REPEAT_LIMIT = 20
_UI_FAILURE = "NOELLE-UI-001"
_hook_log = logging.getLogger("noelle.crash")


def crash_log_path() -> Path:
    return paths.logs_dir() / CRASH_LOG


def crash_log_file() -> Any:
    """The open ``crash.log`` file object while desktop hooks are installed (else ``None``)."""
    return _crash_file


def _sys_excepthook(exc_type: type[BaseException], exc: BaseException, tb: Any) -> None:
    if not issubclass(exc_type, KeyboardInterrupt):
        try:
            _hook_log.critical("Unhandled exception", exc_info=(exc_type, exc, tb),
                               extra={"noelle_code": _UI_FAILURE})
        except Exception:  # noqa: BLE001
            pass
    sys.__excepthook__(exc_type, exc, tb)


def _thread_excepthook(args: Any) -> None:
    """``threading.excepthook``: log CRITICAL with the thread name, then the default stderr report."""
    if args.exc_type is SystemExit:
        return
    try:
        name = getattr(args.thread, "name", None) or "unknown"
        _hook_log.critical("Unhandled exception in thread %s", name,
                           exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
                           extra={"noelle_code": _UI_FAILURE})
    except Exception:  # noqa: BLE001
        pass
    threading.__excepthook__(args)


def _unraisable_hook(unraisable: Any) -> None:
    """``sys.unraisablehook``: exceptions in ``__del__``, finalizers and callbacks (WARNING)."""
    try:
        try:
            target = repr(unraisable.object)[:200] if unraisable.object is not None else ""
        except Exception:  # noqa: BLE001 - a broken __repr__ must not hide the original problem
            target = f"<{type(unraisable.object).__name__}>"
        exc_info = None
        if unraisable.exc_type is not None:
            exc_info = (unraisable.exc_type, unraisable.exc_value, unraisable.exc_traceback)
        _hook_log.warning("%s %s", unraisable.err_msg or "Exception ignored in:", target, exc_info=exc_info)
    except Exception:  # noqa: BLE001
        pass
    sys.__unraisablehook__(unraisable)


_QT_LEVELS = {"QtDebugMsg": logging.DEBUG, "QtInfoMsg": logging.INFO, "QtWarningMsg": logging.WARNING,
              "QtCriticalMsg": logging.ERROR, "QtFatalMsg": logging.CRITICAL}


def qt_message_handler(mode: Any, context: Any, message: str) -> None:
    """Route a Qt framework message to the ``noelle.ui`` logger (installed by :func:`install_desktop_hooks`)."""
    try:
        name = getattr(mode, "name", None) or str(mode).rsplit(".", 1)[-1]
        level = _QT_LEVELS.get(name, logging.WARNING)
        text = str(message)
        count = _qt_counts.get(text, 0) + 1
        if len(_qt_counts) > 1000:
            _qt_counts.clear()
        _qt_counts[text] = count
        if count > _QT_REPEAT_LIMIT + 1:
            return
        category = getattr(context, "category", None)
        prefix = f"Qt[{category}]" if category and category != "default" else "Qt"
        logger = logging.getLogger("noelle.ui")
        if count == _QT_REPEAT_LIMIT + 1:
            logger.log(level, "%s: %s (further identical messages suppressed)", prefix, text)
        else:
            logger.log(level, "%s: %s", prefix, text)
    except Exception:  # noqa: BLE001 - Qt calls this from C++; it must never raise
        pass


def _open_crash_log() -> Any:
    path = crash_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists() and path.stat().st_size > CRASH_LOG_MAX_BYTES:
            os.replace(path, path.with_name(CRASH_LOG + ".1"))
    except OSError:
        pass
    handle = open(path, "a", encoding="utf-8")  # noqa: SIM115 - must stay open for faulthandler
    handle.write(f"\n===== Noelle {__version__} desktop session: pid {os.getpid()}, started "
                 f"{_iso(time.time())} =====\n")
    handle.flush()
    return handle


def _install_qt_handler() -> bool:
    try:
        from PySide6.QtCore import qInstallMessageHandler
    except Exception:  # noqa: BLE001 - no Qt (CLI) or a broken install
        return False
    _hooks["qt_previous"] = qInstallMessageHandler(qt_message_handler)
    return True


def install_desktop_hooks(*, qt: bool = True, sys_excepthook: bool = True) -> Path | None:
    """Install the desktop process's crash and error hooks (idempotent). Returns the crash.log path.

    * ``sys.excepthook`` (optional) and ``threading.excepthook``: CRITICAL with ``NOELLE-UI-001``;
    * ``sys.unraisablehook``: WARNING;
    * ``faulthandler`` writing native crash dumps to ``logs/crash.log`` (session header appended);
    * a Qt message handler routing Qt warnings/criticals to the ``noelle.ui`` logger;
    * the recent-errors buffer on the root logger (:func:`recent_errors`).
    """
    global _crash_file
    if _hooks.get("installed"):
        return _hooks.get("crash_path")
    _ensure_recent_errors_handler()
    _hooks["thread_previous"] = threading.excepthook
    threading.excepthook = _thread_excepthook
    _hooks["unraisable_previous"] = sys.unraisablehook
    sys.unraisablehook = _unraisable_hook
    if sys_excepthook:
        _hooks["sys_previous"] = sys.excepthook
        sys.excepthook = _sys_excepthook
    try:
        handle = _open_crash_log()
        _hooks["faulthandler_was_enabled"] = faulthandler.is_enabled()
        faulthandler.enable(file=handle, all_threads=True)
        _crash_file = handle
        _hooks["crash_path"] = crash_log_path()
    except (OSError, RuntimeError, ValueError) as exc:
        _hook_log.warning("crash log unavailable: %s", exc)
        _hooks["crash_path"] = None
    if qt:
        _hooks["qt_installed"] = _install_qt_handler()
    _hooks["installed"] = True
    return _hooks.get("crash_path")


def uninstall_desktop_hooks() -> None:
    """Restore exactly what :func:`install_desktop_hooks` replaced (tests, embedding)."""
    global _crash_file
    if not _hooks.get("installed"):
        return
    if threading.excepthook is _thread_excepthook:
        threading.excepthook = _hooks.get("thread_previous") or threading.__excepthook__
    if sys.unraisablehook is _unraisable_hook:
        sys.unraisablehook = _hooks.get("unraisable_previous") or sys.__unraisablehook__
    if "sys_previous" in _hooks and sys.excepthook is _sys_excepthook:
        sys.excepthook = _hooks["sys_previous"]
    if _crash_file is not None:
        try:
            faulthandler.disable()
            if _hooks.get("faulthandler_was_enabled") and sys.__stderr__ is not None:
                faulthandler.enable(file=sys.__stderr__)
        except (OSError, RuntimeError, ValueError):
            pass
        try:
            _crash_file.close()
        except OSError:
            pass
        _crash_file = None
    if _hooks.get("qt_installed"):
        try:
            from PySide6.QtCore import qInstallMessageHandler

            qInstallMessageHandler(_hooks.get("qt_previous"))
        except Exception:  # noqa: BLE001
            pass
    _hooks.clear()
    _qt_counts.clear()
