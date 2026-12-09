"""Local diagnostics bundle ("Report a problem", Diagnostics › Export).

Builds a zip the user can attach to an issue. Nothing is uploaded by Noelle. Every
text file passes through redaction: token-shaped strings, credential-named values,
home paths, usernames, e-mail addresses and credential-looking settings values never
reach the archive.

Contents::

    report.txt          description, system, runtime capabilities, loaded models, processes, recent errors
    summary.json        versions, process status and counts (tasks, errors, findings, log files)
    settings.json       redacted settings
    tasks.json          active + recent tasks          (when available)
    errors.json         recent ERROR records            (when available)
    integrity.json      start-up integrity findings     (when given)
    resources.json      resource monitor summary        (when available)
    error_codes.json    the NOELLE-* code table
    logs/*.log|*.jsonl  every log (last 2 MB each) incl. crash.log, worker-crash.log and rotated .1/.2
    training/<run>/training.log   the 3 most recent training run logs
"""

from __future__ import annotations

import getpass
import json
import os
import platform
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from noelle import __version__, paths
from noelle.runtime.errors import redact_secrets

FILE_LIMIT = 2_000_000
ARCHIVE_LIMIT = 50_000_000
ROTATED_BACKUPS = 2
TRAINING_LOGS = 3

# Most useful first: when the archive cap is reached, the tail of this list is dropped.
_PRIORITY = ("crash.log", "worker-crash.log", "errors.log", "app.log", "worker.log", "ipc.log", "models.log",
             "server.log", "tasks.log", "ui.log", "downloads.log", "download-child.log", "mcp.log",
             "server-manager.log", "server-access.log", "storage.log", "hub.log", "credentials.log", "settings.log",
             "setup.log", "rag.log", "web.log", "quantize.log", "debug.log")
# Kept for compatibility with callers that imported it.
_LOG_NAMES = _PRIORITY
_LOG_FILE = re.compile(r"^(?P<base>[^/\\]+\.(?:log|jsonl))(?:\.(?P<n>\d+))?$")
_SECRET_KEY = re.compile(r"(?i)token|key|secret|password|credential")
_DATA_SECRET_KEY = re.compile(r"(?i)api[_-]?key|access[_-]?token|refresh[_-]?token|secret|passw(?:or)?d|"
                              r"authorization|credential|^token$|hf_token|auth_token")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _redact_text(text: str) -> str:
    text = redact_secrets(text)
    home = str(paths.home())
    for candidate in {home, str(Path.home())}:
        if candidate and candidate != "/":
            text = text.replace(candidate, "~")
            text = text.replace(candidate.replace("\\", "/"), "~")
    try:
        username = getpass.getuser()
    except Exception:  # noqa: BLE001 - no passwd entry in some containers
        username = ""
    if username and len(username) > 2:
        text = re.sub(rf"\b{re.escape(username)}\b", "<user>", text)
    return _EMAIL.sub("<email>", text)


def _redact_value(key: str, value: Any) -> Any:
    """Settings: any value under a token/key/secret/password/credential-named key is replaced."""
    if isinstance(value, Mapping):
        return {str(k): _redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_value(key, item) for item in value]
    if isinstance(value, str):
        return "<redacted>" if _SECRET_KEY.search(key) else _redact_text(value)
    return value


def _redact_data(value: Any, key: str = "") -> Any:
    """Diagnostic data (tasks, errors, status): credential-named values replaced, all text redacted."""
    if isinstance(value, Mapping):
        return {str(k): _redact_data(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_redact_data(item, key) for item in value]
    if isinstance(value, str):
        return "<redacted>" if key and _DATA_SECRET_KEY.search(key) else _redact_text(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _redact_text(str(value))


def _json(value: Any) -> str:
    return json.dumps(_redact_data(value), indent=2, default=str, ensure_ascii=False)


def _tail(path: Path, limit: int = FILE_LIMIT) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > limit:
                fh.seek(size - limit)
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _system_info() -> dict[str, Any]:
    info: dict[str, Any] = {"noelle": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
                            "machine": platform.machine(), "processor": platform.processor()}
    try:
        import psutil

        info["cpu_count"] = psutil.cpu_count()
        info["memory_bytes"] = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001
        pass
    try:
        import PySide6

        info["pyside6"] = PySide6.__version__
    except Exception:  # noqa: BLE001
        pass
    frozen = getattr(sys, "frozen", False)
    info["frozen"] = bool(frozen)
    return info


def log_files(folder: Path | str, *, rotated: int = ROTATED_BACKUPS) -> list[Path]:
    """Every ``*.log`` / ``*.jsonl`` in ``folder`` plus rotated backups ``.1``..``.{rotated}``, most useful first."""
    root = Path(folder)
    try:
        entries = [entry for entry in root.iterdir() if entry.is_file()]
    except OSError:
        return []
    rank = {name: index for index, name in enumerate(_PRIORITY)}
    chosen: list[tuple[tuple[int, int, int, str], Path]] = []
    for entry in entries:
        match = _LOG_FILE.match(entry.name)
        if not match:
            continue
        number = int(match.group("n") or 0)
        if number > rotated:
            continue
        base = match.group("base")
        is_json = base.endswith(".jsonl")
        order = (number, 1 if is_json else 0, rank.get(base, len(rank)), base)
        chosen.append((order, entry))
    return [path for _order, path in sorted(chosen, key=lambda item: item[0])]


def training_logs(limit: int = TRAINING_LOGS, root: Path | str | None = None) -> list[Path]:
    """The newest training run logs (``<projects>/training/<run>/logs/training.log``), read-only.

    Mirrors :meth:`noelle.training.store.TrainingStore.log_path` without opening the training database.
    """
    base = Path(root) if root is not None else paths.projects_dir() / "training"
    try:
        candidates = [path for path in base.glob("*/logs/training.log") if path.is_file()]
    except OSError:
        return []

    def mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    return sorted(candidates, key=mtime, reverse=True)[:max(0, limit)]


def _task_dict(item: Any) -> dict[str, Any] | None:
    if hasattr(item, "to_dict"):
        try:
            data = dict(item.to_dict())
        except Exception:  # noqa: BLE001
            return None
        duration = getattr(item, "duration_s", None)
        if duration is not None:
            data["duration_s"] = round(float(duration), 3)
    elif isinstance(item, Mapping):
        data = dict(item)
    else:
        return None
    error = data.get("error") if isinstance(data.get("error"), Mapping) else None
    if error and not data.get("noelle_code"):
        data["noelle_code"] = error.get("noelle_code")
    data.pop("dedupe_key", None)  # may embed user text (file names, prompts hashes)
    return data


def _finding_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, Mapping):
        return dict(item)
    if hasattr(item, "to_dict"):
        try:
            return dict(item.to_dict())
        except Exception:  # noqa: BLE001
            pass
    return {key: getattr(item, key, None) for key in ("code", "severity", "title", "detail", "path")
            if getattr(item, key, None) is not None}


def _collect_tasks() -> list[dict[str, Any]]:
    try:
        from noelle.tasks import get_registry

        registry = get_registry()
        items = list(registry.active()) + list(registry.recent(50))
    except Exception:  # noqa: BLE001
        return []
    return [data for data in (_task_dict(item) for item in items) if data]


def _collect_errors() -> list[dict[str, Any]]:
    try:
        from noelle import logging_setup

        return logging_setup.recent_errors(200)
    except Exception:  # noqa: BLE001
        return []


def _collect_resources() -> dict[str, Any] | None:
    try:
        from noelle.app.services import resource_monitor

        monitor = resource_monitor.get_monitor()
        return monitor.summary() if monitor is not None else None
    except Exception:  # noqa: BLE001
        return None


def desktop_process_status() -> dict[str, Any]:
    status: dict[str, Any] = {"pid": os.getpid()}
    try:
        import psutil

        process = psutil.Process()
        status["uptime_s"] = round(time.time() - process.create_time(), 1)
        status["rss"] = process.memory_info().rss
        status["threads"] = process.num_threads()
    except Exception:  # noqa: BLE001
        pass
    return status


def _error_code_table() -> list[dict[str, Any]]:
    try:
        from noelle import error_codes

        return [code.to_dict() for code in error_codes.CODES.values()]
    except Exception:  # noqa: BLE001
        return []


def build_report(destination: Path | str | None = None, *, description: str = "", what_happened: str = "",
                 include_logs: bool = True, include_settings: bool = True, include_system: bool = True,
                 include_models: bool = True, settings: Any = None, loaded_models: Iterable[Any] = (),
                 runtime_caps: Mapping[str, Any] | None = None, log_dir: Path | None = None,
                 tasks: list[Any] | None = None, recent_errors: list[dict[str, Any]] | None = None,
                 process_status: dict[str, Any] | None = None, integrity: list[Any] | None = None,
                 resources: dict[str, Any] | None = None, training_dir: Path | str | None = None,
                 max_file_bytes: int = FILE_LIMIT, max_total_bytes: int = ARCHIVE_LIMIT) -> Path:
    """Create the zip and return its path. The caller chooses whether to share it.

    ``tasks``, ``recent_errors`` and ``resources`` default to this process's task registry,
    recent-errors buffer and resource monitor; pass ``[]``/``{}`` to leave them out.
    ``process_status`` is e.g. ``{"desktop": {...}, "runtime": supervisor_status(), "server": {...}}``.
    """
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = Path(destination) if destination else paths.exports_dir() / f"noelle-report-{stamp}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    task_items = [d for d in (_task_dict(t) for t in tasks) if d] if tasks is not None else _collect_tasks()
    errors = list(recent_errors) if recent_errors is not None else _collect_errors()
    resource_summary = resources if resources is not None else _collect_resources()
    findings = [_finding_dict(item) for item in (integrity or [])]
    status = dict(process_status) if process_status else {}
    status.setdefault("desktop", desktop_process_status())

    lines = [f"Noelle diagnostics report — {stamp}", "", "## What happened", _redact_text(description or "(not provided)"),
             "", "## What I was doing", _redact_text(what_happened or "(not provided)")]
    if include_system:
        lines += ["", "## System", *[f"{key}: {value}" for key, value in _system_info().items()]]
    lines += ["", "## Processes", _json(status)]
    if runtime_caps:
        lines += ["", "## Runtime capabilities", _redact_text(json.dumps(runtime_caps, indent=2, default=str))]
    if include_models:
        models = [model if isinstance(model, Mapping) else getattr(model, "describe", lambda: {})()
                  for model in loaded_models]
        lines += ["", "## Loaded models", _redact_text(json.dumps(models, indent=2, default=str))]
    if errors:
        lines += ["", f"## Recent errors ({len(errors)})"]
        for entry in errors[:25]:
            lines.append(f"{entry.get('ts', '')} {entry.get('noelle_code') or '-'} {entry.get('logger', '')}: "
                         f"{entry.get('message', '')}")
    if findings:
        lines += ["", f"## Integrity findings ({len(findings)})"]
        lines += [f"{f.get('severity', '')} {f.get('code', '')}: {f.get('title', '')}" for f in findings]

    included: list[str] = []
    skipped: list[str] = []
    total = 0
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("report.txt", _redact_text("\n".join(lines)))
        if include_logs:
            folder = Path(log_dir) if log_dir else paths.logs_dir()
            sources = [(f"logs/{path.name}", path) for path in log_files(folder)]
            sources += [(f"training/{path.parent.parent.name}/training.log", path)
                        for path in training_logs(root=training_dir)]
            for name, path in sources:
                text = _tail(path, max_file_bytes)
                if not text:
                    continue
                size = len(text.encode("utf-8", errors="replace"))
                if total + size > max_total_bytes:
                    skipped.append(name)
                    continue
                total += size
                archive.writestr(name, _redact_text(text))
                included.append(name)
        if include_settings and settings is not None:
            try:
                data = settings.as_dict() if hasattr(settings, "as_dict") else dict(settings)
            except Exception:  # noqa: BLE001
                data = {}
            archive.writestr("settings.json", json.dumps(_redact_value("", data), indent=2, default=str))
        if task_items:
            archive.writestr("tasks.json", _json(task_items))
        if errors:
            archive.writestr("errors.json", _json(errors))
        if findings:
            archive.writestr("integrity.json", _json(findings))
        if resource_summary:
            archive.writestr("resources.json", _json(resource_summary))
        archive.writestr("error_codes.json", json.dumps(_error_code_table(), indent=2))
        codes: dict[str, int] = {}
        for entry in [*errors, *task_items]:
            code = entry.get("noelle_code")
            if code:
                codes[str(code)] = codes.get(str(code), 0) + 1
        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "versions": _system_info() if include_system else {"noelle": __version__},
            "process_status": status,
            "counts": {
                "tasks_active": sum(1 for t in task_items if t.get("state") in ("queued", "initializing", "running")),
                "tasks_recent": sum(1 for t in task_items
                                    if t.get("state") not in ("queued", "initializing", "running")),
                "tasks_failed": sum(1 for t in task_items if t.get("state") in ("failed", "interrupted")),
                "recent_errors": len(errors),
                "integrity_findings": len(findings),
                "log_files": len(included),
                "log_bytes": total,
                "skipped_files": len(skipped),
            },
            "noelle_codes": codes,
            "files": included,
            "skipped_files": skipped,
            "leak_suspected": bool((resource_summary or {}).get("leak_suspected")),
            "resource_warnings": list((resource_summary or {}).get("warnings") or []),
        }
        archive.writestr("summary.json", _json(summary))
    return target
