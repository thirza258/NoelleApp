"""Developer diagnostics page: processes, tasks, errors, resources and integrity findings.

Non-modal; refreshes every second while visible. Every piece of the context is optional
(``getattr`` with defaults), so the dialog works with partially wired contexts and in tests.
Open it with :func:`open_diagnostics` (one instance per process).
"""

from __future__ import annotations

import logging
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from noelle import __version__, error_codes, logging_setup, paths
from noelle.app import theme
from noelle.app.ui.widgets.common import button, human_bytes, human_duration, label, widget_alive
from noelle.runtime.errors import redact_secrets

log = logging.getLogger("noelle.ui")


def _call(obj: Any, name: str, *args: Any, default: Any = None) -> Any:
    """``obj.name(*args)`` when it exists and works, else ``default``."""
    func = getattr(obj, name, None)
    if not callable(func):
        return default
    try:
        return func(*args)
    except Exception:  # noqa: BLE001 - diagnostics must survive broken subsystems
        log.debug("diagnostics: %s() failed", name, exc_info=True)
        return default


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    """``getattr`` that tolerates raising properties (a half-torn-down QProcess wrapper)."""
    try:
        return getattr(obj, name, default)
    except Exception:  # noqa: BLE001
        return default


def _get(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _state(item: Any) -> str:
    return str(_get(item, "state", "") or "")


def _task_code(item: Any) -> str:
    error = _get(item, "error") or {}
    return str((error.get("noelle_code") if isinstance(error, dict) else None) or _get(item, "noelle_code") or "")


def _task_duration(item: Any) -> float | None:
    value = _get(item, "duration_s")
    if value is not None:
        return float(value)
    start, end = _get(item, "started_at"), _get(item, "finished_at")
    if start:
        return max(0.0, float(end or time.time()) - float(start))
    return None


def _desktop_status() -> dict[str, Any]:
    status: dict[str, Any] = {"state": "running", "pid": os.getpid(), "python": sys.version.split()[0],
                              "platform": platform.platform()}
    try:
        import psutil

        process = psutil.Process()
        status["uptime_s"] = time.time() - process.create_time()
        status["rss"] = process.memory_info().rss
        status["threads"] = process.num_threads()
    except Exception:  # noqa: BLE001
        pass
    return status


def _table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.verticalHeader().setVisible(False)
    table.setWordWrap(False)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setStretchLastSection(True)
    return table


def _set_rows(table: QTableWidget, rows: list[list[Any]], colors: list[str | None] | None = None) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = table.item(r, c)
            text = "" if value is None else str(value)
            if item is None:
                item = QTableWidgetItem(text)
                table.setItem(r, c, item)
            elif item.text() != text:
                item.setText(text)
            if colors and colors[r]:
                item.setForeground(QColor(colors[r]))
            item.setToolTip(text if len(text) > 60 else "")


class DiagnosticsDialog(QDialog):
    """Live view of what Noelle is doing and what went wrong recently."""

    def __init__(self, ctx: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Diagnostics")
        self.setModal(False)
        self.resize(940, 640)
        self._active_ids: tuple[str, ...] = ()
        self._resources_text = ""
        self.last_export: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(label("Diagnostics", "h2"))
        head.addStretch(1)
        self.updated = label("", "faint")
        head.addWidget(self.updated)
        root.addLayout(head)

        self.tabs = QTabWidget()
        self.process_table = _table(["Process", "State", "PID", "Uptime", "Memory", "Details"])
        self.tabs.addTab(self.process_table, "Processes")

        tasks = QWidget()
        tasks_layout = QVBoxLayout(tasks)
        tasks_layout.setContentsMargins(0, 8, 0, 0)
        tasks_layout.addWidget(label("Active tasks", "h3"))
        self.active_table = _table(["Kind", "Title", "State", "Progress", "Elapsed", ""])
        tasks_layout.addWidget(self.active_table, 1)
        tasks_layout.addWidget(label("Recent tasks", "h3"))
        self.recent_table = _table(["Kind", "Title", "State", "Duration", "Code", "Message"])
        tasks_layout.addWidget(self.recent_table, 2)
        self.tabs.addTab(tasks, "Tasks")

        self.errors_table = _table(["Time", "Code", "Source", "Message", "Hint"])
        self.tabs.addTab(self.errors_table, "Errors")

        self.resources_view = QPlainTextEdit()
        self.resources_view.setReadOnly(True)
        self.resources_view.setStyleSheet(f"font-family: {theme.MONO};")
        self.tabs.addTab(self.resources_view, "Resources")

        self.integrity_table = _table(["Severity", "Code", "Title", "Detail"])
        self.tabs.addTab(self.integrity_table, "Integrity")
        root.addWidget(self.tabs, 1)

        self.status = label("", "faint", wrap=True, selectable=True)
        root.addWidget(self.status)
        buttons = QHBoxLayout()
        self.export_btn = button("Export diagnostics report", "download", "primary")
        self.export_btn.clicked.connect(self._export_clicked)
        buttons.addWidget(self.export_btn)
        self.logs_btn = button("Open logs folder", "folder", "ghost")
        self.logs_btn.clicked.connect(self.open_logs_folder)
        buttons.addWidget(self.logs_btn)
        self.restart_btn = button("Restart runtime", "refresh", "ghost")
        self.restart_btn.clicked.connect(self.restart_runtime)
        buttons.addWidget(self.restart_btn)
        self.copy_btn = button("Copy summary", "copy", "ghost")
        self.copy_btn.clicked.connect(self.copy_summary)
        buttons.addWidget(self.copy_btn)
        buttons.addStretch(1)
        close = button("Close", None, "ghost")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        root.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.refresh)

    # ------------------------------------------------------------------ lifecycle
    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()
        self._timer.start()

    def hideEvent(self, event: Any) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    # ------------------------------------------------------------------ data
    def registry(self) -> Any:
        registry = getattr(getattr(self.ctx, "tasks", None), "registry", None)
        if registry is not None:
            return registry
        try:
            from noelle.tasks import get_registry

            return get_registry()
        except Exception:  # noqa: BLE001
            return None

    def runtime_status(self) -> dict[str, Any]:
        runtime = getattr(self.ctx, "runtime", None)
        if runtime is None:
            return {"state": "unavailable"}
        status = _call(runtime, "supervisor_status")
        if not isinstance(status, dict):
            status = {"state": _attr(runtime, "state", "unknown"), "pid": _attr(runtime, "pid")}
            beat = _attr(runtime, "last_heartbeat_payload") or {}
            if isinstance(beat, dict) and beat.get("uptime_s") is not None:
                status["uptime_s"] = beat.get("uptime_s")
        return dict(status)

    def server_status(self) -> dict[str, Any]:
        server = getattr(self.ctx, "server", None)
        if server is None:
            return {"state": "unavailable"}
        return {"state": _attr(server, "state", "unknown"), "port": _attr(server, "port"),
                "pid": _attr(server, "pid")}

    def training_status(self) -> dict[str, Any]:
        training = getattr(self.ctx, "training", None)
        if training is None:
            return {"state": "unavailable", "active_runs": []}
        runs = _call(training, "active_runs", default=None)
        if runs is None:
            return {"state": "unknown", "active_runs": []}
        ids = [str(_get(run, "id") or _get(run, "run_id") or "") for run in runs]
        return {"state": "running" if ids else "idle", "active_runs": ids}

    def process_status(self) -> dict[str, Any]:
        """``{"desktop", "runtime", "server", "training"}`` for the report's ``process_status``."""
        status = {"desktop": _desktop_status(), "runtime": self.runtime_status(), "server": self.server_status(),
                  "training": self.training_status()}
        watchdog = (getattr(self.ctx, "extras", None) or {}).get("ui_watchdog")
        summary = _call(watchdog, "summary") if watchdog is not None else None
        if isinstance(summary, dict):
            status["ui_watchdog"] = summary
        return status

    def active_tasks(self) -> list[Any]:
        return list(_call(self.registry(), "active", default=[]) or [])

    def recent_tasks(self, limit: int = 50) -> list[Any]:
        return list(_call(self.registry(), "recent", limit, default=[]) or [])[:limit]

    def errors(self, limit: int = 100) -> list[dict[str, Any]]:
        items = []
        for entry in logging_setup.recent_errors(limit):
            code = entry.get("noelle_code")
            entry = dict(entry)
            entry["hint"] = error_codes.lookup(code).hint if code else ""
            items.append(entry)
        return items

    def resource_monitor(self) -> Any:
        monitor = (getattr(self.ctx, "extras", None) or {}).get("resource_monitor")
        if monitor is None:
            from noelle.app.services import resource_monitor

            monitor = resource_monitor.get_monitor()
        return monitor

    def resources_summary(self) -> dict[str, Any]:
        summary = _call(self.resource_monitor(), "summary", default=None)
        return dict(summary) if isinstance(summary, dict) else {}

    def integrity_findings(self) -> list[dict[str, Any]]:
        found = (getattr(self.ctx, "extras", None) or {}).get("integrity_findings")
        if not isinstance(found, list):
            return []
        rows = []
        for item in found:
            rows.append({key: _get(item, key) for key in ("code", "severity", "title", "detail")})
        return rows

    def hardware_metrics(self) -> Any:
        return getattr(getattr(self.ctx, "hardware", None), "latest", None)

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        for section in (self._refresh_processes, self._refresh_tasks, self._refresh_errors,
                        self._refresh_resources, self._refresh_integrity):
            try:
                section()
            except Exception:  # noqa: BLE001 - one broken section must not blank the others
                log.debug("diagnostics section failed", exc_info=True)
        self.updated.setText(f"Updated {time.strftime('%H:%M:%S')}")

    def _refresh_processes(self) -> None:
        metrics = self.hardware_metrics()
        desktop = _desktop_status()
        runtime = self.runtime_status()
        server = self.server_status()
        training = self.training_status()
        rows: list[list[Any]] = []
        colors: list[str | None] = []
        rows.append(["Desktop", "running", desktop.get("pid"), human_duration(desktop.get("uptime_s")),
                     human_bytes(desktop.get("rss")), f"{desktop.get('threads', '?')} threads, "
                                                      f"Noelle {__version__}"])
        colors.append(None)
        details = []
        for key, text in (("restarts", "restarts"), ("consecutive_crashes", "consecutive crashes"),
                          ("pending_requests", "pending requests")):
            if runtime.get(key) is not None:
                details.append(f"{runtime[key]} {text}")
        if runtime.get("circuit_open"):
            details.append("auto-restart paused")
        if runtime.get("next_restart_in_s") is not None:
            details.append(f"restart in {float(runtime['next_restart_in_s']):.0f} s")
        crash = runtime.get("last_crash")
        if isinstance(crash, dict) and crash:
            details.append(f"last crash {crash.get('noelle_code') or crash.get('code') or ''}: "
                           f"{redact_secrets(str(crash.get('diagnosis') or ''))[:120]}")
        for key in ("worker_version", "protocol_version"):
            if runtime.get(key):
                details.append(f"{key.replace('_', ' ')} {runtime[key]}")
        state = str(runtime.get("state") or "unknown")
        rows.append(["Runtime", state, runtime.get("pid") or "—", human_duration(runtime.get("uptime_s")),
                     human_bytes(getattr(metrics, "worker_rss", None)), ", ".join(details)])
        colors.append(theme.DANGER if state in ("crashed", "failed", "unresponsive")
                      else theme.WARNING if state in ("reconnecting", "restarting", "starting", "warming") else None)
        children = getattr(metrics, "worker_children_rss", None)
        if children:
            rows.append(["Runtime helpers", "", "", "", human_bytes(children), "llama-server, voice bridge, …"])
            colors.append(None)
        rows.append(["API server", str(server.get("state") or "unknown"), server.get("pid") or "—", "", "",
                     f"port {server['port']}" if server.get("port") else ""])
        colors.append(theme.DANGER if server.get("state") == "error" else None)
        runs = training.get("active_runs") or []
        rows.append(["Training", str(training.get("state")), "", "", "",
                     ", ".join(runs) if runs else "no active runs"])
        colors.append(None)
        _set_rows(self.process_table, rows, colors)

    def _refresh_tasks(self) -> None:
        active = self.active_tasks()
        ids = tuple(str(_get(task, "id")) for task in active)
        rows = []
        for task in active:
            progress = _get(task, "progress")
            rows.append([_get(task, "kind"), _get(task, "title"), _state(task),
                         f"{float(progress) * 100:.0f}%" if progress is not None else "",
                         human_duration(_task_duration(task)), ""])
        if ids != self._active_ids:
            self.active_table.setRowCount(0)
        _set_rows(self.active_table, rows)
        if ids != self._active_ids:
            for row, task_id in enumerate(ids):
                cancel = button("Cancel", None, "ghost")
                cancel.setProperty("task_id", task_id)
                cancel.clicked.connect(lambda _checked=False, tid=task_id: self.cancel_task(tid))
                self.active_table.setCellWidget(row, 5, cancel)
            self._active_ids = ids
        recent = self.recent_tasks(50)
        rows, colors = [], []
        for task in recent:
            state = _state(task)
            error = _get(task, "error") or {}
            message = (error.get("message") if isinstance(error, dict) else None) or _get(task, "message") or ""
            rows.append([_get(task, "kind"), _get(task, "title"), state, human_duration(_task_duration(task)),
                         _task_code(task), redact_secrets(str(message))[:200]])
            colors.append(theme.DANGER if state in ("failed", "interrupted") else None)
        _set_rows(self.recent_table, rows, colors)

    def _refresh_errors(self) -> None:
        rows = [[entry.get("ts", ""), entry.get("noelle_code") or "", entry.get("logger", ""),
                 entry.get("message", ""), entry.get("hint", "")] for entry in self.errors()]
        _set_rows(self.errors_table, rows)

    def _refresh_resources(self) -> None:
        text = self.resources_text()
        if text != self._resources_text:
            self._resources_text = text
            self.resources_view.setPlainText(text)

    def _refresh_integrity(self) -> None:
        findings = self.integrity_findings()
        rows = [[f.get("severity") or "", f.get("code") or "", f.get("title") or "", f.get("detail") or ""]
                for f in findings]
        colors = [theme.DANGER if str(f.get("severity")).lower() in ("error", "critical") else
                  theme.WARNING if str(f.get("severity")).lower() == "warning" else None for f in findings]
        _set_rows(self.integrity_table, rows, colors)

    def resources_text(self) -> str:
        lines: list[str] = []
        metrics = self.hardware_metrics()
        if metrics is not None:
            lines.append("Memory")
            lines.append(f"  desktop RSS        {human_bytes(getattr(metrics, 'app_rss', None))}")
            lines.append(f"  runtime RSS        {human_bytes(getattr(metrics, 'worker_rss', None))}")
            lines.append(f"  runtime helpers    {human_bytes(getattr(metrics, 'worker_children_rss', None))}")
            lines.append(f"  accelerator alloc  {human_bytes(getattr(metrics, 'worker_allocated', None))}")
            lines.append(f"  system RAM used    {human_bytes(getattr(metrics, 'ram_used', None))} of "
                         f"{human_bytes(getattr(metrics, 'ram_total', None))}")
            lines.append("")
            lines.append("Disk")
            lines.append(f"  data folder        {human_bytes(getattr(metrics, 'disk_free', None))} free of "
                         f"{human_bytes(getattr(metrics, 'disk_total', None))}")
            lines.append(f"  model cache        {human_bytes(getattr(metrics, 'hf_cache_free', None))} free of "
                         f"{human_bytes(getattr(metrics, 'hf_cache_total', None))}")
            if getattr(metrics, "disk_low", False):
                lines.append("  LOW DISK SPACE: downloads, training and exports may fail")
            lines.append("")
        summary = self.resources_summary()
        if summary:
            peaks = summary.get("peaks") or {}
            lines.append(f"Resource history ({summary.get('samples', 0)} samples)")
            for key in ("app_rss", "worker_rss", "worker_children_rss", "accel_allocated"):
                if key in peaks:
                    lines.append(f"  peak {key:<20} {human_bytes(peaks[key])}")
            points = summary.get("worker_idle_points") or []
            if points:
                lines.append("  runtime idle RSS   " + " -> ".join(human_bytes(p.get("rss")) for p in points[-8:]))
            warnings = summary.get("warnings") or []
            lines.append("  leak warnings      " + ("none" if not warnings else ""))
            lines.extend(f"    ! {warning}" for warning in warnings)
        else:
            lines.append("Resource history: not recording")
        watchdog = (getattr(self.ctx, "extras", None) or {}).get("ui_watchdog")
        stalls = _call(watchdog, "summary") if watchdog is not None else None
        if isinstance(stalls, dict):
            lines += ["", f"UI stalls: {stalls.get('stalls', 0)} (longest {stalls.get('longest_s', 0):.1f} s, "
                          f"threshold {stalls.get('threshold_s', 0):.1f} s)"]
        return "\n".join(lines)

    # ------------------------------------------------------------------ actions
    def cancel_task(self, task_id: str) -> None:
        registry = self.registry()
        if _call(registry, "cancel", task_id, default=False) is not False:
            self.status.setText(f"Cancellation requested for task {task_id}.")
        self.refresh()

    def open_logs_folder(self) -> None:
        folder = paths.logs_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def restart_runtime(self) -> None:
        runtime = getattr(self.ctx, "runtime", None)
        if _call(runtime, "restart", default=False) is not False:
            self.status.setText("Runtime restart requested.")
        else:
            self.status.setText("The runtime cannot be restarted from here.")

    def summary_text(self) -> str:
        status = self.process_status()
        desktop, runtime, server = status["desktop"], status["runtime"], status["server"]
        lines = [f"Noelle {__version__} diagnostics — {time.strftime('%Y-%m-%d %H:%M:%S')}",
                 f"Desktop: pid {desktop.get('pid')}, up {human_duration(desktop.get('uptime_s'))}, "
                 f"RSS {human_bytes(desktop.get('rss'))}",
                 f"Runtime: {runtime.get('state')}, pid {runtime.get('pid') or '—'}, "
                 f"up {human_duration(runtime.get('uptime_s'))}, restarts {runtime.get('restarts', 0)}"
                 + (", auto-restart paused" if runtime.get("circuit_open") else ""),
                 f"API server: {server.get('state')}" + (f" :{server['port']}" if server.get("port") else ""),
                 f"Training: {len(status['training'].get('active_runs') or [])} active run(s)"]
        active = self.active_tasks()
        lines.append(f"Active tasks: {len(active)}")
        lines += [f"  - {_get(t, 'kind')} {_get(t, 'title') or ''} [{_state(t)}]" for t in active[:20]]
        failed = [t for t in self.recent_tasks(50) if _state(t) in ("failed", "interrupted")]
        lines.append(f"Recent failed tasks: {len(failed)}")
        lines += [f"  - {_get(t, 'kind')} {_task_code(t)}" for t in failed[:10]]
        errors = self.errors(50)
        lines.append(f"Recent errors: {len(errors)}")
        lines += [f"  - {e.get('ts')} {e.get('noelle_code') or '-'} {e.get('message', '')[:160]}" for e in errors[:10]]
        resources = self.resources_summary()
        warnings = resources.get("warnings") or []
        lines.append(f"Leak warnings: {len(warnings)}")
        lines += [f"  - {w}" for w in warnings]
        metrics = self.hardware_metrics()
        if metrics is not None and getattr(metrics, "disk_free", None) is not None:
            lines.append(f"Disk: {human_bytes(metrics.disk_free)} free of {human_bytes(metrics.disk_total)}"
                         + (" (LOW)" if getattr(metrics, "disk_low", False) else ""))
        if "ui_watchdog" in status:
            lines.append(f"UI stalls: {status['ui_watchdog'].get('stalls', 0)}")
        lines.append(f"Integrity findings: {len(self.integrity_findings())}")
        return redact_secrets("\n".join(lines))

    def copy_summary(self) -> None:
        QGuiApplication.clipboard().setText(self.summary_text())
        self.status.setText("Summary copied to the clipboard.")

    def report_kwargs(self) -> dict[str, Any]:
        """Everything :func:`diagnostics.build_report` needs, collected on the GUI thread."""
        runtime = getattr(self.ctx, "runtime", None)
        tasks = [*self.active_tasks(), *self.recent_tasks(50)]
        return {
            "settings": getattr(self.ctx, "settings", None),
            "loaded_models": list(_attr(runtime, "loaded_models", None) or []),
            "runtime_caps": dict(_attr(runtime, "runtime_caps", None) or {}),
            "tasks": tasks,
            "recent_errors": logging_setup.recent_errors(200),
            "process_status": self.process_status(),
            "integrity": self.integrity_findings(),
            "resources": self.resources_summary() or None,
            "description": "Exported from the diagnostics page.",
        }

    def default_export_path(self) -> Path:
        return paths.exports_dir() / f"noelle-diagnostics-{time.strftime('%Y%m%d-%H%M%S')}.zip"

    def export_report(self, target: Path | str, *, background: bool = False,
                      on_done: Callable[[Path], None] | None = None) -> Path | None:
        """Build the report at ``target`` (synchronously unless ``background``)."""
        from noelle.app.services import diagnostics

        kwargs = self.report_kwargs()
        if not background:
            path = diagnostics.build_report(target, **kwargs)
            self._exported(path)
            if on_done:
                on_done(path)
            return path
        from noelle.app.services.task_runner import runner

        self.export_btn.setEnabled(False)
        self.status.setText("Building the diagnostics report…")

        def finished(path: Path) -> None:
            self._exported(path)
            if on_done:
                on_done(path)

        runner().submit(diagnostics.build_report, target, **kwargs, on_result=finished,
                        on_error=self._export_failed, on_finished=lambda: self._enable_export())
        return None

    def _enable_export(self) -> None:
        if widget_alive(self):
            self.export_btn.setEnabled(True)

    def _exported(self, path: Path) -> None:
        self.last_export = Path(path)
        if widget_alive(self):
            self.status.setText(f"Saved to {path}. Review it before sharing; Noelle did not upload anything.")
        toast = getattr(self.ctx, "toast", None)
        if callable(toast):
            try:
                toast("Diagnostics report saved", "success")
            except Exception:  # noqa: BLE001
                pass

    def _export_failed(self, message: str) -> None:
        if widget_alive(self):
            self.status.setText(f"The report could not be saved: {redact_secrets(str(message))}")

    def _export_clicked(self) -> None:
        default = self.default_export_path()
        try:
            default.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        target, _ = QFileDialog.getSaveFileName(self, "Export diagnostics report", str(default), "Zip (*.zip)")
        if target:
            self.export_report(target, background=True)


_instance: DiagnosticsDialog | None = None


def open_diagnostics(ctx: Any, parent: QWidget | None = None) -> DiagnosticsDialog:
    """Show the diagnostics dialog, reusing the existing one when it is still alive."""
    global _instance
    dialog = _instance
    if dialog is None or not widget_alive(dialog) or dialog.ctx is not ctx:
        dialog = DiagnosticsDialog(ctx, parent)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        _instance = dialog
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
