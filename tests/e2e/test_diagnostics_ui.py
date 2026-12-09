"""Offscreen tests: TelemetryBar runtime states/countdown/disk and the diagnostics dialog with a fake context."""

from __future__ import annotations

import logging
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.e2e
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

GB = 1024**3


# ===================================================================== TelemetryBar
def test_telemetry_bar_new_runtime_states(qtbot: Any) -> None:
    from noelle.app import theme
    from noelle.app.ui.widgets.vram_meter import TelemetryBar

    bar = TelemetryBar()
    qtbot.addWidget(bar)
    bar.show()
    bar.set_runtime_state("reconnecting")
    assert bar.state_text.text() == "Reconnecting to runtime…" and theme.WARNING in bar.state_dot.styleSheet()
    assert not bar.restart_btn.isVisible()
    bar.set_runtime_state("failed")
    assert bar.state_text.text() == "Runtime stopped after repeated crashes"
    assert theme.DANGER in bar.state_dot.styleSheet() and bar.restart_btn.isVisible()
    assert bar.restart_btn.text() == "Restart"
    bar.set_runtime_state("stopped")
    assert bar.restart_btn.text() == "Start"
    bar.set_runtime_state("ready")
    assert bar.state_text.text() == "Runtime ready" and not bar.restart_btn.isVisible()


def test_telemetry_bar_restart_countdown(qtbot: Any) -> None:
    from noelle.app.ui.widgets.vram_meter import TelemetryBar

    bar = TelemetryBar()
    qtbot.addWidget(bar)
    bar.set_runtime_state("restarting")
    assert bar.state_text.text() == "Restarting runtime…"
    bar.set_restart_countdown(5)
    assert bar.state_text.text() == "Restarting runtime in 5 s…"
    bar.set_restart_countdown(1.2)
    qtbot.waitUntil(lambda: bar.state_text.text() == "Restarting runtime…", timeout=3000)
    bar.set_restart_countdown(30)
    bar.set_runtime_state("ready")  # a state change cancels the countdown
    assert bar.state_text.text() == "Runtime ready" and not bar._countdown.isActive()
    bar.set_runtime_state("restarting")
    assert bar.state_text.text() == "Restarting runtime…"
    bar.set_restart_countdown(None)
    assert bar.state_text.text() == "Restarting runtime…"


def test_telemetry_bar_disk_indicator_and_diagnostics_click(qtbot: Any) -> None:
    from PySide6.QtCore import Qt

    from noelle.app import theme
    from noelle.app.services.hardware_manager import GpuInfo, HardwareMetrics
    from noelle.app.ui.widgets.vram_meter import TelemetryBar

    bar = TelemetryBar()
    qtbot.addWidget(bar)
    bar.show()
    metrics = HardwareMetrics(timestamp=0, cpu_percent=5, cpu_count=8, ram_total=16 * GB, ram_used=8 * GB,
                              ram_available=8 * GB, gpu=GpuInfo("cpu", "CPU"), disk_free=120 * GB,
                              disk_total=500 * GB, hf_cache_free=40 * GB, hf_cache_total=1000 * GB)
    bar.update_metrics(metrics)
    assert bar.disk.isVisible() and bar.disk.text() == "Disk 120.0 GB free"
    assert "Model cache: 40.0 GB free" in bar.disk.toolTip() and theme.WARNING not in bar.disk.styleSheet()
    metrics.disk_free, metrics.disk_low = 3 * GB, True
    bar.update_metrics(metrics)
    assert theme.WARNING in bar.disk.styleSheet() and "Low disk space" in bar.disk.toolTip()
    old_style = SimpleNamespace(gpu=GpuInfo("cpu", "CPU"), gpu_util=None, vram_total=None, vram_used=None,
                                budget_usable=None, worker_allocated=None, worker_peak=None, ram_used=1,
                                ram_total=2, cpu_percent=1.0, loaded_models=[])
    bar.update_metrics(old_style)  # objects without the new fields still work
    with qtbot.waitSignal(bar.diagnostics_requested, timeout=1000):
        qtbot.mouseClick(bar.state_text, Qt.MouseButton.LeftButton)
    with qtbot.waitSignal(bar.diagnostics_requested, timeout=1000):
        qtbot.mouseClick(bar.state_dot, Qt.MouseButton.LeftButton)


# ===================================================================== DiagnosticsDialog
class FakeRegistry:
    def __init__(self) -> None:
        from noelle.tasks import TaskRegistry

        self.inner = TaskRegistry()
        self.cancelled: list[str] = []
        self.task = self.inner.create("download", "Download org/model", category="download")
        self.inner.mark_running(self.task.id)
        self.inner.update(self.task.id, progress=0.4)
        failed = self.inner.create("chat", "Chat", category="inference")
        self.inner.mark_running(failed.id)
        self.inner.fail(failed.id, "OOM", "out of memory")

    def active(self) -> list[Any]:
        return self.inner.active()

    def recent(self, limit: int = 100) -> list[Any]:
        return self.inner.recent(limit)

    def cancel(self, task_id: str) -> bool:
        self.cancelled.append(task_id)
        return self.inner.cancel(task_id)


class FakeRuntime:
    state = "restarting"
    pid = 4321
    loaded_models: list[Any] = []
    runtime_caps = {"torch": "2.9"}

    def __init__(self) -> None:
        self.restarts = 0

    def supervisor_status(self) -> dict[str, Any]:
        return {"state": "restarting", "pid": 4321, "uptime_s": 75.0, "restarts": 2, "consecutive_crashes": 1,
                "circuit_open": False, "next_restart_in_s": 4.0,
                "last_crash": {"code": "WORKER_CRASHED", "noelle_code": "NOELLE-RUNTIME-002",
                               "diagnosis": "killed (signal 9)", "at": 0.0},
                "protocol_version": 3, "worker_version": "1.6.2", "pending_requests": 0}

    def restart(self) -> None:
        self.restarts += 1


@pytest.fixture()
def fake_ctx() -> Any:
    from noelle.app.services.resource_monitor import ResourceMonitor, ResourceSample

    monitor = ResourceMonitor(sample_interval_s=0, idle_settle_s=0)
    monitor.add(ResourceSample(1.0, app_rss=300 * 1024**2, worker_rss=GB, worker_pid=4321))
    metrics = SimpleNamespace(app_rss=300 * 1024**2, worker_rss=GB, worker_children_rss=200 * 1024**2,
                              worker_allocated=GB, ram_used=8 * GB, ram_total=16 * GB, disk_free=3 * GB,
                              disk_total=500 * GB, hf_cache_free=3 * GB, hf_cache_total=500 * GB, disk_low=True)
    return SimpleNamespace(
        settings={"ui": {"theme": "dark"}, "providers": {"api_key": "do-not-export-me"}},
        runtime=FakeRuntime(), server=SimpleNamespace(state="running", port=8080), training=None,
        hardware=SimpleNamespace(latest=metrics), tasks=SimpleNamespace(registry=FakeRegistry()),
        extras={"resource_monitor": monitor,
                "integrity_findings": [{"code": "NOELLE-STORAGE-003", "severity": "warning",
                                        "title": "Registry recovered", "detail": "copy kept in backups"}]},
        toast=lambda *_a: None)


def _cells(table: Any) -> list[list[str]]:
    return [[(table.item(r, c).text() if table.item(r, c) else "") for c in range(table.columnCount())]
            for r in range(table.rowCount())]


def test_diagnostics_dialog_shows_sections_and_cancels(qtbot: Any, fake_ctx: Any) -> None:
    from noelle import logging_setup
    from noelle.app.ui.diagnostics_dialog import DiagnosticsDialog

    logging_setup.clear_recent_errors()
    logging_setup.configure_desktop_logging()
    try:
        logging.getLogger("noelle.ipc").error("lost the runtime", extra={"noelle_code": "NOELLE-IPC-001"})
        dialog = DiagnosticsDialog(fake_ctx)
        qtbot.addWidget(dialog)
        dialog.show()
        assert not dialog.isModal()
        processes = _cells(dialog.process_table)
        runtime = next(row for row in processes if row[0] == "Runtime")
        assert runtime[1] == "restarting" and runtime[2] == "4321" and "2 restarts" in runtime[5]
        assert "NOELLE-RUNTIME-002" in runtime[5]
        assert any(row[0] == "API server" and "8080" in row[5] for row in processes)
        assert any(row[0] == "Runtime helpers" for row in processes)
        active = _cells(dialog.active_table)
        assert active[0][0] == "download" and active[0][3] == "40%"
        recent = _cells(dialog.recent_table)
        assert recent[0][2] == "failed" and recent[0][4] == "NOELLE-GPU-001"
        errors = _cells(dialog.errors_table)
        assert errors[0][1] == "NOELLE-IPC-001" and "reconnects or restarts" in errors[0][4]
        assert "LOW DISK SPACE" in dialog.resources_view.toPlainText()
        assert _cells(dialog.integrity_table)[0][1] == "NOELLE-STORAGE-003"

        registry = fake_ctx.tasks.registry
        cancel = dialog.active_table.cellWidget(0, 5)
        assert cancel is not None
        cancel.click()
        assert registry.cancelled == [registry.task.id]

        dialog.restart_btn.click()
        assert fake_ctx.runtime.restarts == 1
        dialog.copy_btn.click()
        from PySide6.QtGui import QGuiApplication

        copied = QGuiApplication.clipboard().text()
        assert "Runtime: restarting, pid 4321" in copied and "Recent errors: 1" in copied
        assert dialog._timer.isActive()
        dialog.hide()
        assert not dialog._timer.isActive()
    finally:
        logging_setup.reset_logging()
        logging_setup.clear_recent_errors()


def test_diagnostics_dialog_exports_zip(qtbot: Any, fake_ctx: Any, tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtWidgets import QFileDialog

    from noelle.app.ui.diagnostics_dialog import DiagnosticsDialog

    dialog = DiagnosticsDialog(fake_ctx)
    qtbot.addWidget(dialog)
    path = dialog.export_report(tmp_path / "sync.zip")
    assert path is not None and path.exists()
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        summary = archive.read("summary.json").decode()
        blob = "".join(archive.read(n).decode("utf-8", errors="replace") for n in names)
    assert {"summary.json", "tasks.json", "integrity.json", "resources.json", "settings.json"} <= names
    assert '"restarting"' in summary and "do-not-export-me" not in blob

    target = tmp_path / "picked.zip"
    seen: dict[str, Any] = {}

    def fake_dialog(*args: Any) -> tuple[str, str]:
        seen["default"] = args[2]
        return str(target), "Zip (*.zip)"

    monkeypatch.setattr(QFileDialog, "getSaveFileName", fake_dialog)
    dialog._export_clicked()
    qtbot.waitUntil(lambda: dialog.last_export == target, timeout=10000)
    assert target.exists() and "Saved to" in dialog.status.text()
    assert seen["default"].startswith(str(tmp_path.parent)) or "exports" in seen["default"]


def test_diagnostics_dialog_tolerates_an_empty_context(qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtGui import QDesktopServices

    from noelle.app.ui import diagnostics_dialog
    from noelle.app.ui.diagnostics_dialog import open_diagnostics

    opened: list[Any] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    ctx = SimpleNamespace()
    dialog = open_diagnostics(ctx)
    qtbot.addWidget(dialog)
    try:
        assert open_diagnostics(ctx) is dialog  # one instance
        processes = _cells(dialog.process_table)
        assert any(row[0] == "Runtime" and row[1] == "unavailable" for row in processes)
        dialog.restart_btn.click()
        assert "cannot be restarted" in dialog.status.text()
        dialog.logs_btn.click()
        assert opened and opened[0].toLocalFile().endswith("logs")
        assert "Integrity findings: 0" in dialog.summary_text()
    finally:
        dialog.close()
        diagnostics_dialog._instance = None
