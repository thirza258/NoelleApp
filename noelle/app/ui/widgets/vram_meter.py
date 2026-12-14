"""Bottom status bar: runtime state, GPU/VRAM, RAM, CPU and disk telemetry."""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QWidget

from noelle.app import icons, theme
from noelle.app.ui.widgets.common import button, label
from noelle.runtime.preflight import format_bytes
from noelle.app.i18n import tr

# state -> (text, theme token name). Colours are looked up when shown, so a theme switch applies.
STATE_STYLE = {
    "stopped": (tr("vram_meter.state_stopped", "Runtime idle"), "TEXT_FAINT"),
    "starting": (tr("vram_meter.state_starting", "Starting runtime…"), "WARNING"),
    "warming": (tr("vram_meter.state_warming", "Runtime warming up…"), "WARNING"),
    "ready": (tr("vram_meter.state_ready", "Runtime ready"), "SUCCESS"),
    "reconnecting": (tr("vram_meter.state_reconnecting", "Reconnecting to runtime…"), "WARNING"),
    "restarting": (tr("vram_meter.state_restarting", "Restarting runtime…"), "WARNING"),
    "crashed": (tr("vram_meter.state_crashed", "Runtime crashed"), "DANGER"),
    "unresponsive": (tr("vram_meter.state_unresponsive", "Runtime not responding"), "DANGER"),
    "failed": (tr("vram_meter.state_failed", "Runtime stopped after repeated crashes"), "DANGER"),
}
# Kept for compatibility: (text, colour at import time).
STATE_TEXT = {state: (text, getattr(theme, token)) for state, (text, token) in STATE_STYLE.items()}
RESTART_VISIBLE = ("crashed", "unresponsive", "stopped", "failed")


def level_color(fraction: float) -> str:
    if fraction >= 0.9:
        return theme.DANGER
    if fraction >= 0.7:
        return theme.WARNING
    return theme.SUCCESS


class MeterBar(QWidget):
    def __init__(self, width: int = 72, height: int = 6) -> None:
        super().__init__()
        self._fraction = 0.0
        self._marker: float | None = None
        self.setFixedSize(width, height)

    def set_fraction(self, fraction: float, marker: float | None = None) -> None:
        self._fraction = max(0.0, min(fraction, 1.0))
        self._marker = marker
        self.update()

    def paintEvent(self, _event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect())
        radius = rect.height() / 2
        track = QPainterPath()
        track.addRoundedRect(rect, radius, radius)
        painter.fillPath(track, QColor(theme.SURFACE_4))
        if self._fraction > 0:
            fill = QPainterPath()
            fill.addRoundedRect(QRectF(rect.x(), rect.y(), max(rect.width() * self._fraction, rect.height()),
                                       rect.height()), radius, radius)
            painter.fillPath(fill, QColor(level_color(self._fraction)))
        if self._marker is not None:
            x = rect.x() + rect.width() * max(0.0, min(self._marker, 1.0))
            painter.setPen(QColor(theme.TEXT_2))
            painter.drawLine(int(x), 0, int(x), int(rect.height()))


class Meter(QWidget):
    """Caption + bar + value, e.g. ``VRAM ▓▓▓░░ 3.1 / 12.7 GB``."""

    def __init__(self, caption: str, icon_name: str | None = None, bar_width: int = 72) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        if icon_name:
            art = QLabel()
            art.setPixmap(icons.pixmap(icon_name, theme.TEXT_FAINT, 13))
            layout.addWidget(art)
        self.caption = label(caption, "faint")
        layout.addWidget(self.caption)
        self.bar = MeterBar(bar_width)
        layout.addWidget(self.bar, 0, Qt.AlignmentFlag.AlignVCenter)
        self.value = label("—", "faint")
        layout.addWidget(self.value)

    def set(self, used: float | None, total: float | None, text: str | None = None, marker: float | None = None) -> None:
        if used is None or not total:
            self.bar.set_fraction(0)
            self.value.setText(text or "—")
            return
        self.bar.set_fraction(used / total, marker)
        self.value.setText(text or f"{format_bytes(used)} / {format_bytes(total)}")


class _ClickableState(QWidget):
    """The state dot + text; a click asks for the diagnostics page."""

    clicked = Signal()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class TelemetryBar(QFrame):
    restart_requested = Signal()
    server_clicked = Signal()
    diagnostics_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusBar")
        self.setFixedHeight(32)
        self._state = "stopped"
        self._restart_deadline: float | None = None
        self._countdown = QTimer(self)
        self._countdown.setInterval(500)
        self._countdown.timeout.connect(self._refresh_countdown)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(16)
        self.state_area = _ClickableState()
        self.state_area.setCursor(Qt.CursorShape.PointingHandCursor)
        self.state_area.setToolTip(tr("vram_meter.open_diagnostics", "Open diagnostics"))
        self.state_area.clicked.connect(self.diagnostics_requested)
        state_layout = QHBoxLayout(self.state_area)
        state_layout.setContentsMargins(0, 0, 0, 0)
        state_layout.setSpacing(16)
        self.state_dot = QLabel("●")
        state_layout.addWidget(self.state_dot)
        self.state_text = label(tr("vram_meter.runtime_stopped", "Runtime stopped"), "faint")
        state_layout.addWidget(self.state_text)
        layout.addWidget(self.state_area)
        self.restart_btn = button(tr("vram_meter.restart", "Restart"), "refresh", "ghost")
        self.restart_btn.setStyleSheet("QPushButton { padding: 2px 8px; }")
        self.restart_btn.clicked.connect(self.restart_requested)
        self.restart_btn.hide()
        layout.addWidget(self.restart_btn)
        self.models_text = label("", "faint")
        layout.addWidget(self.models_text)
        layout.addStretch(1)
        self.gpu_name = label("", "faint")
        layout.addWidget(self.gpu_name)
        self.gpu_util = label("", "faint")
        layout.addWidget(self.gpu_util)
        self.vram = Meter("VRAM", "cpu")
        layout.addWidget(self.vram)
        self.ram = Meter("RAM", None, 56)
        layout.addWidget(self.ram)
        self.cpu = label(tr("vram_meter.cpu", "CPU —"), "faint")
        layout.addWidget(self.cpu)
        self.disk = label("", "faint")
        self.disk.hide()
        layout.addWidget(self.disk)
        self.server = button(tr("vram_meter.api_off", "API off"), "server", "ghost")
        self.server.setStyleSheet("QPushButton { padding: 2px 8px; color: %s; }" % theme.TEXT_FAINT)
        self.server.clicked.connect(self.server_clicked)
        layout.addWidget(self.server)

    # ------------------------------------------------------------------ runtime state
    @property
    def runtime_state(self) -> str:
        return self._state

    def set_runtime_state(self, state: str) -> None:
        self._state = state
        if state != "restarting":
            self._restart_deadline = None
            self._countdown.stop()
        self._render_state()
        self.restart_btn.setVisible(state in RESTART_VISIBLE)
        self.restart_btn.setText(tr("vram_meter.start", "Start") if state == "stopped" else tr("vram_meter.restart", "Restart"))

    def set_restart_countdown(self, seconds: float | None) -> None:
        """Show "Restarting runtime in N s…" while the state is ``restarting`` (None clears the countdown).

        The bar counts down by itself; call again when the supervisor reschedules.
        """
        if seconds is None:
            self._restart_deadline = None
            self._countdown.stop()
        else:
            self._restart_deadline = time.monotonic() + max(0.0, float(seconds))
            self._countdown.start()
        self._render_state()

    def _remaining_s(self) -> int | None:
        if self._restart_deadline is None:
            return None
        return max(0, int(round(self._restart_deadline - time.monotonic())))

    def _refresh_countdown(self) -> None:
        if self._state != "restarting" or self._restart_deadline is None:
            self._countdown.stop()
            return
        self._render_state()
        if self._remaining_s() == 0:
            self._countdown.stop()

    def _render_state(self) -> None:
        text, token = STATE_STYLE.get(self._state, (self._state, "TEXT_FAINT"))
        remaining = self._remaining_s()
        if self._state == "restarting" and remaining is not None:
            text = (tr("vram_meter.restarting_in", "Restarting runtime in {seconds} s…", seconds=remaining)
                    if remaining > 0 else tr("vram_meter.state_restarting", "Restarting runtime…"))
        color = getattr(theme, token, theme.TEXT_FAINT)
        self.state_text.setText(text)
        self.state_dot.setStyleSheet(f"color: {color}; font-size: 10px;")

    # ------------------------------------------------------------------ disk
    def set_disk(self, free: int | None, total: int | None = None, *, low: bool = False,
                 tooltip: str | None = None) -> None:
        """Compact free-space indicator for the data root (warning colour when low)."""
        if free is None:
            self.disk.hide()
            return
        self.disk.setText(tr("vram_meter.disk_format_bytes_free", "Disk {format_bytes} free", format_bytes=format_bytes(free)))
        color = theme.WARNING if low else theme.TEXT_FAINT
        self.disk.setStyleSheet(f"color: {color};")
        self.disk.setProperty("low", bool(low))
        if tooltip is None:
            tooltip = (tr("vram_meter.free_space_of", "Free space: {free} of {total}", free=format_bytes(free),
                          total=format_bytes(total)) if total
                       else tr("vram_meter.free_space", "Free space: {free}", free=format_bytes(free)))
            if low:
                tooltip += "\n" + tr("vram_meter.low_disk_space", "Low disk space: downloads, training and exports may fail.")
        self.disk.setToolTip(tooltip)
        self.disk.show()

    def set_server_state(self, state: str, port: int | None) -> None:
        if state == "running" and port:
            self.server.setText(tr("vram_meter.api_port", "API :{port}", port=port))
            self.server.setStyleSheet("QPushButton { padding: 2px 8px; color: %s; }" % theme.SUCCESS)
        else:
            self.server.setText({"starting": tr("vram_meter.api_starting", "API starting…"),
                                 "error": tr("vram_meter.api_error", "API error")}.get(state, tr("vram_meter.api_off",
                                                                                                "API off")))
            color = theme.DANGER if state == "error" else theme.TEXT_FAINT
            self.server.setStyleSheet("QPushButton { padding: 2px 8px; color: %s; }" % color)

    def update_metrics(self, metrics: Any) -> None:
        self.gpu_name.setText(metrics.gpu.name)
        self.gpu_util.setText(tr("vram_meter.gpu_gpu_util_0f", "GPU {gpu_util:.0f}%", gpu_util=metrics.gpu_util) if metrics.gpu_util is not None else "")
        total = metrics.vram_total
        used = metrics.vram_used
        marker = (metrics.budget_usable / total) if (metrics.budget_usable and total) else None
        if metrics.gpu.kind == "cpu":
            self.vram.set(None, None, tr("vram_meter.cpu_mode", "CPU mode"))
        else:
            self.vram.set(used, total, marker=marker)
            tip = [tr("vram_meter.accelerator_memory_in_use", "Accelerator memory in use: {size}",
                      size=format_bytes(used))]
            if metrics.worker_allocated is not None:
                tip.append(tr("vram_meter.allocated_by_models", "Allocated by models: {size}",
                              size=format_bytes(metrics.worker_allocated)))
            if metrics.worker_peak is not None:
                tip.append(tr("vram_meter.peak_since_reset", "Peak since last reset: {size}",
                              size=format_bytes(metrics.worker_peak)))
            if metrics.budget_usable:
                tip.append(tr("vram_meter.usable_budget", "Usable budget (after headroom): {size}",
                              size=format_bytes(metrics.budget_usable)))
            self.vram.setToolTip("\n".join(tip))
        self.ram.set(metrics.ram_used, metrics.ram_total)
        self.cpu.setText(tr("vram_meter.cpu_cpu_percent_0f", "CPU {cpu_percent:.0f}%", cpu_percent=metrics.cpu_percent))
        loaded = metrics.loaded_models
        if loaded:
            self.models_text.setText("· " + (tr("vram_meter.one_model_loaded", "1 model loaded") if len(loaded) == 1
                                             else tr("vram_meter.models_loaded", "{count} models loaded",
                                                     count=len(loaded))))
            self.models_text.setToolTip("\n".join(f"{m['model_id']} ({m['precision']}, {format_bytes(m['memory_bytes'])})"
                                                  for m in loaded))
        else:
            self.models_text.setText("")
        free = getattr(metrics, "disk_free", None)
        if free is not None:
            lines = [tr("vram_meter.data_folder_free", "Data folder: {free} free of {total}", free=format_bytes(free),
                        total=format_bytes(getattr(metrics, 'disk_total', None)))]
            cache_free = getattr(metrics, "hf_cache_free", None)
            if cache_free is not None:
                lines.append(tr("vram_meter.model_cache_free", "Model cache: {free} free of {total}",
                                free=format_bytes(cache_free),
                                total=format_bytes(getattr(metrics, 'hf_cache_total', None))))
            low = bool(getattr(metrics, "disk_low", False))
            if low:
                lines.append(tr("vram_meter.low_disk_space", "Low disk space: downloads, training and exports may fail."))
            self.set_disk(free, getattr(metrics, "disk_total", None), low=low, tooltip="\n".join(lines))

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(1200, 32)
