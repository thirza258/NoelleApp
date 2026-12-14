"""Small QPainter charts for the Labs page (no chart dependency): line curves and a two-sample histogram."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from noelle.app import theme
from noelle.app.i18n import tr


def series_colors() -> list[str]:
    """Categorical colours of the active palette (read at paint time: the palette is chosen at start-up)."""
    return [theme.ACCENT, theme.INFO, theme.SUCCESS, theme.DANGER, theme.WARNING] + list(theme.AVATAR_COLORS)


def pct(value: float) -> str:
    return f"{value * 100:.0f}%"


class _Chart(QWidget):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self.setMinimumSize(260, 210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(360, 240)

    def _font(self, size: int, bold: bool = False) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(size)
        if bold:
            font.setWeight(QFont.Weight.DemiBold)
        return font

    def _frame(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(self._font(12, bold=True))
        painter.setPen(QColor(theme.TEXT_2))
        painter.drawText(QRectF(8, 4, self.width() - 16, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         self.title)

    def _empty(self, painter: QPainter) -> None:
        painter.setFont(self._font(12))
        painter.setPen(QColor(theme.TEXT_FAINT))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                         tr("labs_charts.run_the_lab_to_see_this_chart", "Run the lab to see this chart."))

    def _legend(self, painter: QPainter, entries: Sequence[tuple[str, str]], top: float) -> None:
        painter.setFont(self._font(11))
        metrics = QFontMetrics(painter.font())
        x, y = 12.0, top
        for name, color in entries:
            text = metrics.elidedText(name, Qt.TextElideMode.ElideRight, 200)
            width = 14 + metrics.horizontalAdvance(text) + 14
            if x + width > self.width() - 8 and x > 12:
                x, y = 12.0, y + 16
            painter.fillRect(QRectF(x, y + 3, 9, 9), QColor(color))
            painter.setPen(QColor(theme.TEXT_MUTED))
            painter.drawText(QRectF(x + 13, y, width, 15), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
            x += width

    def _legend_height(self, names: Sequence[str]) -> float:
        metrics = QFontMetrics(self._font(11))
        rows, x = 1, 12.0
        for name in names:
            width = 28 + metrics.horizontalAdvance(metrics.elidedText(name, Qt.TextElideMode.ElideRight, 200))
            if x + width > self.width() - 8 and x > 12:
                rows, x = rows + 1, 12.0
            x += width
        return rows * 16.0


class LineChart(_Chart):
    """One line per series over ``[(x, y), ...]``; y is a 0-1 share drawn as a percentage."""

    def __init__(self, title: str, x_label: str, y_label: str, *, log_x: bool = False,
                 x_format: Callable[[float], str] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(title, parent)
        self.x_label = x_label
        self.y_label = y_label
        self.log_x = log_x
        self.x_format = x_format or (lambda value: f"{value:g}")
        self.series: list[tuple[str, list[tuple[float, float]]]] = []

    def set_series(self, series: Sequence[tuple[str, Sequence[tuple[float, float]]]]) -> None:
        cleaned = []
        for name, points in series:
            usable = sorted((float(x), float(y)) for x, y in points
                            if x is not None and y is not None and (not self.log_x or float(x) > 0))
            if usable:
                cleaned.append((str(name), usable))
        self.series = cleaned
        self.update()

    def _x_ticks(self, low: float, high: float) -> list[float]:
        if self.log_x:
            values = sorted({x for _name, points in self.series for x, _y in points})
            if len(values) > 8:
                step = math.ceil(len(values) / 8)
                values = values[::step] + ([values[-1]] if values[-1] not in values[::step] else [])
            return values
        if high <= low:
            return [low]
        return [low + (high - low) * i / 4 for i in range(5)]

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        try:
            self._frame(painter)
            if not self.series:
                self._empty(painter)
                return
            colors = series_colors()
            names = [name for name, _points in self.series]
            legend_h = self._legend_height(names)
            plot = QRectF(46, 30, max(20.0, self.width() - 46 - 14), max(20.0, self.height() - 30 - 40 - legend_h))
            xs = [x for _n, points in self.series for x, _y in points]
            low, high = min(xs), max(xs)
            if self.log_x:
                low, high = math.log10(low), math.log10(high)
            if high <= low:
                low, high = low - 0.5, high + 0.5

            def px(x: float) -> float:
                value = math.log10(x) if self.log_x else x
                return plot.left() + (value - low) / (high - low) * plot.width()

            def py(y: float) -> float:
                return plot.bottom() - max(0.0, min(1.0, y)) * plot.height()

            painter.setFont(self._font(10))
            grid = QPen(QColor(theme.BORDER), 1)
            for i in range(5):
                y = i / 4
                painter.setPen(grid)
                painter.drawLine(QPointF(plot.left(), py(y)), QPointF(plot.right(), py(y)))
                painter.setPen(QColor(theme.TEXT_FAINT))
                painter.drawText(QRectF(0, py(y) - 7, plot.left() - 6, 14),
                                 Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, pct(y))
            for tick in self._x_ticks(min(xs), max(xs)):
                x = px(tick)
                painter.setPen(QColor(theme.TEXT_FAINT))
                painter.drawText(QRectF(x - 24, plot.bottom() + 3, 48, 14), Qt.AlignmentFlag.AlignCenter,
                                 self.x_format(tick))
            painter.drawText(QRectF(plot.left(), plot.bottom() + 16, plot.width(), 14), Qt.AlignmentFlag.AlignCenter,
                             tr("labs_charts.axis_caption", "{x_label}   ·   y: {y_label}",
                                x_label=self.x_label, y_label=self.y_label))
            for index, (_name, points) in enumerate(self.series):
                color = QColor(colors[index % len(colors)])
                pen = QPen(color, 2)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                path = QPainterPath()
                for n, (x, y) in enumerate(points):
                    point = QPointF(px(x), py(y))
                    if n == 0:
                        path.moveTo(point)
                    else:
                        path.lineTo(point)
                painter.drawPath(path)
                painter.setBrush(color)
                for x, y in points:
                    painter.drawEllipse(QPointF(px(x), py(y)), 2.5, 2.5)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            self._legend(painter, [(name, colors[i % len(colors)]) for i, name in enumerate(names)],
                         plot.bottom() + 35)
        finally:
            painter.end()


class HistogramChart(_Chart):
    """Two (or more) samples over shared bins, each drawn as its share of the sample (overlaid bars)."""

    def __init__(self, title: str, x_label: str, parent: QWidget | None = None) -> None:
        super().__init__(title, parent)
        self.x_label = x_label
        self.edges: list[float] = []
        self.series: list[tuple[str, list[int], str]] = []

    def set_data(self, edges: Sequence[float], series: Sequence[tuple[str, Sequence[int], str]]) -> None:
        self.edges = [float(e) for e in edges]
        bins = max(0, len(self.edges) - 1)
        self.series = [(str(name), [int(c) for c in counts][:bins], color) for name, counts, color in series
                       if sum(int(c) for c in counts) > 0]
        self.update()

    def visible_bins(self) -> tuple[int, int]:
        """First and last bin (inclusive) holding data, padded by one bin."""
        used = [i for _name, counts, _color in self.series for i, count in enumerate(counts) if count]
        if not used:
            return 0, max(0, len(self.edges) - 2)
        return max(0, min(used) - 1), min(len(self.edges) - 2, max(used) + 1)

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        try:
            self._frame(painter)
            if not self.series or len(self.edges) < 2:
                self._empty(painter)
                return
            first, last = self.visible_bins()
            names = [f"{name} ({sum(counts):,})" for name, counts, _c in self.series]
            legend_h = self._legend_height(names)
            plot = QRectF(46, 30, max(20.0, self.width() - 46 - 14), max(20.0, self.height() - 30 - 40 - legend_h))
            shares = [[c / max(1, sum(counts)) for c in counts] for _n, counts, _c in self.series]
            top = max(max(s[first:last + 1] or [0.0]) for s in shares) or 1.0
            top = min(1.0, math.ceil(top * 10) / 10)
            span = last - first + 1
            width = plot.width() / span
            painter.setFont(self._font(10))
            grid = QPen(QColor(theme.BORDER), 1)
            for i in range(5):
                value = top * i / 4
                y = plot.bottom() - (value / top) * plot.height()
                painter.setPen(grid)
                painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
                painter.setPen(QColor(theme.TEXT_FAINT))
                painter.drawText(QRectF(0, y - 7, plot.left() - 6, 14),
                                 Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, pct(value))
            for (_name, _counts, color), share in zip(self.series, shares):
                fill = QColor(color)
                fill.setAlpha(150)
                for b in range(first, last + 1):
                    height = (share[b] / top) * plot.height() if b < len(share) else 0.0
                    if height <= 0:
                        continue
                    x = plot.left() + (b - first) * width
                    painter.fillRect(QRectF(x + 1, plot.bottom() - height, max(1.0, width - 2), height), fill)
            step = max(1, math.ceil(span / 5))
            painter.setPen(QColor(theme.TEXT_FAINT))
            for b in range(first, last + 2, step):
                x = plot.left() + (b - first) * width
                painter.drawText(QRectF(x - 24, plot.bottom() + 3, 48, 14), Qt.AlignmentFlag.AlignCenter,
                                 f"{self.edges[b]:.2f}")
            painter.drawText(QRectF(plot.left(), plot.bottom() + 16, plot.width(), 14), Qt.AlignmentFlag.AlignCenter,
                             tr("labs_charts.axis_caption_share", "{x_label}   ·   y: share of each group",
                                x_label=self.x_label))
            self._legend(painter, [(name, color) for name, (_n, _c, color) in zip(names, self.series)],
                         plot.bottom() + 35)
        finally:
            painter.end()
