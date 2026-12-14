"""Break-even chart for the Decision Advisor (PRD §6.2), painted with QPainter (no chart library).

Shows two cost curves -- cloud API and local workstation -- from a
:class:`~noelle.services.cost_advisor.BreakEvenCurve`, marks the point where they cross and,
for the volume view, the projected monthly volume. The same facts are available as plain text
(:meth:`BreakEvenChart.summary_text`, also the tooltip and accessible description).
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from noelle.app import theme
from noelle.services.cost_advisor import DAYS, BreakEvenCurve
from noelle.app.i18n import tr

_FALLBACK = {"TEXT": "#ECECEC", "TEXT_MUTED": "#9D9D9D", "TEXT_FAINT": "#707070", "BORDER": "#353535",
             "INFO": "#5AA9F8", "SUCCESS": "#3DBE84", "ACCENT": "#FFC700", "SURFACE": "#232323"}


def _color(name: str, alpha: float | None = None) -> QColor:
    color = QColor(getattr(theme, name, "") or _FALLBACK.get(name, "#888888"))
    if not color.isValid():
        color = QColor(_FALLBACK.get(name, "#888888"))
    if alpha is not None:
        color.setAlphaF(alpha)
    return color


def format_money(value: float) -> str:
    value = float(value)
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    if abs(value) >= 10_000:
        return f"${value / 1000:.0f}k"
    if abs(value) >= 1000:
        return f"${value / 1000:.1f}k"
    return f"${value:,.0f}" if abs(value) >= 10 else f"${value:,.2f}"


def format_count(value: float) -> str:
    value = float(value)
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 1000:
        return f"{value / 1000:.0f}k"
    return f"{value:,.0f}"


def _nice_step(span: float, ticks: int = 4) -> float:
    """A round tick step (1, 2, 2.5 or 5 x 10^n) giving about ``ticks`` intervals over ``span``."""
    if span <= 0 or not math.isfinite(span):
        return 1.0
    raw = span / ticks
    magnitude = 10.0 ** math.floor(math.log10(raw))
    for factor in (1.0, 2.0, 2.5, 5.0, 10.0):
        if magnitude * factor >= raw:
            return magnitude * factor
    return magnitude * 10.0


class BreakEvenChart(QWidget):
    """Cumulative/monthly cost curves of cloud vs local with the break-even point marked."""

    MARGIN_LEFT = 62.0
    MARGIN_RIGHT = 16.0
    MARGIN_TOP = 30.0
    MARGIN_BOTTOM = 38.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._curve: BreakEvenCurve | None = None
        self.setMinimumHeight(190)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName(tr("breakeven_chart.break_even_chart", "Break-even chart"))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(420, 230)

    # ------------------------------------------------------------ data
    @property
    def curve(self) -> BreakEvenCurve | None:
        return self._curve

    def set_curve(self, curve: BreakEvenCurve | None) -> None:
        self._curve = curve
        text = self.summary_text()
        self.setToolTip(text)
        self.setAccessibleDescription(text)
        self.update()

    def summary_text(self) -> str:
        curve = self._curve
        if curve is None or not curve.x:
            return tr("breakeven_chart.no_cost_data", "No cost data.")
        if curve.break_even_x is None:
            return (tr("breakeven_chart.cloud_stays_cheaper", "Cloud stays cheaper than the local workstation over this range.")
                    if curve.local[-1] > curve.cloud[-1]
                    else tr("breakeven_chart.curves_do_not_cross", "The curves do not cross in this range."))
        if curve.mode == DAYS:
            return tr("breakeven_chart.local_pays_for_itself_after_days",
                      "Local pays for itself after about {days:,.0f} days (cumulative cost {cost}).",
                      days=curve.break_even_x, cost=format_money(curve.break_even_cost or 0.0))
        return tr("breakeven_chart.break_even_at_queries_per_month",
                  "Break-even at about {queries} queries per month (~{per_day} per day), where both cost {cost} a month.",
                  queries=format_count(curve.break_even_x), per_day=format_count(curve.break_even_x / 30.0),
                  cost=format_money(curve.break_even_cost or 0.0))

    # ------------------------------------------------------------ geometry
    def plot_rect(self) -> QRectF:
        return QRectF(self.MARGIN_LEFT, self.MARGIN_TOP,
                      max(self.width() - self.MARGIN_LEFT - self.MARGIN_RIGHT, 10.0),
                      max(self.height() - self.MARGIN_TOP - self.MARGIN_BOTTOM, 10.0))

    def _ranges(self) -> tuple[float, float]:
        curve = self._curve
        assert curve is not None
        x_max = max(curve.x[-1], 1e-9)
        y_max = max(max(curve.cloud), max(curve.local), 1e-9) * 1.08
        return x_max, y_max

    def map_point(self, x: float, y: float) -> QPointF:
        rect = self.plot_rect()
        x_max, y_max = self._ranges()
        return QPointF(rect.left() + rect.width() * (x / x_max), rect.bottom() - rect.height() * (y / y_max))

    # ------------------------------------------------------------ painting
    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            base = QFont(self.font())
            base.setPixelSize(11)
            painter.setFont(base)
            curve = self._curve
            if curve is None or len(curve.x) < 2:
                painter.setPen(_color("TEXT_MUTED"))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                                 tr("breakeven_chart.no_cost_data_yet", "No cost data yet."))
                return
            self._paint_axes(painter, curve)
            self._paint_series(painter, curve.x, curve.cloud, _color("INFO"))
            self._paint_series(painter, curve.x, curve.local, _color("SUCCESS"))
            self._paint_markers(painter, curve)
            self._paint_legend(painter)
        finally:
            painter.end()

    def _paint_axes(self, painter: QPainter, curve: BreakEvenCurve) -> None:
        rect = self.plot_rect()
        x_max, y_max = self._ranges()
        fm = QFontMetrics(painter.font())
        grid = QPen(_color("BORDER"), 1.0)
        grid.setStyle(Qt.PenStyle.DotLine)
        step = _nice_step(y_max)
        value = 0.0
        while value <= y_max + 1e-9:
            y = self.map_point(0.0, value).y()
            painter.setPen(grid)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(_color("TEXT_FAINT"))
            text = format_money(value)
            painter.drawText(QRectF(0.0, y - 8.0, rect.left() - 6.0, 16.0),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
            value += step
        x_step = _nice_step(x_max, 4)
        value = 0.0
        while value <= x_max + 1e-9:
            x = self.map_point(value, 0.0).x()
            painter.setPen(_color("TEXT_FAINT"))
            text = f"{value:,.0f}" if curve.mode == DAYS else format_count(value)
            width = fm.horizontalAdvance(text) + 6
            painter.drawText(QRectF(x - width / 2, rect.bottom() + 4.0, width, 14.0), Qt.AlignmentFlag.AlignCenter,
                             text)
            value += x_step
        painter.setPen(QPen(_color("TEXT_MUTED"), 1.2))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        painter.drawLine(rect.bottomLeft(), rect.topLeft())
        painter.setPen(_color("TEXT_MUTED"))
        painter.drawText(QRectF(rect.left(), rect.bottom() + 19.0, rect.width(), 16.0), Qt.AlignmentFlag.AlignCenter,
                         curve.x_label)
        painter.drawText(QRectF(4.0, 4.0, rect.width(), 18.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         curve.y_label)

    def _paint_series(self, painter: QPainter, xs: tuple[float, ...], ys: tuple[float, ...], color: QColor) -> None:
        path = QPainterPath(self.map_point(xs[0], ys[0]))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(self.map_point(x, y))
        painter.setPen(QPen(color, 2.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def _paint_markers(self, painter: QPainter, curve: BreakEvenCurve) -> None:
        rect = self.plot_rect()
        x_max, _ = self._ranges()
        if curve.marker_x is not None and 0 <= curve.marker_x <= x_max:
            x = self.map_point(curve.marker_x, 0.0).x()
            pen = QPen(_color("TEXT_FAINT"), 1.0)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.setPen(_color("TEXT_MUTED"))
            painter.drawText(QRectF(x + 4.0, rect.top(), 110.0, 14.0), Qt.AlignmentFlag.AlignLeft,
                             tr("breakeven_chart.your_volume", "Your volume"))
        if curve.break_even_x is None or not 0 <= curve.break_even_x <= x_max:
            return
        point = self.map_point(curve.break_even_x, curve.break_even_cost or 0.0)
        pen = QPen(_color("ACCENT"), 1.4)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(QPointF(point.x(), rect.bottom()), point)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_color("ACCENT"))
        painter.drawEllipse(point, 5.0, 5.0)
        label = (tr("breakeven_chart.break_even_day", "Break-even: day {day:,.0f}", day=curve.break_even_x)
                 if curve.mode == DAYS
                 else tr("breakeven_chart.break_even_per_month", "Break-even: {count}/mo",
                         count=format_count(curve.break_even_x)))
        fm = QFontMetrics(painter.font())
        width = fm.horizontalAdvance(label) + 10.0
        left = min(max(point.x() - width / 2, rect.left()), rect.right() - width)
        top = max(point.y() - 24.0, rect.top())
        painter.setBrush(_color("SURFACE", 0.85))
        painter.drawRoundedRect(QRectF(left, top, width, 16.0), 4.0, 4.0)
        painter.setPen(_color("ACCENT"))
        painter.drawText(QRectF(left, top, width, 16.0), Qt.AlignmentFlag.AlignCenter, label)

    def _paint_legend(self, painter: QPainter) -> None:
        rect = self.plot_rect()
        fm = QFontMetrics(painter.font())
        x = rect.right()
        for text, color in ((tr("breakeven_chart.local_workstation", "Local workstation"), _color("SUCCESS")),
                            (tr("breakeven_chart.cloud_api", "Cloud API"), _color("INFO"))):
            width = fm.horizontalAdvance(text)
            x -= width
            painter.setPen(_color("TEXT_MUTED"))
            painter.drawText(QRectF(x, 6.0, width + 2, 16.0), Qt.AlignmentFlag.AlignVCenter, text)
            x -= 18.0
            painter.setPen(QPen(color, 3.0))
            painter.drawLine(QPointF(x, 14.0), QPointF(x + 12.0, 14.0))
            x -= 12.0
