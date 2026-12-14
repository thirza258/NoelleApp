"""Visual drag-and-drop node editor over :class:`~noelle.workflow.graph.WorkflowGraph` (PRD §2.1).

* Nodes are movable cards with title, type, provider/model and input/output ports.
* Dragging from an output port to an input port (or the reverse) creates an edge; the graph
  validates it (self-loops, cycles, duplicates, occupied inputs) and the reason is shown.
* Cloud nodes are tagged (PRD §7.2): dashed cloud-coloured border, a CLOUD badge and the
  destination host. In Local-Only mode, or for nodes marked *Local only*, cloud targets are
  shown as blocked and cannot be chosen.
* Run status (awaiting approval / running / done / error / denied) colours each node.
* Capability validation (PRD §3): a node whose provider/model cannot serve its modality per the
  live capability matrix gets a red "!" badge, a red border and the reason in its tooltip; its
  context menu offers compatible local and cloud alternatives.
* Ctrl+wheel zooms, dragging the background pans, Delete removes the selection.

Positions are written back to ``node.ui_pos`` so they persist in saved manifests.
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QMimeData, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDrag,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPolygonF,
)
from noelle.app.i18n import tr
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from noelle.app import theme
from noelle.app.ui.widgets.common import button, label, widget_alive
from noelle.providers.discovery import Alternative, CapabilityMatrix, Compatibility, current_matrix
from noelle.workflow.consent import describe_provider
from noelle.workflow.graph import Edge, EdgeError, PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import (
    LOCAL_PROVIDER_ID,
    NODE_REGISTRY,
    NODE_TYPE_LABELS,
    BaseNode,
    create_node,
    node_type_label,
    port_label,
    provider_is_cloud,
)

NODE_MIME = "application/x-noelle-workflow-node"

NODE_W = 232.0
HEADER_H = 60.0
ROW_H = 22.0
FOOTER_H = 30.0
PORT_R = 6.0
PORT_HIT_R = 11.0
COLUMN_GAP = 110.0
ROW_GAP = 46.0
MIN_ZOOM = 0.25
MAX_ZOOM = 2.5
GRID = 24.0

STATUS_LABELS = {
    "awaiting_consent": tr("workflow_canvas.status_awaiting_consent", "Waiting for your approval"),
    "running": tr("workflow_canvas.status_running", "Running…"),
    "done": tr("workflow_canvas.status_done", "Done"),
    "error": tr("workflow_canvas.status_error", "Failed"),
    "denied": tr("workflow_canvas.status_denied", "Stopped: not allowed"),
}
_STATUS_COLORS = {"awaiting_consent": "WARNING", "running": "INFO", "done": "SUCCESS", "error": "DANGER",
                  "denied": "DANGER"}

# Used until the app theme is applied (e.g. in tests) so painting never uses invalid colours.
_FALLBACK = {
    "BG_ELEV": "#252525", "SURFACE": "#232323", "SURFACE_2": "#2A2A2A", "SURFACE_3": "#323232",
    "BORDER": "#353535", "BORDER_STRONG": "#474747", "TEXT": "#ECECEC", "TEXT_MUTED": "#9D9D9D",
    "TEXT_FAINT": "#707070", "ACCENT": "#FFC700", "INFO": "#5AA9F8", "SUCCESS": "#3DBE84",
    "WARNING": "#E9B949", "DANGER": "#F0645F",
}


def _color(name: str, alpha: float | None = None) -> QColor:
    color = QColor(getattr(theme, name, "") or _FALLBACK.get(name, "#888888"))
    if not color.isValid():
        color = QColor(_FALLBACK.get(name, "#888888"))
    if alpha is not None:
        color.setAlphaF(alpha)
    return color


def _font(base: QFont, pixel_size: int, *, bold: bool = False) -> QFont:
    font = QFont(base)
    font.setPixelSize(pixel_size)
    font.setBold(bold)
    return font


def node_height(node: BaseNode) -> float:
    rows = max(len(node.input_ports()), len(node.output_ports()), 1)
    return HEADER_H + rows * ROW_H + FOOTER_H + 8.0


# ===================================================================== items
class PortItem(QGraphicsEllipseItem):
    """An input or output socket on a node card."""

    def __init__(self, node_item: NodeItem, name: str, direction: str) -> None:
        super().__init__(-PORT_R, -PORT_R, 2 * PORT_R, 2 * PORT_R, node_item)
        self.node_item = node_item
        self.name = name
        self.direction = direction  # "in" or "out"
        self._highlight = False
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setZValue(2)
        self.setToolTip(tr("workflow_canvas.input_port_drag_to_connect", "{name} (input): drag to connect",
                           name=port_label(name))
                        if direction == "in" else
                        tr("workflow_canvas.output_port_drag_to_connect", "{name} (output): drag to connect",
                           name=port_label(name)))
        self._restyle()

    @property
    def node_id(self) -> str:
        return self.node_item.node.id

    def shape(self) -> QPainterPath:  # generous hit area: sockets are small
        path = QPainterPath()
        path.addEllipse(QPointF(0, 0), PORT_HIT_R, PORT_HIT_R)
        return path

    def boundingRect(self) -> QRectF:
        return QRectF(-PORT_HIT_R, -PORT_HIT_R, 2 * PORT_HIT_R, 2 * PORT_HIT_R)

    def set_highlight(self, on: bool) -> None:
        if on != self._highlight:
            self._highlight = on
            self._restyle()

    def _restyle(self) -> None:
        connected = self.node_item.canvas.port_connected(self.node_id, self.name, self.direction)
        fill = _color("ACCENT") if self._highlight else (_color("TEXT_MUTED") if connected else _color("SURFACE_3"))
        self.setBrush(QBrush(fill))
        self.setPen(QPen(_color("ACCENT") if self._highlight else _color("TEXT_FAINT"), 1.6))

    def hoverEnterEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self.set_highlight(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self.set_highlight(False)
        super().hoverLeaveEvent(event)

    def paint(self, painter: QPainter, option: Any, widget: Any = None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(self.pen())
        painter.setBrush(self.brush())
        painter.drawEllipse(QPointF(0, 0), PORT_R, PORT_R)


class NodeItem(QGraphicsItem):
    """A movable node card bound to one :class:`BaseNode`."""

    def __init__(self, canvas: WorkflowCanvas, node: BaseNode) -> None:
        super().__init__()
        self.canvas = canvas
        self.node = node
        self.status: str | None = None
        self._provider_name = node.provider_id
        self._dest_url = ""
        self._dest_host = ""
        self.compat: Compatibility | None = None
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable
                      | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)
        self.setZValue(1)
        self.in_ports = {name: PortItem(self, name, "in") for name in node.input_ports()}
        self.out_ports = {name: PortItem(self, name, "out") for name in node.output_ports()}
        top = HEADER_H + ROW_H / 2 + 4
        for index, port in enumerate(self.in_ports.values()):
            port.setPos(0.0, top + index * ROW_H)
        for index, port in enumerate(self.out_ports.values()):
            port.setPos(NODE_W, top + index * ROW_H)
        self.setPos(QPointF(float(node.ui_pos[0]), float(node.ui_pos[1])))
        self.refresh()

    # ------------------------------------------------------------ state
    @property
    def node_id(self) -> str:
        return self.node.id

    def height(self) -> float:
        return node_height(self.node)

    def refresh(self) -> None:
        """Re-read provider details after the node's provider, title or flags changed."""
        if self.node.is_cloud:
            self._provider_name, self._dest_url, self._dest_host = describe_provider(self.node.provider_id)
        else:
            self._provider_name = describe_provider(self.node.provider_id)[0]
            self._dest_url = self._dest_host = ""
        self.compat = self.canvas.compatibility(self.node)
        self.setToolTip(self.tooltip_text())
        for port in (*self.in_ports.values(), *self.out_ports.values()):
            port._restyle()
        self.update()

    def set_status(self, status: str | None) -> None:
        self.status = status
        self.update()

    def is_blocked(self) -> bool:
        return self.node.is_cloud and not self.canvas.cloud_allowed(self.node)[0]

    def is_incompatible(self) -> bool:
        """The provider/model cannot serve this node's modality (the run would be refused)."""
        return self.compat is not None and self.compat.blocking

    def incompatibility_reason(self) -> str:
        return self.compat.reason if self.compat is not None and self.compat.severity != "ok" else ""

    def badge_text(self) -> str:
        return (tr("workflow_canvas.badge_cloud", "CLOUD") if self.node.is_cloud
                else tr("workflow_canvas.badge_local", "LOCAL"))

    def destination_text(self) -> str:
        return self._dest_host if self.node.is_cloud else ""

    def provider_name(self) -> str:
        return self._provider_name

    def footer_text(self) -> str:
        if self.status:
            return STATUS_LABELS.get(self.status, self.status)
        if self.is_incompatible():
            return tr("workflow_canvas.incompatible_provider_see_tooltip", "⚠ Incompatible provider: see tooltip")
        if self.node.is_cloud:
            if self.is_blocked():
                return self.canvas.cloud_allowed(self.node)[1]
            if self.node.cloud_approved:
                return tr("workflow_canvas.cloud_destination_always_allowed", "☁ {destination}  ·  always allowed",
                          destination=self.destination_text())
            return f"☁ {self.destination_text()}"
        return (tr("workflow_canvas.local_only_sensitive", "Local only (sensitive)") if self.node.local_only
                else tr("workflow_canvas.runs_on_this_device", "Runs on this device"))

    def border_color(self) -> QColor:
        if self.status in _STATUS_COLORS:
            return _color(_STATUS_COLORS[self.status])
        if self.is_blocked() or self.is_incompatible():
            return _color("DANGER")
        if self.node.is_cloud:
            return _color("INFO")
        return _color("BORDER_STRONG")

    def tooltip_text(self) -> str:
        node = self.node
        lines = [node.title, f"{node_type_label(node.node_type)} · {self._provider_name}"]
        if node.model_id:
            lines.append(tr("workflow_canvas.model_model_id", "Model: {model_id}", model_id=node.model_id))
        if node.is_cloud:
            if self._dest_url:
                lines.append(tr("workflow_canvas.sends_data_to_host_url", "Sends data to {host} ({url})",
                                host=self._dest_host, url=self._dest_url))
            else:
                lines.append(tr("workflow_canvas.sends_data_to_host", "Sends data to {host}", host=self._dest_host))
            if node.cloud_approved:
                lines.append(tr("workflow_canvas.always_allowed_to_send_to", "Always allowed to send to this provider"))
        if node.local_only:
            lines.append(tr("workflow_canvas.local_only_sensitive", "Local only (sensitive)"))
        if self.compat is not None and self.compat.severity != "ok":
            if self.compat.blocking:
                lines.append(tr("workflow_canvas.incompatible_reason", "Incompatible: {reason}", reason=self.compat.reason))
            else:
                lines.append(tr("workflow_canvas.note_reason", "Note: {reason}", reason=self.compat.reason))
            if self.compat.blocking:
                options = self.canvas.alternatives(node)[:3]
                if options:
                    lines.append(tr("workflow_canvas.compatible_options", "Compatible: {options}",
                                    options="; ".join(option.label() for option in options)))
        return "\n".join(lines)

    def port_item(self, name: str, direction: str) -> PortItem | None:
        return (self.in_ports if direction == "in" else self.out_ports).get(name)

    def port_anchor(self, name: str, direction: str) -> QPointF:
        port = self.port_item(name, direction)
        if port is not None:
            return port.scenePos()
        return self.mapToScene(QPointF(NODE_W if direction == "out" else 0.0, HEADER_H / 2))

    def suggest_port(self, direction: str) -> PortItem | None:
        """Port to use when a link is dropped on the card body: the first free one."""
        ports = list((self.in_ports if direction == "in" else self.out_ports).values())
        if direction == "in":
            for port in ports:
                if not self.canvas.port_connected(self.node_id, port.name, "in"):
                    return port
        return ports[0] if ports else None

    # ------------------------------------------------------------ Qt
    def boundingRect(self) -> QRectF:
        return QRectF(-4.0, -4.0, NODE_W + 8.0, self.height() + 8.0)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRoundedRect(QRectF(0.0, 0.0, NODE_W, self.height()), 10.0, 10.0)
        return path

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: Any) -> Any:  # noqa: N802
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            pos = self.pos()
            self.node.ui_pos = (float(pos.x()), float(pos.y()))
            self.canvas._node_moved(self)
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        super().mouseReleaseEvent(event)
        self.canvas.graph_changed.emit()

    def contextMenuEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if not self.isSelected():
            self.canvas.select_node(self.node_id)
        menu = self.canvas.build_node_menu(self.node_id)
        menu.exec(event.screenPos())
        event.accept()

    def paint(self, painter: QPainter, option: Any, widget: Any = None) -> None:
        node = self.node
        cloud = node.is_cloud
        blocked = self.is_blocked()
        h = self.height()
        rect = QRectF(0.0, 0.0, NODE_W, h)
        path = QPainterPath()
        path.addRoundedRect(rect, 10.0, 10.0)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.fillPath(path, _color("SURFACE_3") if blocked else _color("SURFACE"))
        painter.save()
        painter.setClipPath(path)
        header = _color("DANGER", 0.12) if blocked else (_color("INFO", 0.16) if cloud else _color("SUCCESS", 0.10))
        painter.fillRect(QRectF(0.0, 0.0, NODE_W, HEADER_H), header)
        if self.status in _STATUS_COLORS:
            painter.fillRect(QRectF(0.0, 0.0, NODE_W, 4.0), _color(_STATUS_COLORS[self.status]))
        painter.restore()

        base = painter.font()
        # Badge (top right). A sensitive local node shows one "LOCAL ONLY" badge; a sensitive node
        # that still targets the cloud (blocked) shows both, so the conflict is visible.
        badge_font = _font(base, 10, bold=True)
        sensitive_local = node.local_only and not cloud
        badge = tr("workflow_canvas.badge_local_only", "LOCAL ONLY") if sensitive_local else self.badge_text()
        fm_badge = QFontMetrics(badge_font)
        badge_w = fm_badge.horizontalAdvance(badge) + 14.0
        badge_rect = QRectF(NODE_W - badge_w - 10.0, 10.0, badge_w, 18.0)
        badge_color = (_color("WARNING") if sensitive_local else _color("DANGER") if blocked
                       else _color("INFO") if cloud else _color("SUCCESS"))
        painter.setPen(Qt.PenStyle.NoPen)
        fill = QColor(badge_color)
        fill.setAlphaF(0.22)
        painter.setBrush(fill)
        painter.drawRoundedRect(badge_rect, 9.0, 9.0)
        painter.setFont(badge_font)
        painter.setPen(badge_color)
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge)
        lock_w = 0.0
        if node.local_only and cloud:
            lock = tr("workflow_canvas.badge_local_only", "LOCAL ONLY")
            lock_w = fm_badge.horizontalAdvance(lock) + 14.0
            lock_rect = QRectF(badge_rect.left() - lock_w - 6.0, 10.0, lock_w, 18.0)
            warn = _color("WARNING")
            soft = QColor(warn)
            soft.setAlphaF(0.22)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(soft)
            painter.drawRoundedRect(lock_rect, 9.0, 9.0)
            painter.setPen(warn)
            painter.drawText(lock_rect, Qt.AlignmentFlag.AlignCenter, lock)
            lock_w += 6.0
        if self.is_incompatible():
            # Red "!" badge: this provider/model cannot run this node (reason in the tooltip).
            danger = _color("DANGER")
            alert_rect = QRectF(badge_rect.left() - lock_w - 24.0, 10.0, 18.0, 18.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(danger)
            painter.drawEllipse(alert_rect)
            painter.setPen(_color("SURFACE"))
            painter.drawText(alert_rect, Qt.AlignmentFlag.AlignCenter, "!")
            lock_w += 24.0

        # Title, type/provider and model
        title_font = _font(base, 13, bold=True)
        painter.setFont(title_font)
        painter.setPen(_color("TEXT"))
        title_w = NODE_W - badge_w - lock_w - 30.0
        painter.drawText(QRectF(12.0, 9.0, title_w, 20.0), Qt.AlignmentFlag.AlignVCenter,
                         QFontMetrics(title_font).elidedText(node.title or node.id, Qt.TextElideMode.ElideRight,
                                                             int(title_w)))
        small = _font(base, 11)
        fm_small = QFontMetrics(small)
        painter.setFont(small)
        painter.setPen(_color("TEXT_MUTED"))
        kind = f"{node_type_label(node.node_type)} · {self._provider_name}"
        painter.drawText(QRectF(12.0, 29.0, NODE_W - 24.0, 15.0), Qt.AlignmentFlag.AlignVCenter,
                         fm_small.elidedText(kind, Qt.TextElideMode.ElideRight, int(NODE_W - 24)))
        painter.setPen(_color("TEXT_FAINT"))
        painter.drawText(QRectF(12.0, 43.0, NODE_W - 24.0, 15.0), Qt.AlignmentFlag.AlignVCenter,
                         fm_small.elidedText(node.model_id or tr("workflow_canvas.default_model", "default model"),
                                             Qt.TextElideMode.ElideRight,
                                             int(NODE_W - 24)))

        # Port labels
        top = HEADER_H + 4.0
        painter.setPen(_color("TEXT_MUTED"))
        for index, name in enumerate(self.in_ports):
            painter.drawText(QRectF(14.0, top + index * ROW_H, NODE_W / 2 - 16.0, ROW_H),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, port_label(name))
        for index, name in enumerate(self.out_ports):
            painter.drawText(QRectF(NODE_W / 2, top + index * ROW_H, NODE_W / 2 - 14.0, ROW_H),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, port_label(name))

        # Footer: destination / status
        footer_top = h - FOOTER_H
        painter.setPen(QPen(_color("BORDER"), 1.0))
        painter.drawLine(QPointF(10.0, footer_top), QPointF(NODE_W - 10.0, footer_top))
        footer_color = (_color(_STATUS_COLORS[self.status]) if self.status in _STATUS_COLORS
                        else _color("DANGER") if blocked or self.is_incompatible()
                        else _color("INFO") if cloud else _color("TEXT_FAINT"))
        painter.setPen(footer_color)
        painter.setFont(_font(base, 11, bold=bool(self.status) or cloud))
        painter.drawText(QRectF(12.0, footer_top, NODE_W - 24.0, FOOTER_H), Qt.AlignmentFlag.AlignVCenter,
                         fm_small.elidedText(self.footer_text(), Qt.TextElideMode.ElideRight, int(NODE_W - 24)))

        # Border: dashed for cloud egress, solid otherwise; status colours win.
        pen = QPen(self.border_color(), 2.4 if (cloud or self.status or self.is_incompatible()) else 1.2)
        if cloud and not self.status:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        if self.isSelected():
            ring = QPainterPath()
            ring.addRoundedRect(rect.adjusted(-3.0, -3.0, 3.0, 3.0), 12.0, 12.0)
            painter.setPen(QPen(_color("ACCENT"), 2.0))
            painter.drawPath(ring)


class EdgeItem(QGraphicsPathItem):
    """A connection between two ports, drawn as a bezier curve."""

    def __init__(self, canvas: WorkflowCanvas, edge: Edge) -> None:
        super().__init__()
        self.canvas = canvas
        self.edge = edge
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(0)
        self.setPen(QPen(_color("BORDER_STRONG"), 4.0))  # sizes the bounding rect for the thickest stroke
        self.update_path()

    def endpoints(self) -> tuple[QPointF, QPointF]:
        src = self.canvas.node_items.get(self.edge.from_node)
        dst = self.canvas.node_items.get(self.edge.to_node)
        p1 = src.port_anchor(self.edge.from_port, "out") if src else QPointF()
        p2 = dst.port_anchor(self.edge.to_port, "in") if dst else QPointF()
        return p1, p2

    def update_path(self) -> None:
        p1, p2 = self.endpoints()
        self.setPath(link_path(p1, p2))

    def carries_to_cloud(self) -> bool:
        dst = self.canvas.graph.nodes.get(self.edge.to_node)
        return bool(dst is not None and dst.is_cloud)

    def shape(self) -> QPainterPath:
        stroker = QPainterPathStroker()
        stroker.setWidth(12.0)
        return stroker.createStroke(self.path())

    def paint(self, painter: QPainter, option: Any, widget: Any = None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.isSelected():
            pen = QPen(_color("ACCENT"), 3.0)
        elif self.carries_to_cloud():
            pen = QPen(_color("INFO"), 2.2)
            pen.setStyle(Qt.PenStyle.DashLine)
        else:
            pen = QPen(_color("TEXT_FAINT"), 2.0)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path())


def link_path(p1: QPointF, p2: QPointF) -> QPainterPath:
    dx = max(50.0, abs(p2.x() - p1.x()) * 0.5)
    path = QPainterPath(p1)
    path.cubicTo(QPointF(p1.x() + dx, p1.y()), QPointF(p2.x() - dx, p2.y()), p2)
    return path


class WorkflowScene(QGraphicsScene):
    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802 - Qt API
        painter.fillRect(rect, _color("BG_ELEV"))
        step = GRID * max(1, math.ceil(rect.width() / GRID / 160.0))
        left = math.floor(rect.left() / step) * step
        top = math.floor(rect.top() / step) * step
        points = QPolygonF()
        y = top
        while y < rect.bottom():
            x = left
            while x < rect.right():
                points.append(QPointF(x, y))
                x += step
            y += step
        painter.setPen(QPen(_color("BORDER_STRONG"), 1.5))
        painter.drawPoints(points)


# ===================================================================== view
class CanvasView(QGraphicsView):
    """Graphics view with link dragging, Ctrl+wheel zoom, background panning and Delete."""

    def __init__(self, canvas: WorkflowCanvas) -> None:
        super().__init__(canvas.scene, canvas)
        self.canvas = canvas
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)  # items still take presses first
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.viewport().setMouseTracking(True)
        self.setMinimumHeight(280)
        self._link_origin: PortItem | None = None
        self._link_item: QGraphicsPathItem | None = None
        self._link_target: PortItem | None = None

    # ------------------------------------------------------------ zoom
    def zoom(self) -> float:
        return float(self.transform().m11())

    def zoom_by(self, factor: float) -> None:
        current = self.zoom()
        target = min(MAX_ZOOM, max(MIN_ZOOM, current * factor))
        if current > 0 and abs(target - current) > 1e-6:
            self.scale(target / current, target / current)

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y() or event.pixelDelta().y()
            if delta:
                self.zoom_by(1.15 ** (delta / 120.0))
            event.accept()
            return
        super().wheelEvent(event)

    # ------------------------------------------------------------ hit testing
    def port_at(self, view_pos: QPoint) -> PortItem | None:
        for item in self.items(view_pos):
            if isinstance(item, PortItem):
                return item
        return None

    def node_at(self, view_pos: QPoint) -> NodeItem | None:
        for item in self.items(view_pos):
            if isinstance(item, PortItem):
                return item.node_item
            if isinstance(item, NodeItem):
                return item
        return None

    # ------------------------------------------------------------ link dragging
    @property
    def linking(self) -> bool:
        return self._link_origin is not None

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            port = self.port_at(event.position().toPoint())
            if port is not None:
                self._begin_link(port)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._link_origin is not None:
            view_pos = event.position().toPoint()
            target = self._candidate(view_pos)
            if target is not self._link_target:
                if self._link_target is not None:
                    self._link_target.set_highlight(False)
                self._link_target = target
                if target is not None:
                    target.set_highlight(True)
            end = target.scenePos() if target is not None else self.mapToScene(view_pos)
            self._draw_link(end)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._link_origin is not None and event.button() == Qt.MouseButton.LeftButton:
            origin = self._link_origin
            self.cancel_link()
            self._finish_link(origin, event.position().toPoint())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.canvas.delete_selected()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self.linking:
            self.cancel_link()
            event.accept()
            return
        super().keyPressEvent(event)

    def _begin_link(self, port: PortItem) -> None:
        self.cancel_link()
        self._link_origin = port
        item = QGraphicsPathItem()
        pen = QPen(_color("ACCENT"), 2.0)
        pen.setStyle(Qt.PenStyle.DashLine)
        item.setPen(pen)
        item.setZValue(5)
        self.scene().addItem(item)
        self._link_item = item
        self._draw_link(port.scenePos())
        self.canvas.clear_message()

    def _draw_link(self, end: QPointF) -> None:
        if self._link_origin is None or self._link_item is None:
            return
        start = self._link_origin.scenePos()
        if self._link_origin.direction == "in":
            start, end = end, start
        self._link_item.setPath(link_path(start, end))

    def _candidate(self, view_pos: QPoint) -> PortItem | None:
        port = self.port_at(view_pos)
        origin = self._link_origin
        if (port is None or origin is None or port.direction == origin.direction
                or port.node_item is origin.node_item):
            return None
        return port

    def cancel_link(self) -> None:
        if self._link_target is not None:
            self._link_target.set_highlight(False)
        if self._link_item is not None:
            self.scene().removeItem(self._link_item)
        self._link_origin = self._link_item = self._link_target = None

    def _finish_link(self, origin: PortItem, view_pos: QPoint) -> None:
        port = self.port_at(view_pos)
        if port is None:
            node_item = self.node_at(view_pos)
            if node_item is None:
                return  # dropped on the background: nothing to connect
            wanted = "in" if origin.direction == "out" else "out"
            port = node_item.suggest_port(wanted)
            if port is None:
                if wanted == "in":
                    self.canvas.show_message(tr("workflow_canvas.node_has_no_input_port", "'{title}' has no input port.",
                                                title=node_item.node.title))
                else:
                    self.canvas.show_message(tr("workflow_canvas.node_has_no_output_port",
                                                "'{title}' has no output port.", title=node_item.node.title))
                return
        if port.direction == origin.direction:
            self.canvas.show_message(tr("workflow_canvas.connect_an_output_port_to", "Connect an output port (right side) to an input port (left side)."))
            return
        src, dst = (origin, port) if origin.direction == "out" else (port, origin)
        self.canvas.connect_ports(src.node_id, src.name, dst.node_id, dst.name)

    # ------------------------------------------------------------ palette drops
    def dragEnterEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if event.mimeData().hasFormat(NODE_MIME):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if event.mimeData().hasFormat(NODE_MIME):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if event.mimeData().hasFormat(NODE_MIME):
            node_type = bytes(event.mimeData().data(NODE_MIME).data()).decode("utf-8", "replace")
            pos = self.mapToScene(event.position().toPoint())
            if node_type in NODE_REGISTRY:
                self.canvas.add_node(node_type, pos=(pos.x() - NODE_W / 2, pos.y() - HEADER_H / 2))
            event.acceptProposedAction()
            return
        super().dropEvent(event)


class PaletteButton(QPushButton):
    """Adds a node on click; can also be dragged onto the canvas."""

    def __init__(self, canvas: WorkflowCanvas, node_type: str, text: str) -> None:
        super().__init__(f"+ {text}")
        self.node_type = node_type
        self._press_pos: QPoint | None = None
        self.setToolTip(tr("workflow_canvas.add_a_text_node_click", "Add a {text} node (click, or drag onto the canvas)", text=text))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(lambda: canvas.add_node(node_type))

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if (self._press_pos is not None and event.buttons() & Qt.MouseButton.LeftButton
                and (event.position().toPoint() - self._press_pos).manhattanLength()
                >= QApplication.startDragDistance()):
            self._press_pos = None
            self.setDown(False)
            mime = QMimeData()
            mime.setData(NODE_MIME, self.node_type.encode("utf-8"))
            drag = QDrag(self)
            drag.setMimeData(mime)
            drag.exec(Qt.DropAction.CopyAction)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._press_pos = None
        super().mouseReleaseEvent(event)


# ===================================================================== canvas widget
class WorkflowCanvas(QWidget):
    """Palette + node editor for one :class:`WorkflowGraph` (edited in place)."""

    node_selected = Signal(object)    # node id, or None when no single node is selected
    node_changed = Signal(str)        # provider or privacy flags of a node changed on the canvas
    graph_changed = Signal()          # nodes/edges added, removed or moved
    message_changed = Signal(str, str)  # (kind, text); empty text clears
    matrix_changed = Signal()         # a new capability matrix was applied

    def __init__(self, graph: WorkflowGraph | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._graph = graph if graph is not None else WorkflowGraph()
        self.node_items: dict[str, NodeItem] = {}
        self.edge_items: list[EdgeItem] = []
        self._suspend_selection = False
        self._fitted_once = False
        self._message = ""
        self._matrix: CapabilityMatrix | None = None

        self.scene = WorkflowScene(self)
        self.scene.setSceneRect(QRectF(-5000.0, -5000.0, 10000.0, 10000.0))
        self.scene.selectionChanged.connect(self._on_selection_changed)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        palette = QHBoxLayout()
        palette.setSpacing(6)
        palette.addWidget(label(tr("workflow_canvas.add_node", "Add node:"), "faint"))
        self.palette_buttons: dict[str, PaletteButton] = {}
        for node_type in NODE_REGISTRY:
            widget = PaletteButton(self, node_type, node_type_label(node_type))
            self.palette_buttons[node_type] = widget
            palette.addWidget(widget)
        palette.addStretch(1)
        zoom_out = button("−", tooltip=tr("workflow_canvas.zoom_out_ctrl_wheel", "Zoom out (Ctrl+wheel)"))
        zoom_out.clicked.connect(lambda: self.view.zoom_by(1 / 1.25))
        zoom_in = button("+", tooltip=tr("workflow_canvas.zoom_in_ctrl_wheel", "Zoom in (Ctrl+wheel)"))
        zoom_in.clicked.connect(lambda: self.view.zoom_by(1.25))
        for widget in (zoom_out, zoom_in):
            widget.setFixedWidth(36)
        fit = button(tr("workflow_canvas.fit", "Fit"), tooltip=tr("workflow_canvas.show_the_whole_workflow", "Show the whole workflow"))
        fit.clicked.connect(self.fit_to_view)
        self.delete_btn = button(tr("workflow_canvas.delete", "Delete"), "trash", "danger", tooltip=tr("workflow_canvas.delete_the_selected_node_or", "Delete the selected node or connection (Del)"))
        self.delete_btn.clicked.connect(self.delete_selected)
        for widget in (zoom_out, zoom_in, fit, self.delete_btn):
            palette.addWidget(widget)
        root.addLayout(palette)

        self.view = CanvasView(self)
        root.addWidget(self.view, 1)

        self.message_label = QLabel("")
        self.message_label.setWordWrap(True)
        self.message_label.setVisible(False)
        root.addWidget(self.message_label)

        self.set_graph(self._graph)

    # ------------------------------------------------------------ graph
    @property
    def graph(self) -> WorkflowGraph:
        return self._graph

    def set_graph(self, graph: WorkflowGraph) -> None:
        """Show ``graph`` (edited in place). Graphs without positions are laid out automatically."""
        self.view.cancel_link()
        self._suspend_selection = True
        try:
            # scene.clear() deletes the C++ items: drop the Python references first.
            self.node_items = {}
            self.edge_items = []
            self.scene.clear()
            self._graph = graph
            if self._needs_layout(graph):
                for node_id, pos in self._layout_positions(graph).items():
                    graph.nodes[node_id].ui_pos = pos
            for node in graph.nodes.values():
                self._add_node_item(node)
            for edge in graph.edges:
                self._add_edge_item(edge)
        finally:
            self._suspend_selection = False
        self.clear_message()
        self.fit_to_view()
        self.node_selected.emit(None)

    @staticmethod
    def _needs_layout(graph: WorkflowGraph) -> bool:
        positions = {tuple(node.ui_pos) for node in graph.nodes.values()}
        return len(graph.nodes) > 1 and len(positions) == 1

    @staticmethod
    def _layout_positions(graph: WorkflowGraph) -> dict[str, tuple[float, float]]:
        try:
            order = graph.topological_sort()
        except ValueError:
            order = list(graph.nodes)
        preds: dict[str, list[str]] = {nid: [] for nid in graph.nodes}
        for edge in graph.edges:
            if edge.from_node in graph.nodes and edge.to_node in graph.nodes:
                preds[edge.to_node].append(edge.from_node)
        depth: dict[str, int] = {}
        for nid in order:
            depth[nid] = max((depth[p] + 1 for p in preds[nid] if p in depth), default=0)
        columns: dict[int, list[str]] = {}
        for nid in order:
            columns.setdefault(depth[nid], []).append(nid)
        positions: dict[str, tuple[float, float]] = {}
        for col, ids in columns.items():
            heights = [node_height(graph.nodes[nid]) for nid in ids]
            y = -(sum(heights) + ROW_GAP * (len(ids) - 1)) / 2
            for nid, height in zip(ids, heights):
                positions[nid] = (col * (NODE_W + COLUMN_GAP), round(y, 1))
                y += height + ROW_GAP
        return positions

    def auto_layout(self) -> None:
        for node_id, pos in self._layout_positions(self._graph).items():
            item = self.node_items.get(node_id)
            if item is not None:
                item.setPos(QPointF(*pos))
        self.fit_to_view()
        self.graph_changed.emit()

    # ------------------------------------------------------------ nodes
    def add_node(self, node_type: str, *, pos: tuple[float, float] | None = None, node_id: str | None = None,
                 select: bool = True, **fields: Any) -> BaseNode:
        """Create a node of ``node_type`` (unique id unless given) and place it on the canvas."""
        if node_type not in NODE_REGISTRY:
            raise ValueError(f"Unknown node type '{node_type}'")
        nid = node_id or self._graph.next_node_id(node_type)
        if nid in self._graph.nodes:
            raise ValueError(f"A node with id '{nid}' already exists")
        # The default title is saved in the workflow manifest, so it uses the English type name.
        title = fields.pop("title", None) or f"{NODE_TYPE_LABELS.get(node_type, node_type)} {nid.rsplit('_', 1)[-1]}"
        node = create_node(node_type, nid, title=title, **fields)
        node.ui_pos = (float(pos[0]), float(pos[1])) if pos is not None else self._free_position(node)
        self._graph.add_node(node)
        self._add_node_item(node)
        if select:
            self.select_node(nid)
        self.graph_changed.emit()
        return node

    def remove_node(self, node_id: str) -> None:
        item = self.node_items.pop(node_id, None)
        self._graph.remove_node(node_id)
        for edge_item in [e for e in self.edge_items if node_id in (e.edge.from_node, e.edge.to_node)]:
            self.edge_items.remove(edge_item)
            self.scene.removeItem(edge_item)
        if item is not None:
            self.scene.removeItem(item)
        self._restyle_ports()
        self.graph_changed.emit()
        self._on_selection_changed()

    def node_item(self, node_id: str) -> NodeItem | None:
        return self.node_items.get(node_id)

    def refresh_node(self, node_id: str | None = None) -> None:
        """Repaint one node (or all) after its provider, title or flags changed."""
        items = [self.node_items[node_id]] if node_id in self.node_items else (
            list(self.node_items.values()) if node_id is None else [])
        for item in items:
            item.refresh()
        for edge_item in self.edge_items:
            edge_item.update()

    def _add_node_item(self, node: BaseNode) -> NodeItem:
        item = NodeItem(self, node)
        self.node_items[node.id] = item
        self.scene.addItem(item)
        return item

    def _free_position(self, node: BaseNode) -> tuple[float, float]:
        center = self.view.mapToScene(self.view.viewport().rect().center())
        x, y = center.x() - NODE_W / 2, center.y() - node_height(node) / 2
        while any(abs(item.pos().x() - x) < 30 and abs(item.pos().y() - y) < 30 for item in self.node_items.values()):
            x += 32.0
            y += 32.0
        return round(x, 1), round(y, 1)

    def _node_moved(self, item: NodeItem) -> None:
        for edge_item in self.edge_items:
            if item.node_id in (edge_item.edge.from_node, edge_item.edge.to_node):
                edge_item.update_path()

    # ------------------------------------------------------------ edges
    def connect_ports(self, from_node: str, from_port: str, to_node: str, to_port: str) -> tuple[bool, str]:
        """Add an edge if the graph allows it; otherwise show and return the reason."""
        try:
            edge = self._graph.connect_checked(from_node, from_port, to_node, to_port)
        except EdgeError as exc:
            self.show_message(str(exc))
            return False, str(exc)
        self._add_edge_item(edge)
        self._restyle_ports()
        self.clear_message()
        self.graph_changed.emit()
        return True, ""

    def remove_edge(self, edge: Edge) -> None:
        self._graph.edges = [e for e in self._graph.edges if e is not edge]
        for edge_item in [e for e in self.edge_items if e.edge is edge]:
            self.edge_items.remove(edge_item)
            self.scene.removeItem(edge_item)
        self._restyle_ports()
        self.graph_changed.emit()

    def port_connected(self, node_id: str, port: str, direction: str) -> bool:
        if direction == "in":
            return any(e.to_node == node_id and e.to_port == port for e in self._graph.edges)
        return any(e.from_node == node_id and e.from_port == port for e in self._graph.edges)

    def _add_edge_item(self, edge: Edge) -> EdgeItem | None:
        if edge.from_node not in self.node_items or edge.to_node not in self.node_items:
            return None  # dangling edge in a hand-written manifest: validate() reports it
        item = EdgeItem(self, edge)
        self.edge_items.append(item)
        self.scene.addItem(item)
        return item

    def _restyle_ports(self) -> None:
        for item in self.node_items.values():
            for port in (*item.in_ports.values(), *item.out_ports.values()):
                port._restyle()

    # ------------------------------------------------------------ selection
    def select_node(self, node_id: str) -> None:
        item = self.node_items.get(node_id)
        if item is None:
            return
        self._suspend_selection = True  # no transient "nothing selected" between the two steps
        try:
            self.scene.clearSelection()
            item.setSelected(True)
        finally:
            self._suspend_selection = False
        self._on_selection_changed()
        self.view.ensureVisible(item, 40, 40)

    def selected_node_id(self) -> str | None:
        nodes = [i for i in self.scene.selectedItems() if isinstance(i, NodeItem)]
        return nodes[0].node_id if len(nodes) == 1 else None

    def delete_selected(self) -> None:
        selected = list(self.scene.selectedItems())
        for item in selected:
            if isinstance(item, EdgeItem) and item in self.edge_items:
                self.remove_edge(item.edge)
        for item in selected:
            if isinstance(item, NodeItem) and item.node_id in self.node_items:
                self.remove_node(item.node_id)

    def _on_selection_changed(self) -> None:
        if not self._suspend_selection:
            self.node_selected.emit(self.selected_node_id())

    # ------------------------------------------------------------ capability validation
    def capability_matrix(self) -> CapabilityMatrix:
        """The matrix set with :meth:`set_capability_matrix`, else the cached/static one (no network)."""
        return self._matrix if self._matrix is not None else current_matrix()

    def set_capability_matrix(self, matrix: CapabilityMatrix | None) -> None:
        """Validate every node against ``matrix`` (``None``: follow the cached/static matrix)."""
        self._matrix = matrix
        self.refresh_node()
        self.matrix_changed.emit()

    def compatibility(self, node: BaseNode) -> Compatibility | None:
        """Whether ``node``'s provider/model can serve its modality (``None`` for input/RAG nodes)."""
        modality = node.modality
        if not modality:
            return None
        try:
            return self.capability_matrix().check(node.provider_id, modality, node.model_id)
        except Exception:  # noqa: BLE001 - validation problems must never break the editor
            return None

    def alternatives(self, node: BaseNode) -> list[Alternative]:
        """Compatible providers for ``node`` (cloud ones only where the node may use the cloud)."""
        modality = node.modality
        if not modality:
            return []
        try:
            return self.capability_matrix().alternatives(modality, exclude=node.provider_id,
                                                         allow_cloud=self.cloud_allowed(node)[0])
        except Exception:  # noqa: BLE001
            return []

    def incompatible_nodes(self) -> list[str]:
        return [nid for nid, item in self.node_items.items() if item.is_incompatible()]

    def set_node_target(self, node_id: str, provider_id: str, model_id: str | None = None) -> tuple[bool, str]:
        """Switch a node to ``provider_id`` (and ``model_id`` when given) in one step."""
        node = self._graph.nodes.get(node_id)
        if node is None:
            return False, tr("workflow_canvas.node_does_not_exist", "Node '{node_id}' does not exist.", node_id=node_id)
        ok, reason = self.set_node_provider(node_id, provider_id)
        if not ok:
            return ok, reason
        if model_id is not None and model_id != node.model_id:
            node.model_id = model_id
            self.refresh_node(node_id)
            self.node_changed.emit(node_id)
            self.graph_changed.emit()
        self.clear_message()
        return True, ""

    # ------------------------------------------------------------ providers & privacy flags
    def cloud_allowed(self, node: BaseNode) -> tuple[bool, str]:
        """Whether ``node`` may target a cloud provider, and why not."""
        if self._graph.privacy_mode == PrivacyMode.LOCAL_ONLY:
            return False, tr("workflow_canvas.blocked_local_only_mode", "Blocked: Local-Only mode")
        if node.local_only:
            return False, tr("workflow_canvas.blocked_node_is_local_only", "Blocked: node is Local only")
        return True, ""

    def set_node_provider(self, node_id: str, provider_id: str) -> tuple[bool, str]:
        """Retarget a node. Cloud providers are refused for Local-only nodes and in Local-Only mode."""
        node = self._graph.nodes.get(node_id)
        if node is None:
            return False, tr("workflow_canvas.node_does_not_exist", "Node '{node_id}' does not exist.", node_id=node_id)
        if provider_is_cloud(provider_id):
            allowed, reason = self.cloud_allowed(node)
            if not allowed:
                message = tr("workflow_canvas.reason_node_can_only_use_local", "{reason}. '{title}' can only use a local provider.",
                             reason=reason, title=node.title)
                self.show_message(message)
                return False, message
        if provider_id != node.provider_id:
            node.provider_id = provider_id
            node.set_cloud_approval(False)  # an approval covers one provider only
            self.refresh_node(node_id)
            self.node_changed.emit(node_id)
            self.graph_changed.emit()
        return True, ""

    def set_node_local_only(self, node_id: str, enabled: bool) -> str:
        """Mark a node sensitive. A cloud node is moved to the local engine; returns a notice."""
        node = self._graph.nodes.get(node_id)
        if node is None:
            return ""
        node.set_local_only(enabled)
        notice = ""
        if enabled and node.is_cloud:
            node.provider_id = LOCAL_PROVIDER_ID
            node.set_cloud_approval(False)
            notice = tr("workflow_canvas.node_now_runs_on_the_local", "'{title}' now runs on the local engine because it is Local only.",
                        title=node.title)
        self.refresh_node(node_id)
        self.node_changed.emit(node_id)
        self.graph_changed.emit()
        return notice

    def set_node_cloud_approval(self, node_id: str, approved: bool) -> bool:
        node = self._graph.nodes.get(node_id)
        if node is None or (approved and (not node.is_cloud or not self.cloud_allowed(node)[0])):
            return False
        node.set_cloud_approval(approved)
        self.refresh_node(node_id)
        self.node_changed.emit(node_id)
        self.graph_changed.emit()
        return True

    def build_node_menu(self, node_id: str) -> QMenu:
        """Context menu: execution target, privacy flags and delete."""
        from noelle.providers.registry import list_providers

        node = self._graph.nodes[node_id]
        menu = QMenu(self)
        target = menu.addMenu(tr("workflow_canvas.run_on", "Run on"))
        allowed, reason = self.cloud_allowed(node)
        for provider in list_providers():
            cloud = provider_is_cloud(provider.id)
            action = target.addAction(tr("workflow_canvas.provider_cloud", "{name} (Cloud)", name=provider.name) if cloud
                                      else tr("workflow_canvas.provider_local", "{name} (Local)", name=provider.name))
            action.setCheckable(True)
            action.setChecked(provider.id == node.provider_id)
            action.setData(provider.id)
            if cloud and not allowed:
                action.setEnabled(False)
                action.setToolTip(reason)
            action.triggered.connect(lambda _checked=False, pid=provider.id: self.set_node_provider(node_id, pid))
        item = self.node_items.get(node_id)
        if item is not None and item.is_incompatible():
            switch = menu.addMenu(tr("workflow_canvas.switch_to_a_compatible_provider", "Switch to a compatible provider"))
            options = self.alternatives(node)
            for option in options:
                action = switch.addAction(option.label())
                action.triggered.connect(lambda _checked=False, o=option: self.set_node_target(
                    node_id, o.provider_id, o.model_id or None))
            if not options:
                none = switch.addAction(tr("workflow_canvas.no_compatible_provider_is_available", "No compatible provider is available"))
                none.setEnabled(False)
        local_only = menu.addAction(tr("workflow_canvas.local_only_sensitive", "Local only (sensitive)"))
        local_only.setCheckable(True)
        local_only.setChecked(node.local_only)
        local_only.triggered.connect(lambda checked: self._menu_local_only(node_id, checked))
        name = describe_provider(node.provider_id)[0]
        approve = menu.addAction(tr("workflow_canvas.always_allow_sending_to_name", "Always allow sending to {name}", name=name) if node.is_cloud
                                 else tr("workflow_canvas.always_allow_sending_to_the", "Always allow sending to the cloud"))
        approve.setCheckable(True)
        approve.setChecked(node.cloud_approved)
        approve.setEnabled(node.is_cloud and allowed)
        approve.triggered.connect(lambda checked: self.set_node_cloud_approval(node_id, checked))
        menu.addSeparator()
        delete = menu.addAction(tr("workflow_canvas.delete_node", "Delete node"))
        delete.triggered.connect(lambda: self.remove_node(node_id))
        return menu

    def _menu_local_only(self, node_id: str, enabled: bool) -> None:
        notice = self.set_node_local_only(node_id, enabled)
        if notice:
            self.show_message(notice, "info")

    # ------------------------------------------------------------ run status
    def set_node_status(self, node_id: str, status: str) -> None:
        item = self.node_items.get(node_id)
        if item is not None:
            item.set_status(status or None)

    def clear_statuses(self) -> None:
        for item in self.node_items.values():
            item.set_status(None)

    # ------------------------------------------------------------ view
    def fit_to_view(self) -> None:
        rect = self.scene.itemsBoundingRect()
        if rect.isNull() or not self.node_items:
            self.view.resetTransform()
            self.view.centerOn(0.0, 0.0)
            return
        rect = rect.adjusted(-60.0, -60.0, 60.0, 60.0)
        self.view.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        zoom = self.view.zoom()
        if zoom > 1.0 or zoom < MIN_ZOOM:
            self.view.resetTransform()
            if zoom < MIN_ZOOM:
                self.view.scale(MIN_ZOOM, MIN_ZOOM)
            self.view.centerOn(rect.center())

    def showEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if not self._fitted_once:
            self._fitted_once = True
            QTimer.singleShot(0, self._deferred_fit)

    def _deferred_fit(self) -> None:
        # Runs from the event loop: the canvas may have been closed in the meantime.
        if widget_alive(self) and widget_alive(self.scene):
            self.fit_to_view()

    # ------------------------------------------------------------ messages
    def show_message(self, text: str, kind: str = "warning") -> None:
        self._message = text
        color = {"info": "INFO", "warning": "WARNING", "danger": "DANGER"}.get(kind, "WARNING")
        self.message_label.setStyleSheet(f"color: {_color(color).name()};")
        self.message_label.setText(text)
        self.message_label.setVisible(bool(text))
        self.message_changed.emit(kind, text)

    def clear_message(self) -> None:
        if self._message:
            self._message = ""
            self.message_label.clear()
            self.message_label.setVisible(False)
            self.message_changed.emit("info", "")

    def message(self) -> str:
        return self._message
