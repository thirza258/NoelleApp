"""Offscreen tests for the drag-and-drop workflow canvas."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QDropEvent, QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from noelle.app.ui.widgets.workflow_canvas import NODE_MIME, WorkflowCanvas, _color
from noelle.providers import registry
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import create_node

pytestmark = pytest.mark.e2e
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def canvas(qtbot: Any) -> WorkflowCanvas:
    widget = WorkflowCanvas(WorkflowGraph(name="canvas-test", privacy_mode=PrivacyMode.HYBRID))
    widget.resize(1200, 760)
    qtbot.addWidget(widget)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _mouse(canvas: WorkflowCanvas, kind: QEvent.Type, scene_pos: QPointF, *, pressed: bool) -> None:
    """Send one synthetic mouse event to the canvas viewport at a scene position."""
    view = canvas.view
    local = QPointF(view.mapFromScene(scene_pos))
    global_pos = QPointF(view.viewport().mapToGlobal(local.toPoint()))
    button = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else Qt.MouseButton.LeftButton
    buttons = Qt.MouseButton.LeftButton if pressed else Qt.MouseButton.NoButton
    event = QMouseEvent(kind, local, global_pos, button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(view.viewport(), event)


def _drag(canvas: WorkflowCanvas, start: QPointF, end: QPointF) -> None:
    _mouse(canvas, QEvent.Type.MouseButtonPress, start, pressed=True)
    middle = QPointF((start.x() + end.x()) / 2, (start.y() + end.y()) / 2)
    _mouse(canvas, QEvent.Type.MouseMove, middle, pressed=True)
    _mouse(canvas, QEvent.Type.MouseMove, end, pressed=True)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, end, pressed=False)


def _port(canvas: WorkflowCanvas, node_id: str, port: str, direction: str) -> QPointF:
    item = canvas.node_item(node_id)
    assert item is not None
    return item.port_anchor(port, direction)


def _three_nodes(canvas: WorkflowCanvas) -> tuple[str, str, str]:
    a = canvas.add_node("input", pos=(0, 0), parameters={"value": "hello"}).id
    b = canvas.add_node("llm", pos=(340, 0)).id
    c = canvas.add_node("llm", pos=(680, 0), provider_id="openai", model_id="gpt-4o").id
    canvas.fit_to_view()
    return a, b, c


def test_palette_and_api_add_nodes_with_unique_ids(canvas: WorkflowCanvas, qtbot: Any) -> None:
    qtbot.mouseClick(canvas.palette_buttons["input"], Qt.MouseButton.LeftButton)
    qtbot.mouseClick(canvas.palette_buttons["llm"], Qt.MouseButton.LeftButton)
    qtbot.mouseClick(canvas.palette_buttons["llm"], Qt.MouseButton.LeftButton)
    assert list(canvas.graph.nodes) == ["in_1", "llm_1", "llm_2"]
    assert set(canvas.node_items) == {"in_1", "llm_1", "llm_2"}
    positions = [canvas.graph.nodes[n].ui_pos for n in canvas.graph.nodes]
    assert len(set(positions)) == 3  # new nodes do not stack on top of each other
    assert canvas.selected_node_id() == "llm_2"  # a new node is selected for the inspector

    item = canvas.node_item("llm_1")
    assert item is not None
    assert set(item.in_ports) == {"prompt", "context", "system"}
    assert set(item.out_ports) == {"text", "response"}

    canvas.remove_node("llm_1")
    assert canvas.add_node("llm").id == "llm_1"


def test_dragging_from_an_output_port_to_an_input_port_creates_an_edge(canvas: WorkflowCanvas) -> None:
    a, b, c = _three_nodes(canvas)
    _drag(canvas, _port(canvas, a, "text", "out"), _port(canvas, b, "prompt", "in"))
    assert [(e.from_node, e.from_port, e.to_node, e.to_port) for e in canvas.graph.edges] == [
        (a, "text", b, "prompt")]
    assert len(canvas.edge_items) == 1

    # Reverse direction (input -> output) works too.
    _drag(canvas, _port(canvas, c, "prompt", "in"), _port(canvas, b, "text", "out"))
    assert (b, "text", c, "prompt") in [(e.from_node, e.from_port, e.to_node, e.to_port) for e in canvas.graph.edges]

    # Dropping on a card body picks the first free input; dropping on the background does nothing.
    item_c = canvas.node_item(c)
    assert item_c is not None
    _drag(canvas, _port(canvas, a, "output", "out"), item_c.mapToScene(QPointF(110, 20)))
    assert (a, "output", c, "context") in [(e.from_node, e.from_port, e.to_node, e.to_port)
                                           for e in canvas.graph.edges]
    count = len(canvas.graph.edges)
    _drag(canvas, _port(canvas, a, "image", "out"), QPointF(300, 900))
    assert len(canvas.graph.edges) == count
    assert not canvas.view.linking


def test_self_loops_cycles_and_duplicates_are_rejected_with_a_visible_reason(canvas: WorkflowCanvas) -> None:
    a, b, c = _three_nodes(canvas)
    assert canvas.connect_ports(a, "text", b, "prompt") == (True, "")
    assert canvas.connect_ports(b, "text", c, "prompt") == (True, "")

    ok, reason = canvas.connect_ports(c, "text", b, "context")
    assert not ok and "cycle" in reason
    assert canvas.message() == reason
    assert canvas.message_label.isVisible() and "cycle" in canvas.message_label.text()

    ok, reason = canvas.connect_ports(a, "text", b, "prompt")
    assert not ok and "already connected" in reason

    # A self-loop drawn with the mouse is refused with the reason shown.
    _drag(canvas, _port(canvas, b, "response", "out"), _port(canvas, b, "system", "in"))
    assert "itself" in canvas.message()
    assert len(canvas.graph.edges) == 2 and len(canvas.edge_items) == 2

    # A valid connection clears the message.
    assert canvas.connect_ports(a, "text", c, "context")[0]
    assert canvas.message() == "" and not canvas.message_label.isVisible()


def test_selection_drives_the_inspector_signal_and_delete_removes(canvas: WorkflowCanvas, qtbot: Any) -> None:
    a, b, c = _three_nodes(canvas)
    canvas.connect_ports(a, "text", b, "prompt")
    canvas.connect_ports(b, "text", c, "prompt")

    with qtbot.waitSignal(canvas.node_selected) as blocker:
        canvas.select_node(b)
    assert blocker.args == [b]

    canvas.view.setFocus()
    QApplication.sendEvent(canvas.view, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete,
                                                  Qt.KeyboardModifier.NoModifier))
    assert b not in canvas.graph.nodes and b not in canvas.node_items
    assert canvas.graph.edges == [] and canvas.edge_items == []
    assert canvas.selected_node_id() is None

    canvas.connect_ports(a, "text", c, "prompt")
    canvas.scene.clearSelection()
    canvas.edge_items[0].setSelected(True)
    canvas.delete_selected()
    assert canvas.graph.edges == [] and set(canvas.graph.nodes) == {a, c}


def test_ctrl_wheel_zooms_and_background_drag_pans(canvas: WorkflowCanvas) -> None:
    _three_nodes(canvas)
    view = canvas.view
    before = view.zoom()
    center = QPointF(view.viewport().rect().center())

    def wheel(modifiers: Qt.KeyboardModifier) -> None:
        event = QWheelEvent(center, QPointF(view.viewport().mapToGlobal(center.toPoint())), QPoint(0, 0),
                            QPoint(0, 240), Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase,
                            False)
        QApplication.sendEvent(view.viewport(), event)

    wheel(Qt.KeyboardModifier.ControlModifier)
    assert view.zoom() > before
    zoomed = view.zoom()
    wheel(Qt.KeyboardModifier.NoModifier)
    assert view.zoom() == pytest.approx(zoomed)
    for _ in range(40):
        view.zoom_by(10.0)
    assert view.zoom() <= 2.5 + 1e-6

    view.resetTransform()
    bar = view.horizontalScrollBar()
    start_value = bar.value()
    empty = view.mapToScene(QPoint(20, view.viewport().height() - 20))
    assert view.node_at(view.mapFromScene(empty)) is None
    _drag(canvas, empty, QPointF(empty.x() + 150, empty.y()))
    assert bar.value() != start_value


def test_cloud_nodes_are_tagged_with_border_badge_and_destination(canvas: WorkflowCanvas,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    class NoUrlProvider:
        id = "acme-cloud"
        name = "Acme Cloud"
        is_local = False

    registry.ensure_default_providers()
    monkeypatch.setitem(registry._registry, "acme-cloud", NoUrlProvider())
    local = canvas.add_node("llm", provider_id="local")
    openai = canvas.add_node("llm", provider_id="openai", model_id="gpt-4o")
    router = canvas.add_node("vision", provider_id="openrouter")
    acme = canvas.add_node("tts", provider_id="acme-cloud")
    canvas.connect_ports(local.id, "text", openai.id, "prompt")

    local_item, openai_item = canvas.node_item(local.id), canvas.node_item(openai.id)
    assert local_item is not None and openai_item is not None
    assert (local_item.badge_text(), local_item.destination_text()) == ("LOCAL", "")
    assert (openai_item.badge_text(), openai_item.destination_text()) == ("CLOUD", "api.openai.com")
    assert canvas.node_item(router.id).destination_text() == "openrouter.ai"  # type: ignore[union-attr]
    assert canvas.node_item(acme.id).destination_text() == "acme-cloud"  # type: ignore[union-attr]
    assert openai_item.border_color() == _color("INFO")
    assert local_item.border_color() != openai_item.border_color()
    assert "api.openai.com" in openai_item.footer_text() and "api.openai.com" in openai_item.toolTip()
    assert canvas.edge_items[0].carries_to_cloud()

    canvas.set_node_cloud_approval(openai.id, True)
    assert "always allowed" in openai_item.footer_text()


def test_local_only_mode_and_sensitive_nodes_block_cloud_targets(canvas: WorkflowCanvas) -> None:
    node = canvas.add_node("llm", provider_id="local")
    assert canvas.set_node_provider(node.id, "openai") == (True, "")
    canvas.set_node_cloud_approval(node.id, True)
    assert node.cloud_approved

    notice = canvas.set_node_local_only(node.id, True)
    assert node.provider_id == "local" and "local engine" in notice
    assert not node.cloud_approved
    ok, reason = canvas.set_node_provider(node.id, "openrouter")
    assert not ok and "Local only" in reason and node.provider_id == "local"
    menu = canvas.build_node_menu(node.id)
    run_on = next(a.menu() for a in menu.actions() if a.text() == "Run on")
    cloud_actions = [a for a in run_on.actions() if a.data() in ("openai", "openrouter")]
    assert cloud_actions and not any(a.isEnabled() for a in cloud_actions)
    assert all(a.isEnabled() for a in run_on.actions() if a.data() == "local")

    canvas.set_node_local_only(node.id, False)
    canvas.graph.privacy_mode = PrivacyMode.LOCAL_ONLY
    ok, reason = canvas.set_node_provider(node.id, "openai")
    assert not ok and "Local-Only mode" in reason

    canvas.graph.privacy_mode = PrivacyMode.HYBRID
    cloud = canvas.add_node("llm", provider_id="openai")
    canvas.graph.privacy_mode = PrivacyMode.LOCAL_ONLY
    canvas.refresh_node()
    item = canvas.node_item(cloud.id)
    assert item is not None and item.is_blocked()
    assert "Local-Only" in item.footer_text() and item.border_color() == _color("DANGER")


def test_run_status_colours(canvas: WorkflowCanvas) -> None:
    node = canvas.add_node("llm", provider_id="openai")
    item = canvas.node_item(node.id)
    assert item is not None
    for status, colour, text in (("awaiting_consent", "WARNING", "approval"), ("running", "INFO", "Running"),
                                 ("done", "SUCCESS", "Done"), ("error", "DANGER", "Failed"),
                                 ("denied", "DANGER", "not allowed")):
        canvas.set_node_status(node.id, status)
        assert item.status == status
        assert item.border_color() == _color(colour)
        assert text in item.footer_text()
    canvas.clear_statuses()
    assert item.status is None
    canvas.set_node_status("ghost", "running")  # unknown ids are ignored


def test_positions_and_edges_round_trip_through_save_and_load(canvas: WorkflowCanvas, qtbot: Any,
                                                              tmp_path: Path) -> None:
    a, b, c = _three_nodes(canvas)
    canvas.connect_ports(a, "text", b, "prompt")
    canvas.connect_ports(b, "text", c, "prompt")
    canvas.node_item(b).setPos(QPointF(321.5, 147.25))  # type: ignore[union-attr]
    assert canvas.graph.nodes[b].ui_pos == (321.5, 147.25)

    # Dragging a card with the mouse also updates the stored position.
    item_a = canvas.node_item(a)
    assert item_a is not None
    grab = item_a.mapToScene(QPointF(60, 12))
    _drag(canvas, grab, QPointF(grab.x() + 40, grab.y() + 30))
    assert canvas.graph.nodes[a].ui_pos == pytest.approx((40.0, 30.0), abs=1.5)

    canvas.graph.privacy_mode = PrivacyMode.CLOUD_ONLY
    canvas.graph.save(tmp_path / "flow.yaml")
    loaded = WorkflowGraph.load(tmp_path / "flow.yaml")
    other = WorkflowCanvas(loaded)
    qtbot.addWidget(other)
    assert {nid: item.pos().toTuple() for nid, item in other.node_items.items()} == {
        nid: node.ui_pos for nid, node in canvas.graph.nodes.items()}
    assert [e.to_dict() for e in other.graph.edges] == [e.to_dict() for e in canvas.graph.edges]
    assert len(other.edge_items) == 2 and other.graph.privacy_mode is PrivacyMode.CLOUD_ONLY


def test_graphs_without_positions_are_laid_out_left_to_right(canvas: WorkflowCanvas) -> None:
    graph = WorkflowGraph()
    for nid, ntype in (("in_1", "input"), ("llm_1", "llm"), ("llm_2", "llm"), ("tts_1", "tts")):
        graph.add_node(create_node(ntype, nid))
    graph.connect("in_1", "text", "llm_1", "prompt")
    graph.connect("in_1", "text", "llm_2", "prompt")
    graph.connect("llm_1", "text", "tts_1", "text")
    canvas.set_graph(graph)
    x = {nid: node.ui_pos[0] for nid, node in graph.nodes.items()}
    assert x["in_1"] < x["llm_1"] == x["llm_2"] < x["tts_1"]
    assert graph.nodes["llm_1"].ui_pos != graph.nodes["llm_2"].ui_pos


def test_dropping_a_palette_item_adds_a_node_at_the_drop_point(canvas: WorkflowCanvas) -> None:
    mime = QMimeData()
    mime.setData(NODE_MIME, b"vision")
    view = canvas.view
    point = QPointF(view.viewport().rect().center())
    event = QDropEvent(point, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.NoModifier)
    view.dropEvent(event)
    assert list(canvas.graph.nodes) == ["vision_1"]
    item = canvas.node_item("vision_1")
    assert item is not None
    assert item.sceneBoundingRect().contains(view.mapToScene(point.toPoint()))
