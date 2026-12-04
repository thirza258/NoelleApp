"""E2E UI test for WorkflowPage in offscreen PySide6 environment."""

from __future__ import annotations

import os
from typing import Any
import pytest
from PySide6.QtCore import Qt

from noelle.app.ui.pages.workflow_page import WorkflowPage
from noelle.workflow.graph import PrivacyMode

pytestmark = pytest.mark.e2e
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def ctx(qapp: Any) -> Any:
    from noelle.app import main as appmain
    context = appmain.build_context()
    context.settings.set("discovery.auto_refresh", False)  # no provider probing from tests
    return context


def test_workflow_page_instantiation_and_templates(ctx: Any, qtbot: Any) -> None:
    from noelle.providers.registry import get_provider

    # The app must register the worker-backed provider, not an unconnected default.
    assert getattr(get_provider("local"), "runtime_client", None) is ctx.runtime
    page = WorkflowPage(ctx)
    qtbot.addWidget(page)
    page.show()

    # Initial template loaded onto the canvas
    assert page.canvas.node_items
    assert set(page.canvas.node_items) == set(page.graph.nodes)
    assert len(page.canvas.edge_items) == len(page.graph.edges)

    # Test template switching
    idx = page.template_combo.findData("embedding_lab")
    page.template_combo.setCurrentIndex(idx)
    qtbot.wait(50)
    assert page.graph.name == "embedding_lab"
    assert page.canvas.graph is page.graph
    assert set(page.canvas.node_items) == {"in_1", "emb_local", "emb_cloud"}

    # Test privacy mode selector
    p_idx = page.privacy_combo.findData(PrivacyMode.LOCAL_ONLY)
    page.privacy_combo.setCurrentIndex(p_idx)
    qtbot.wait(50)
    assert page.graph.privacy_mode == PrivacyMode.LOCAL_ONLY
    assert page.canvas.node_item("emb_cloud").is_blocked()

    # Test decision advisor tab recalculation
    page.queries_spin.setValue(100_000)
    qtbot.wait(50)
    assert "Dedicated Local Workstation" in page.decision_banner.text.text()


def test_selecting_nodes_never_rewrites_their_providers(ctx: Any, qtbot: Any) -> None:
    """Regression: populating the inspector used to save the previous node's provider into the new one."""
    page = WorkflowPage(ctx)
    qtbot.addWidget(page)
    page.show()
    before = {nid: node.provider_id for nid, node in page.graph.nodes.items()}
    assert before["llm_1"] == "openrouter" and before["stt_1"] == "local"

    for nid in ("llm_1", "stt_1", "llm_1", "tts_1", "in_1", "llm_1"):
        page.canvas.select_node(nid)
        assert page._selected_node_id == nid
        assert page.provider_combo.currentData() == before[nid]
        assert page.node_title_edit.text() == page.graph.nodes[nid].title

    assert {nid: node.provider_id for nid, node in page.graph.nodes.items()} == before


def test_workflow_page_execution(ctx: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.providers import registry
    from noelle.providers.base import NodeResponse, ProviderCapabilities, TelemetryRecord

    registry.ensure_default_providers()

    class FakeLocal:
        id = "local"
        name = "Fake local"
        is_local = True

        def get_capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(provider_id="local", display_name=self.name, is_local=True,
                                        modalities={"llm", "tts", "stt", "embedding", "vision", "rag"})

        def estimate_cost(self, _request: Any) -> float:
            return 0.0

        def execute(self, request: Any) -> NodeResponse:
            output = b"RIFF" if request.modality_str == "tts" else "jawaban lokal"
            return NodeResponse(output=output, telemetry=TelemetryRecord(latency_ms=1.0),
                                provider_id="local", model_id=request.model or "local")

    # Installed after build_context() (which registers the worker-backed provider); restored on teardown.
    monkeypatch.setitem(registry._registry, "local", FakeLocal())
    page = WorkflowPage(ctx)
    qtbot.addWidget(page)
    page.show()

    # Load a purely local template to avoid confirmation dialogs
    idx = page.template_combo.findData("embedding_lab")
    page.template_combo.setCurrentIndex(idx)
    # Ensure all nodes are local
    for node in page.graph.nodes.values():
        node.provider_id = "local"

    qtbot.mouseClick(page.run_btn, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: page.telemetry_table.rowCount() > 0, timeout=5000)
    assert "Latency" in page.stat_latency.text()
    qtbot.waitUntil(lambda: page.run_banner_kind() == "success", timeout=5000)
    assert all(page.canvas.node_item(nid).status == "done" for nid in page.graph.nodes)
