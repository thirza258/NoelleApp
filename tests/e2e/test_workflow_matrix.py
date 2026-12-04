"""Offscreen: the canvas and inspector validate nodes against the capability matrix (PRD §3).

An STT node on an LLM-only provider is flagged on the canvas, the inspector explains why and
offers compatible alternatives that switch the node in one click, and Run is refused before
any consent prompt. Model pickers list discovered models; PRD §4 parameters get controls.
"""

from __future__ import annotations

import os
from typing import Any, Iterator

import pytest
from PySide6.QtWidgets import QComboBox, QMessageBox

from noelle.app.ui.pages.workflow_page import WorkflowPage
from noelle.app.ui.widgets.workflow_canvas import WorkflowCanvas, _color
from noelle.providers import discovery, registry
from noelle.providers.base import NodeResponse, ProviderCapabilities, TelemetryRecord
from noelle.providers.discovery import CapabilityMatrix, DiscoveryService, ModelInfo, static_entry
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import create_node

pytestmark = pytest.mark.e2e
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class FakeLocal:
    id, name, is_local = "local", "Fake local engine", True

    def __init__(self) -> None:
        self.requests: list[Any] = []

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider_id="local", display_name=self.name, is_local=True,
                                    modalities={"llm", "embedding", "stt", "tts", "vision"})

    def estimate_cost(self, _request: Any) -> float:
        return 0.0

    def execute(self, request: Any) -> NodeResponse:
        self.requests.append(request)
        return NodeResponse(output="ok", telemetry=TelemetryRecord(latency_ms=1.0), provider_id="local",
                            model_id=request.model)


@pytest.fixture()
def ctx(qapp: Any) -> Any:
    from noelle.app import main as appmain

    context = appmain.build_context()
    context.settings.set("discovery.auto_refresh", False)
    return context


@pytest.fixture()
def fake_local(ctx: Any, monkeypatch: pytest.MonkeyPatch) -> FakeLocal:
    registry.ensure_default_providers()
    local = FakeLocal()
    monkeypatch.setitem(registry._registry, "local", local)
    return local


@pytest.fixture()
def page(ctx: Any, fake_local: FakeLocal, qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[WorkflowPage]:
    widget = WorkflowPage(ctx)
    widget.confirmations = []  # type: ignore[attr-defined]

    def confirm(graph: WorkflowGraph) -> bool:
        widget.confirmations.append(graph.privacy_mode)  # type: ignore[attr-defined]
        return True

    monkeypatch.setattr(widget, "_confirm_cloud_run", confirm)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: pytest.fail("unexpected error box"))
    qtbot.addWidget(widget)
    widget.resize(1300, 860)
    widget.show()
    yield widget
    widget.shutdown()
    qtbot.waitUntil(lambda: not widget._running, timeout=10_000)


def _static_matrix() -> CapabilityMatrix:
    return CapabilityMatrix(providers={p.id: static_entry(p) for p in registry.list_providers()})


def test_canvas_flags_an_stt_node_on_an_llm_only_provider(qtbot: Any, fake_local: FakeLocal) -> None:
    canvas = WorkflowCanvas(WorkflowGraph(name="matrix", privacy_mode=PrivacyMode.HYBRID))
    qtbot.addWidget(canvas)
    canvas.resize(1100, 700)
    canvas.show()
    canvas.set_capability_matrix(_static_matrix())
    stt = canvas.add_node("stt", provider_id="openrouter", model_id="deepseek/deepseek-chat").id
    llm = canvas.add_node("llm", provider_id="openrouter", model_id="deepseek/deepseek-chat").id

    item = canvas.node_item(stt)
    assert item is not None and item.is_incompatible()
    assert canvas.incompatible_nodes() == [stt]
    assert "Incompatible: OpenRouter Gateway cannot run speech to text nodes." in item.toolTip()
    assert "Compatible: Fake local engine (on this device)" in item.toolTip()
    assert item.footer_text().startswith("⚠ Incompatible provider")
    assert item.border_color() == _color("DANGER")
    assert not canvas.node_item(llm).is_incompatible()
    canvas.grab()  # paints the "!" badge without errors

    menu = canvas.build_node_menu(stt)
    switch = next(a.menu() for a in menu.actions() if a.text() == "Switch to a compatible provider")
    options = [a for a in switch.actions() if a.isEnabled()]
    assert options and options[0].text().startswith("Fake local engine (on this device)")
    options[0].trigger()
    assert canvas.graph.nodes[stt].provider_id == "local"
    assert not canvas.node_item(stt).is_incompatible() and canvas.incompatible_nodes() == []


def test_local_only_nodes_are_only_offered_local_alternatives(qtbot: Any, fake_local: FakeLocal) -> None:
    canvas = WorkflowCanvas(WorkflowGraph(name="matrix", privacy_mode=PrivacyMode.HYBRID))
    qtbot.addWidget(canvas)
    node = canvas.add_node("stt", provider_id="anthropic")
    assert any(not a.on_device for a in canvas.alternatives(node))
    canvas.graph.privacy_mode = PrivacyMode.LOCAL_ONLY
    assert canvas.alternatives(node) and all(a.on_device for a in canvas.alternatives(node))


def test_inspector_explains_and_switches_to_a_compatible_alternative(page: WorkflowPage, qtbot: Any) -> None:
    graph = WorkflowGraph(name="inspect", privacy_mode=PrivacyMode.HYBRID)
    graph.add_node(create_node("input", "in_1", parameters={"value": "audio"}))
    graph.add_node(create_node("stt", "stt_1", title="Transcribe", provider_id="anthropic",
                               model_id="claude-opus-5-5"))
    graph.connect("in_1", "output", "stt_1", "audio")
    page.set_graph(graph)
    page.canvas.select_node("stt_1")

    assert not page.compat_banner.isHidden()
    assert "cannot run speech to text" in page.compat_banner.text.text()
    assert not page.alternatives_host.isHidden() and page.alternative_buttons
    first = page.alternative_buttons[0]
    assert first.text().startswith("Use Fake local engine (on this device)")
    labels = [b.text() for b in page.alternative_buttons]
    assert any("OpenAI Direct API (cloud) · whisper-1" in text for text in labels)

    first.click()
    assert graph.nodes["stt_1"].provider_id == "local"
    assert page.compat_banner.isHidden() and page.alternatives_host.isHidden()
    assert page.provider_combo.currentData() == "local"
    assert "Switched to Fake local engine" in page.inspector_hint.text()


def test_run_is_refused_before_any_consent_prompt(page: WorkflowPage, fake_local: FakeLocal) -> None:
    graph = WorkflowGraph(name="refuse", privacy_mode=PrivacyMode.HYBRID)
    graph.add_node(create_node("input", "in_1", parameters={"value": "x"}))
    graph.add_node(create_node("tts", "tts_1", title="Speak", provider_id="anthropic"))
    graph.connect("in_1", "text", "tts_1", "text")
    page.set_graph(graph)
    page.run_btn.click()
    assert not page._running
    assert page.confirmations == []  # type: ignore[attr-defined]
    assert page.run_banner_kind() == "danger"
    assert "Run refused: incompatible provider" in page.run_banner_text() and "'Speak'" in page.run_banner_text()
    assert page.canvas.node_item("tts_1").status == "error"
    assert fake_local.requests == []


def test_model_picker_lists_discovered_models_and_startup_refresh_runs_off_thread(
        ctx: Any, fake_local: FakeLocal, qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_ollama(_svc: Any, _provider: Any, _client: Any, _key: Any) -> list[ModelInfo]:
        return [ModelInfo("llama3.2:latest", ("llm",), reported=True),
                ModelInfo("nomic-embed-text:latest", ("embedding",), reported=True)]

    service = DiscoveryService(cache_path=tmp_path / "caps.json", fetchers={"ollama": fake_ollama},
                               environment_scan=lambda _facts: {"source": "shell", "backends": {}, "engines": {}})
    discovery.set_service(service)
    # Enabled directly (not through the setting) so a suite-wide "no startup discovery" fixture
    # cannot silently skip this test's startup path.
    monkeypatch.setattr(discovery, "automatic_refresh_enabled", lambda _settings=None: True)
    try:
        widget = WorkflowPage(ctx)
        qtbot.addWidget(widget)
        qtbot.waitUntil(lambda: "Providers checked" in widget.discovery_status.text(), timeout=10_000)
        assert "Ollama (local server): 2 models" in widget.discovery_status.text()

        widget.canvas.select_node("llm_1")
        index = widget.provider_combo.findData("ollama")
        assert index >= 0
        widget.provider_combo.setCurrentIndex(index)
        items = [widget.model_combo.itemText(i) for i in range(widget.model_combo.count())]
        assert items == ["llama3.2:latest"]  # only models that can serve this LLM node
        widget.model_combo.setCurrentIndex(0)
        assert widget.graph.nodes["llm_1"].model_id == "llama3.2:latest"
        assert not widget.canvas.node_item("llm_1").is_incompatible()

        widget.model_edit.setText("nomic-embed-text:latest")  # an embedding model on an LLM node
        assert widget.canvas.node_item("llm_1").is_incompatible()
        assert "does not support text generation" in widget.compat_banner.text.text()
    finally:
        discovery.set_service(None)


def test_parameter_controls_write_node_parameters_and_never_on_selection(page: WorkflowPage) -> None:
    page.canvas.select_node("tts_1")
    rate = page.param_widgets["sample_rate"]
    assert isinstance(rate, QComboBox)
    rate.setCurrentIndex(rate.findData(48_000))
    assert page.graph.nodes["tts_1"].parameters["sample_rate"] == 48_000

    before = {nid: dict(node.parameters) for nid, node in page.graph.nodes.items()}
    for nid in ("llm_1", "stt_1", "tts_1", "in_1", "llm_1"):
        page.canvas.select_node(nid)
    assert {nid: dict(node.parameters) for nid, node in page.graph.nodes.items()} == before
    page.canvas.select_node("tts_1")
    assert page.param_widgets["sample_rate"].currentData() == 48_000

    page.canvas.select_node("llm_1")
    assert set(page.param_widgets) == {"temperature", "top_p", "max_tokens", "context_limit", "truncation", "stream"}
    page.param_widgets["context_limit"].setValue(4096)
    page.param_widgets["stream"].setChecked(True)
    assert page.graph.nodes["llm_1"].parameters["context_limit"] == 4096
    assert page.graph.nodes["llm_1"].parameters["stream"] is True


def test_runs_recompute_the_vram_limit_for_this_machine(page: WorkflowPage, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import noelle.app.context as app_context
    from noelle.app.ui.pages import workflow_page

    graph = WorkflowGraph(name="vram", privacy_mode=PrivacyMode.HYBRID)
    graph.add_node(create_node("llm", "known", provider_id="local", model_id="Org/Known",
                               parameters={"vram_context_limit": 999_999}))
    graph.add_node(create_node("llm", "missing", provider_id="local", model_id="Org/Missing",
                               parameters={"vram_context_limit": 123}))
    graph.add_node(create_node("llm", "cloud", provider_id="openai", model_id="gpt-4o"))
    records = {"known": object(), "missing": None}
    fake_ctx = SimpleNamespace(assess=lambda _summary: SimpleNamespace(context_tokens=16_384))
    monkeypatch.setattr(app_context, "summary_from_record", lambda record: record)
    workflow_page._apply_vram_limits(fake_ctx, graph, records)
    assert graph.nodes["known"].parameters["vram_context_limit"] == 16_384  # a saved value is replaced
    assert "vram_context_limit" not in graph.nodes["missing"].parameters  # stale value dropped
    assert "vram_context_limit" not in graph.nodes["cloud"].parameters

    assert set(page._local_llm_records(graph)) == {"known", "missing"}


def test_vram_limit_is_shown_for_local_llm_nodes(page: WorkflowPage) -> None:
    page.canvas.select_node("llm_1")
    node = page.graph.nodes["llm_1"]
    node.provider_id = "local"
    node.parameters["vram_context_limit"] = 8192
    page._on_node_selected("llm_1")
    assert "clamped to 8,192 tokens" in page.vram_label.text()
    assert node.build_request({"prompt": "x"}).extra["context_limit"] == 8192
