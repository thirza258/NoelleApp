"""Offscreen end-to-end runs: canvas-built graphs, payload review dialog and granular authorization."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from PySide6.QtCore import QThread
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox

from noelle.app.ui.pages.workflow_page import WorkflowPage
from noelle.app.ui.widgets.payload_inspector import (
    PREVIEW_CHAR_LIMIT,
    PayloadConsentGate,
    PayloadInspectorDialog,
)
from noelle.providers import registry
from noelle.providers.base import NodeResponse, ProviderCapabilities, TelemetryRecord
from noelle.workflow.consent import ConsentDecision, DispatchPreview
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.runner import WorkflowRunner

pytestmark = pytest.mark.e2e
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class RecordingProvider:
    """Fake provider recording each request it receives and the thread it ran on."""

    def __init__(self, provider_id: str, *, is_local: bool, name: str, base_url: str | None = None) -> None:
        self.id = provider_id
        self.name = name
        self.is_local = is_local
        if base_url is not None:
            self.base_url = base_url
        self.requests: list[Any] = []
        self.threads: list[threading.Thread] = []

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider_id=self.id, display_name=self.name, is_local=self.is_local,
                                    modalities={"llm", "embedding", "stt", "tts", "vision"})

    def estimate_cost(self, _request: Any) -> float:
        return 0.0

    def execute(self, request: Any) -> NodeResponse:
        self.requests.append(request)
        self.threads.append(threading.current_thread())
        return NodeResponse(output=f"{self.id} answer {len(self.requests)}",
                            telemetry=TelemetryRecord(latency_ms=1.0, output_tokens=2),
                            provider_id=self.id, model_id=request.model or self.id)


@pytest.fixture()
def ctx(qapp: Any) -> Any:
    from noelle.app import main as appmain
    context = appmain.build_context()
    context.settings.set("discovery.auto_refresh", False)  # no provider probing from tests
    return context


@pytest.fixture()
def fakes(ctx: Any, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    # After build_context(): it registers the worker-backed LocalProvider, which these replace.
    registry.ensure_default_providers()
    local = RecordingProvider("local", is_local=True, name="Fake local engine")
    cloud = RecordingProvider("openai", is_local=False, name="Fake OpenAI", base_url="https://api.openai.com/v1")
    monkeypatch.setitem(registry._registry, "local", local)
    monkeypatch.setitem(registry._registry, "openai", cloud)
    return SimpleNamespace(local=local, cloud=cloud)


@pytest.fixture()
def page(ctx: Any, fakes: SimpleNamespace, qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[WorkflowPage]:
    def no_modal_errors(*args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(f"unexpected modal error box: {args[2] if len(args) > 2 else args}")

    monkeypatch.setattr(QMessageBox, "critical", no_modal_errors)
    widget = WorkflowPage(ctx)
    widget.consent_timeout_s = 30.0  # never leave a pool thread waiting the default 3 minutes
    widget.confirmations = []  # type: ignore[attr-defined]

    def confirm(graph: WorkflowGraph) -> bool:
        widget.confirmations.append(graph.privacy_mode)  # type: ignore[attr-defined]
        return True

    monkeypatch.setattr(widget, "_confirm_cloud_run", confirm)
    qtbot.addWidget(widget)
    widget.resize(1300, 860)
    widget.show()
    yield widget
    widget.shutdown()  # deny anything still pending so the task thread finishes
    qtbot.waitUntil(lambda: not widget._running, timeout=10_000)


def _build(page: WorkflowPage, *, second_cloud: bool = False) -> dict[str, str]:
    """input -> local LLM -> cloud LLM (-> second cloud LLM), built through the canvas API."""
    page.set_graph(WorkflowGraph(name="editor-e2e", privacy_mode=PrivacyMode.HYBRID))
    canvas = page.canvas
    ids = {
        "input": canvas.add_node("input", parameters={"value": "Ringkas memo rahasia ini."}).id,
        "local": canvas.add_node("llm", provider_id="local", model_id="qwen-local").id,
        "cloud": canvas.add_node("llm", provider_id="openai", model_id="gpt-4o",
                                 parameters={"system_prompt": "Jawab singkat."}).id,
    }
    assert canvas.connect_ports(ids["input"], "text", ids["local"], "prompt")[0]
    assert canvas.connect_ports(ids["local"], "text", ids["cloud"], "prompt")[0]
    if second_cloud:
        ids["cloud2"] = canvas.add_node("llm", provider_id="openai", model_id="gpt-4o-mini").id
        assert canvas.connect_ports(ids["cloud"], "text", ids["cloud2"], "prompt")[0]
    assert page.graph is canvas.graph
    return ids


def _review(page: WorkflowPage, qtbot: Any, answer: str) -> DispatchPreview:
    """Wait for the payload dialog, answer it with a button and return what it showed."""
    qtbot.waitUntil(lambda: page._consent_dialog is not None, timeout=10_000)
    dialog = page._consent_dialog
    assert dialog is not None and dialog.isVisible()
    preview = dialog.preview
    {"deny": dialog.deny_btn, "once": dialog.allow_once_btn, "run": dialog.allow_run_btn}[answer].click()
    qtbot.waitUntil(lambda: page._consent_dialog is not dialog, timeout=10_000)
    return preview  # the dialog itself is deleted once answered


def _run(page: WorkflowPage, qtbot: Any, *answers: str) -> list[DispatchPreview]:
    page.run_btn.click()
    assert page._running
    previews = [_review(page, qtbot, answer) for answer in answers]
    qtbot.waitUntil(lambda: not page._running, timeout=10_000)
    assert page._consent_dialog is None and page._consent_gate.pending_count == 0
    return previews


def test_canvas_graph_runs_with_one_payload_review_on_the_gui_thread(page: WorkflowPage, qtbot: Any,
                                                                     fakes: SimpleNamespace) -> None:
    ids = _build(page)
    page.run_btn.click()
    qtbot.waitUntil(lambda: page._consent_dialog is not None, timeout=10_000)
    dialog = page._consent_dialog
    assert dialog is not None
    # The run thread is blocked waiting for us while the GUI stays live and shows the dialog.
    assert dialog.thread() == QApplication.instance().thread()
    assert page.canvas.node_item(ids["cloud"]).status == "awaiting_consent"  # type: ignore[union-attr]
    assert page.canvas.node_item(ids["local"]).status == "done"  # type: ignore[union-attr]
    assert fakes.cloud.requests == []
    assert ids["cloud"] in dialog.node_value.text() and "api.openai.com" in dialog.destination_value.text()
    preview, shown_text = dialog.preview, dialog.displayed_text()
    dialog.allow_once_btn.click()
    qtbot.waitUntil(lambda: not page._running, timeout=10_000)

    assert page.confirmations == [PrivacyMode.HYBRID]  # type: ignore[attr-defined]
    sent = fakes.cloud.requests[0]
    assert preview.node_id == ids["cloud"]
    assert (preview.provider_id, preview.destination_host, preview.model_id) == ("openai", "api.openai.com", sent.model)
    assert preview.parts == (("System prompt", sent.system_prompt), ("Prompt", sent.prompt))
    assert sent.prompt == "local answer 1" and shown_text == preview.payload_text
    assert len(fakes.cloud.requests) == 1  # exactly one review for the one cloud node
    assert all(t is not threading.main_thread() for t in fakes.cloud.threads + fakes.local.threads)
    assert page.run_banner_kind() == "success"
    assert {nid: page.canvas.node_item(nid).status for nid in ids.values()} == dict.fromkeys(ids.values(), "done")  # type: ignore[union-attr]
    assert page.telemetry_table.rowCount() == 2


def test_deny_stops_the_run_with_a_clear_message(page: WorkflowPage, qtbot: Any, fakes: SimpleNamespace) -> None:
    ids = _build(page, second_cloud=True)
    _run(page, qtbot, "deny")

    assert fakes.cloud.requests == [] and len(fakes.local.requests) == 1
    assert page.run_banner_kind() == "warning"
    message = page.run_banner_text()
    assert message.startswith("Run stopped:") and "Fake OpenAI" in message and "Traceback" not in message
    assert page.canvas.node_item(ids["cloud"]).status == "denied"  # type: ignore[union-attr]
    assert page.canvas.node_item(ids["cloud2"]).status is None  # type: ignore[union-attr]
    assert page.run_btn.isEnabled()


def test_allow_once_asks_per_node_and_allow_for_run_stops_asking(page: WorkflowPage, qtbot: Any,
                                                                 fakes: SimpleNamespace) -> None:
    ids = _build(page, second_cloud=True)
    once = _run(page, qtbot, "once", "once")
    assert [p.node_id for p in once] == [ids["cloud"], ids["cloud2"]]
    # The second payload is the first cloud node's answer, known only after it ran.
    assert once[1].payload_text == fakes.cloud.requests[1].prompt == "openai answer 1"

    fakes.cloud.requests.clear()
    whole_run = _run(page, qtbot, "run")
    assert [p.node_id for p in whole_run] == [ids["cloud"]]
    assert len(fakes.cloud.requests) == 2 and page.run_banner_kind() == "success"


def test_standing_approval_from_the_inspector_or_the_dialog_skips_review(page: WorkflowPage, qtbot: Any,
                                                                         fakes: SimpleNamespace) -> None:
    ids = _build(page, second_cloud=True)
    page.canvas.select_node(ids["cloud"])
    assert page.approve_check.isEnabled() and "Fake OpenAI" in page.approve_check.text()
    page.approve_check.setChecked(True)
    assert page.graph.nodes[ids["cloud"]].cloud_approved

    # Only the second cloud node is reviewed; tick "always allow" in that dialog.
    page.run_btn.click()
    qtbot.waitUntil(lambda: page._consent_dialog is not None, timeout=10_000)
    dialog = page._consent_dialog
    assert dialog is not None and dialog.preview.node_id == ids["cloud2"]
    dialog.remember_check.setChecked(True)
    dialog.allow_once_btn.click()
    qtbot.waitUntil(lambda: not page._running, timeout=10_000)
    assert page.graph.nodes[ids["cloud2"]].cloud_approved

    fakes.cloud.requests.clear()
    assert _run(page, qtbot) == []  # nothing left to review
    assert len(fakes.cloud.requests) == 2

    # Retargeting a node clears its approval.
    page.canvas.select_node(ids["cloud2"])
    page.provider_combo.setCurrentIndex(page.provider_combo.findData("local"))
    assert not page.graph.nodes[ids["cloud2"]].cloud_approved


def test_local_only_node_cannot_be_sent_to_the_cloud(page: WorkflowPage, qtbot: Any, fakes: SimpleNamespace) -> None:
    ids = _build(page)
    page.canvas.select_node(ids["cloud"])
    page.local_only_check.setChecked(True)
    node = page.graph.nodes[ids["cloud"]]
    assert node.local_only and node.provider_id == "local"
    assert page.provider_combo.currentData() == "local"
    model = page.provider_combo.model()
    blocked = [model.item(i) for i in range(page.provider_combo.count())
               if page.provider_combo.itemData(i) == "openai"]
    assert blocked and not blocked[0].isEnabled()

    page.provider_combo.setCurrentIndex(page.provider_combo.findData("openai"))  # programmatic bypass
    assert node.provider_id == "local" and page.provider_combo.currentData() == "local"
    assert "Local only" in page.inspector_hint.text()

    # Even if something rewrites the node behind the UI's back, the runner refuses to dispatch it.
    node.provider_id = "openai"
    page.run_btn.click()
    qtbot.waitUntil(lambda: not page._running, timeout=10_000)
    assert page.run_banner_kind() == "danger" and "Local-only" in page.run_banner_text()
    assert fakes.cloud.requests == [] and page._consent_dialog is None


def test_cloud_only_mode_shows_the_confirmation_and_requires_consent(ctx: Any, fakes: SimpleNamespace, qtbot: Any,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[str] = []

    def fake_exec(box: QMessageBox) -> int:
        shown.append(box.text())
        return int(QMessageBox.StandardButton.Cancel.value)  # QMessageBox.exec() returns a plain int

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    page = WorkflowPage(ctx)
    qtbot.addWidget(page)
    page.show()
    _build(page)
    page.privacy_combo.setCurrentIndex(page.privacy_combo.findData(PrivacyMode.CLOUD_ONLY))
    assert page.graph.privacy_mode is PrivacyMode.CLOUD_ONLY

    page.run_btn.click()
    assert len(shown) == 1 and "Cloud-Only" in shown[0] and "api.openai.com" in shown[0]
    assert not page._running and fakes.cloud.requests == []  # cancelled: nothing ran

    with pytest.raises(PermissionError, match="Cloud-Only Privacy Mode requires explicit user consent"):
        WorkflowRunner().execute(page.graph)
    assert fakes.cloud.requests == [] and fakes.local.requests == []


def test_confirming_the_real_dialog_starts_the_run_with_consent(ctx: Any, fakes: SimpleNamespace, qtbot: Any,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[str] = []

    def fake_exec(box: QMessageBox) -> int:
        shown.append(box.text())
        return int(QMessageBox.StandardButton.Ok.value)

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    page = WorkflowPage(ctx)
    page.consent_timeout_s = 30.0
    qtbot.addWidget(page)
    page.show()
    try:
        ids = _build(page)
        page.run_btn.click()
        assert len(shown) == 1 and "Hybrid mode" in shown[0] and "review the payload first" in shown[0]
        assert page._running
        preview = _review(page, qtbot, "once")  # consent_given=True got the run past the PermissionError
        qtbot.waitUntil(lambda: not page._running, timeout=10_000)
    finally:
        page.shutdown()
        qtbot.waitUntil(lambda: not page._running, timeout=10_000)
    assert preview.node_id == ids["cloud"]
    assert page.run_banner_kind() == "success" and len(fakes.cloud.requests) == 1


def test_save_and_load_manifest_round_trip_from_the_page(page: WorkflowPage, tmp_path: Path) -> None:
    ids = _build(page)
    page.canvas.node_item(ids["local"]).setPos(250.0, -80.0)  # type: ignore[union-attr]
    page.graph.nodes[ids["cloud"]].set_cloud_approval(True)
    page.privacy_combo.setCurrentIndex(page.privacy_combo.findData(PrivacyMode.CLOUD_ONLY))
    saved = page.graph.to_dict()
    assert page.save_manifest(tmp_path / "flow.yaml")

    page.template_combo.setCurrentIndex(page.template_combo.findData("embedding_lab"))
    assert page.graph.privacy_mode is PrivacyMode.CLOUD_ONLY  # templates follow the chosen mode
    page.privacy_combo.setCurrentIndex(page.privacy_combo.findData(PrivacyMode.HYBRID))
    assert page.load_manifest(tmp_path / "flow.yaml")
    assert page.graph.to_dict() == saved
    assert page._selected_privacy_mode() is PrivacyMode.CLOUD_ONLY
    assert page.canvas.node_item(ids["local"]).pos().toTuple() == (250.0, -80.0)  # type: ignore[union-attr]

    (tmp_path / "broken.json").write_text("{nope", encoding="utf-8")
    assert not page.load_manifest(tmp_path / "broken.json")
    assert page.run_banner_kind() == "danger" and "not valid JSON" in page.run_banner_text()
    assert page.graph.to_dict() == saved


def _preview(text: str = "payload", **overrides: Any) -> DispatchPreview:
    fields: dict[str, Any] = dict(node_id="llm_2", node_title="Cloud polish", node_type="llm", modality="llm",
                                  provider_id="openai", provider_name="Fake OpenAI",
                                  destination_url="https://api.openai.com/v1", destination_host="api.openai.com",
                                  model_id="gpt-4o", parts=(("Prompt", text),))
    fields.update(overrides)
    return DispatchPreview(**fields)


def test_dialog_truncates_the_display_but_copies_the_full_payload(qtbot: Any) -> None:
    text = "x" * (PREVIEW_CHAR_LIMIT + 5000) + "END"
    dialog = PayloadInspectorDialog(_preview(text), timeout_s=None)
    qtbot.addWidget(dialog)
    assert dialog.truncated and len(dialog.displayed_text()) == PREVIEW_CHAR_LIMIT
    assert not dialog.truncation_label.isHidden()
    dialog.copy_btn.click()
    assert QGuiApplication.clipboard().text() == text
    assert dialog.decision() is ConsentDecision.DENY  # nothing chosen yet
    dialog.allow_run_btn.click()
    assert dialog.decision() is ConsentDecision.ALLOW_RUN

    closed = PayloadInspectorDialog(_preview(), timeout_s=None)
    qtbot.addWidget(closed)
    closed.show()
    closed.reject()  # Escape / window close
    assert closed.decision() is ConsentDecision.DENY

    expired = PayloadInspectorDialog(_preview(), timeout_s=60)
    qtbot.addWidget(expired)
    assert "1:00" in expired.countdown_label.text()
    expired.show()
    expired.expire()
    assert expired.decision() is ConsentDecision.DENY and not expired.isVisible()

    attachment_only = PayloadInspectorDialog(_preview(parts=()), timeout_s=None)
    qtbot.addWidget(attachment_only)
    assert attachment_only.displayed_text() == "" and not attachment_only.copy_btn.isEnabled()


def test_gate_routes_answers_and_fails_closed(qtbot: Any) -> None:
    gate = PayloadConsentGate(timeout_s=10.0)
    results: list[ConsentDecision] = []
    seen_threads: list[bool] = []

    def on_request(token: int, _node: Any, _preview: DispatchPreview) -> None:
        seen_threads.append(QThread.currentThread() == gate.thread())
        gate.answer(token, "allow_run")

    gate.requested.connect(on_request)
    worker = threading.Thread(target=lambda: results.append(gate.decide(SimpleNamespace(id="n"), _preview())))
    worker.start()
    qtbot.waitUntil(lambda: bool(results), timeout=10_000)
    worker.join(5)
    assert results == [ConsentDecision.ALLOW_RUN] and seen_threads == [True]

    # No answer before the timeout: deny, and tell the GUI to close its dialog.
    silent = PayloadConsentGate(timeout_s=0.2)
    expired: list[int] = []
    silent.expired.connect(expired.append)
    outcome: list[ConsentDecision] = []
    worker = threading.Thread(target=lambda: outcome.append(silent.decide(SimpleNamespace(id="n"), _preview())))
    worker.start()
    qtbot.waitUntil(lambda: bool(outcome) and bool(expired), timeout=10_000)
    worker.join(5)
    assert outcome == [ConsentDecision.DENY] and silent.pending_count == 0

    # Teardown denies a pending request.
    pending = PayloadConsentGate(timeout_s=30.0)
    cancelled: list[ConsentDecision] = []
    pending.requested.connect(lambda *_args: pending.cancel())
    worker = threading.Thread(target=lambda: cancelled.append(pending.decide(SimpleNamespace(id="n"), _preview())))
    worker.start()
    qtbot.waitUntil(lambda: bool(cancelled), timeout=10_000)
    worker.join(5)
    assert cancelled == [ConsentDecision.DENY]

    # Asking on the GUI thread would deadlock the dialog: it is refused immediately.
    assert gate.decide(SimpleNamespace(id="n"), _preview()) is ConsentDecision.DENY
