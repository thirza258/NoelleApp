"""Workflow Lab Page: Hybrid Cloud + Local Multi-Modal Composition & Benchmarking.

Allows users to compose, compare, and benchmark pipelines across local runtimes
and hosted cloud APIs with invariant telemetry, privacy guardrails, and decision modeling.

Pipelines are edited on a drag-and-drop canvas. Runs execute on a task thread; before each
cloud node dispatches, the runner waits while the GUI shows the exact payload (PRD §7.2).

Nodes are validated against the live provider capability matrix (PRD §3,
:mod:`noelle.providers.discovery`), refreshed off the GUI thread at startup and on demand;
incompatible nodes are flagged and the inspector offers compatible alternatives. The Decision
Advisor tab draws the cloud vs local break-even chart (PRD §6.2).
"""

from __future__ import annotations

import copy
import html
import json
import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle.app.context import AppContext
from noelle.app.ui.widgets.breakeven_chart import BreakEvenChart
from noelle.app.ui.widgets.common import Banner, Panel, button, label, widget_alive
from noelle.app.ui.widgets.payload_inspector import DEFAULT_TIMEOUT_S, PayloadConsentGate, PayloadInspectorDialog
from noelle.app.ui.widgets.workflow_canvas import WorkflowCanvas
from noelle.evaluation.generators.tts_generator import generate_tts_suite
from noelle.providers import discovery
from noelle.providers.registry import get_provider, list_providers
from noelle.services.cost_advisor import DAYS, VOLUME, DecisionAdvisor, breakeven_curve
from noelle.workflow.consent import ConsentDecision, DispatchPreview, describe_provider
from noelle.workflow.graph import ManifestError, PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import (
    NODE_PARAMETER_SPECS,
    BaseNode,
    ParamSpec,
    create_node,
    node_type_label,
    parameter_notes,
    provider_is_cloud,
)
from noelle.workflow.runner import (
    ERROR_CONSENT_DENIED,
    ERROR_INCOMPATIBLE_PROVIDER,
    WorkflowResult,
    WorkflowRunner,
)

log = logging.getLogger("noelle.ui")

# Registry model families listed in the model picker for the on-device engine.
_LOCAL_FAMILIES = {"llm": "text", "vision": "vision", "embedding": "embedding", "stt": "asr", "tts": "tts"}
_ON_DEVICE_PROVIDER = "local"


def _manifest_filter() -> str:
    return tr("workflow_page.manifest_filter", "Workflow files (*.json *.yaml *.yml);;JSON (*.json);;YAML (*.yaml *.yml)")


class _RunSignals(QObject):
    """Carries runner progress from the task thread to the GUI thread (queued)."""

    node_status = Signal(str, str)


def _apply_vram_limits(ctx: Any, graph: WorkflowGraph, records: dict[str, Any]) -> None:
    """Set each on-device LLM node's ``vram_context_limit`` for this machine (task thread).

    Recomputed for every run so a value saved on another computer, or one the inspector never
    computed (the node was not selected), is not used.
    """
    from noelle.app.context import summary_from_record

    for node_id, record in records.items():
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        tokens = None
        if record is not None:
            try:
                tokens = ctx.assess(summary_from_record(record)).context_tokens
            except Exception:  # noqa: BLE001 - no advisor figure means "no clamp"
                log.debug("advisor context estimate failed for a workflow node", exc_info=True)
        if isinstance(tokens, int) and tokens > 0:
            node.parameters["vram_context_limit"] = tokens
        else:
            node.parameters.pop("vram_context_limit", None)


class WorkflowPage(QWidget):
    """The central Hybrid Workflow & Evaluation Lab interface."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.graph = WorkflowGraph(name="Voice Assistant Pipeline", privacy_mode=PrivacyMode.HYBRID)
        self._advisor = DecisionAdvisor()
        self._selected_node_id: str | None = None
        self._populating = False
        self._running = False
        self._run_graph: WorkflowGraph | None = None
        # Seconds the runner waits for a payload decision; ``None`` reads ``workflow.consent_timeout_s``.
        self.consent_timeout_s: float | None = None
        self._consent_dialog: PayloadInspectorDialog | None = None
        self._consent_token: int | None = None
        self._run_banner: Banner | None = None
        self._run_banner_kind = ""
        self._run_banner_message = ""
        self.param_widgets: dict[str, QWidget] = {}
        self.alternative_buttons: list[QPushButton] = []
        self._discovering = False
        self._vram_timer = QTimer(self)
        self._vram_timer.setSingleShot(True)
        self._vram_timer.setInterval(500)
        self._vram_timer.timeout.connect(self._update_vram_limit)

        self._consent_gate = PayloadConsentGate(self)
        self._consent_gate.requested.connect(self._on_consent_requested)
        self._consent_gate.expired.connect(self._on_consent_expired)
        self._run_signals = _RunSignals(self)
        self._run_signals.node_status.connect(self._on_node_step)

        self._build_ui()
        self._load_template("voice_assistant")
        self._show_discovery_status(None)
        if discovery.automatic_refresh_enabled(self.ctx.settings):
            self.refresh_capabilities(force=False)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(12)

        # Top Control & Privacy Header
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.addWidget(label(tr("workflow.workflow_lab", "Workflow Lab"), "h2"))
        title_box.addWidget(label(tr("workflow.hybrid_cloud_local_multi_modal", "Hybrid Cloud + Local Multi-Modal Composition & Empirical Benchmarks"), "muted"))
        header.addLayout(title_box, 1)

        # Privacy Mode Selector
        header.addWidget(label(tr("workflow.privacy_mode", "Privacy Mode:"), "strong"))
        self.privacy_combo = QComboBox()
        self.privacy_combo.addItem(tr("workflow.local_only_zero_egress", "🔒 Local-Only (Zero Egress)"), PrivacyMode.LOCAL_ONLY)
        self.privacy_combo.addItem(tr("workflow.hybrid_controlled_egress", "⚡ Hybrid (Controlled Egress)"), PrivacyMode.HYBRID)
        self.privacy_combo.addItem(tr("workflow.cloud_only_full_hosted", "☁ Cloud-Only (Full Hosted)"), PrivacyMode.CLOUD_ONLY)
        self.privacy_combo.setCurrentIndex(1)
        self.privacy_combo.currentIndexChanged.connect(self._on_privacy_changed)
        header.addWidget(self.privacy_combo)

        # Template Selector
        header.addWidget(label(tr("workflow.template", "Template:"), "faint"))
        self.template_combo = QComboBox()
        self.template_combo.addItem(tr("workflow.voice_assistant_stt_llm_tts", "Voice Assistant (STT → LLM → TTS)"), "voice_assistant")
        self.template_combo.addItem(tr("workflow.hybrid_multimodal_rag", "Hybrid Multimodal RAG"), "multimodal_rag")
        self.template_combo.addItem(tr("workflow.local_vs_cloud_llm_compare", "Local vs. Cloud LLM Compare"), "llm_compare")
        self.template_combo.addItem(tr("workflow.embedding_retrieval_lab", "Embedding Retrieval Lab"), "embedding_lab")
        self.template_combo.currentIndexChanged.connect(self._on_template_selected)
        header.addWidget(self.template_combo)

        self.open_btn = button(tr("workflow.open", "Open…"), "folder", tooltip=tr("workflow.open_a_workflow_manifest_json", "Open a workflow manifest (JSON or YAML)"))
        self.open_btn.clicked.connect(self._open_manifest_dialog)
        header.addWidget(self.open_btn)
        self.save_btn = button(tr("workflow.save", "Save…"), "save", tooltip=tr("workflow.save_this_workflow_as_a", "Save this workflow as a JSON or YAML manifest"))
        self.save_btn.clicked.connect(self._save_manifest_dialog)
        header.addWidget(self.save_btn)

        # Execution Button
        self.run_btn = button(tr("workflow.run_pipeline", "▶ Run Pipeline"), "play", "primary")
        self.run_btn.clicked.connect(self._run_pipeline)
        header.addWidget(self.run_btn)

        root.addLayout(header)

        # Main Splitter (Left: Canvas | Right: Inspector & Tabs)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = Panel()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)
        left_layout.addWidget(label(tr("workflow.pipeline_canvas", "Pipeline Canvas"), "strong"))
        left_layout.addWidget(label(tr("workflow.drag_from_an_output_port", "Drag from an output port (right) to an input port (left) to connect. "
                                    "Ctrl+wheel zooms, drag the background to pan, Delete removes the selection."),
                                    "faint", wrap=True))
        self.canvas = WorkflowCanvas(self.graph)
        self.canvas.node_selected.connect(self._on_node_selected)
        self.canvas.node_changed.connect(self._on_canvas_node_changed)
        left_layout.addWidget(self.canvas, 1)
        self._run_banner_host = QWidget()
        self._run_banner_layout = QVBoxLayout(self._run_banner_host)
        self._run_banner_layout.setContentsMargins(0, 0, 0, 0)
        self._run_banner_host.setVisible(False)
        left_layout.addWidget(self._run_banner_host)
        splitter.addWidget(left_panel)

        # Right Panel: Tabbed Workspaces (Inspector, Telemetry, Decision Advisor, Test Generator)
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(self._build_inspector_tab(), tr("workflow.node_inspector", "Node Inspector"))
        tabs.addTab(self._build_telemetry_tab(), tr("workflow.results_telemetry", "Results & Telemetry"))
        tabs.addTab(self._build_decision_advisor_tab(), tr("workflow.decision_advisor_tco", "Decision Advisor (TCO)"))
        tabs.addTab(self._build_adversarial_tab(), tr("workflow.adversarial_test_suite", "Adversarial Test Suite"))
        self.tabs = tabs
        splitter.addWidget(tabs)
        splitter.setSizes([640, 460])

        root.addWidget(splitter, 1)

    # ---------------------------------------------------------------- Node Inspector
    def _build_inspector_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(page)

        self.inspector_banner = Banner("info", tr("workflow.select_a_node_on_the", "Select a node on the canvas to configure parameters and execution target."))
        layout.addWidget(self.inspector_banner)

        form = QFormLayout()
        self.node_kind_label = label("—", "muted")
        form.addRow(tr("workflow.node", "Node:"), self.node_kind_label)

        self.node_title_edit = QLineEdit()
        self.node_title_edit.textChanged.connect(self._on_title_changed)
        form.addRow(tr("workflow.title", "Title:"), self.node_title_edit)

        self.provider_combo = QComboBox()
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        form.addRow(tr("workflow.target_provider", "Target Provider:"), self.provider_combo)

        self.destination_label = label("", "faint", wrap=True, selectable=True)
        form.addRow(tr("workflow.destination", "Destination:"), self.destination_label)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model_combo.setToolTip(tr("workflow.pick_a_discovered_model_or", "Pick a discovered model or type any model identifier."))
        self.model_edit = self.model_combo.lineEdit()
        self.model_edit.setPlaceholderText(tr("workflow.model_identifier_e_g_gpt", "Model identifier (e.g. gpt-4o, BAAI/bge-m3)"))
        self.model_edit.textChanged.connect(self._on_model_changed)
        form.addRow(tr("workflow.model_id", "Model ID:"), self.model_combo)

        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setPlaceholderText(tr("workflow.input_prompt_template_or_text", "Input prompt, template, or text payload..."))
        self.prompt_edit.textChanged.connect(self._on_prompt_changed)
        form.addRow(tr("workflow.prompt_content", "Prompt / Content:"), self.prompt_edit)

        layout.addLayout(form)

        # Capability validation (PRD §3): why the node cannot run here, and one-click alternatives.
        self.compat_banner = Banner("danger", "")
        self.compat_banner.setVisible(False)
        layout.addWidget(self.compat_banner)
        self.alternatives_host = QWidget()
        alt_layout = QVBoxLayout(self.alternatives_host)
        alt_layout.setContentsMargins(0, 0, 0, 0)
        alt_layout.setSpacing(4)
        alt_layout.addWidget(label(tr("workflow.compatible_alternatives_click_to_switch", "Compatible alternatives (click to switch):"), "strong"))
        self.alternatives_layout = QVBoxLayout()
        self.alternatives_layout.setSpacing(4)
        alt_layout.addLayout(self.alternatives_layout)
        self.alternatives_host.setVisible(False)
        layout.addWidget(self.alternatives_host)

        # Node parameters (PRD §4), rebuilt for the selected node's type.
        self.params_title = label(tr("workflow.parameters", "Parameters"), "strong")
        layout.addWidget(self.params_title)
        self.params_host = QWidget()
        self.params_form = QFormLayout(self.params_host)
        self.params_form.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.params_host)
        self.param_notes_label = label("", "faint", wrap=True)
        layout.addWidget(self.param_notes_label)
        self.vram_label = label("", "faint", wrap=True)
        layout.addWidget(self.vram_label)

        self.local_only_check = QCheckBox(tr("workflow.local_only_sensitive_never_send", "Local only (sensitive): never send this node's data to a cloud provider"))
        self.local_only_check.toggled.connect(self._on_local_only_toggled)
        layout.addWidget(self.local_only_check)

        self.approve_check = QCheckBox(tr("workflow.always_allow_this_node_to", "Always allow this node to send to a cloud provider"))
        self.approve_check.setToolTip(tr("workflow.skip_the_payload_review_for", "Skip the payload review for this node while it targets this provider. "
                                      "Changing the provider clears the approval."))
        self.approve_check.toggled.connect(self._on_approval_toggled)
        layout.addWidget(self.approve_check)

        self.inspector_hint = label("", "faint", wrap=True)
        layout.addWidget(self.inspector_hint)

        discovery_row = QHBoxLayout()
        self.discovery_status = label("", "faint", wrap=True)
        discovery_row.addWidget(self.discovery_status, 1)
        self.refresh_providers_btn = button(tr("workflow.refresh_providers", "Refresh providers"), "refresh",
                                            tooltip=tr("workflow.check_which_providers_and_models", "Check which providers and models are available now "
                                                    "(Ollama, and cloud providers that have an API key)"))
        self.refresh_providers_btn.clicked.connect(lambda: self.refresh_capabilities(force=True))
        discovery_row.addWidget(self.refresh_providers_btn)
        layout.addLayout(discovery_row)
        layout.addStretch(1)
        self._set_inspector_enabled(False)
        return scroll

    # ---------------------------------------------------------------- Results & Telemetry
    def _build_telemetry_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)

        # Summary Cards
        cards_layout = QHBoxLayout()
        self.stat_latency = label(tr("workflow.latency", "Latency: —"), "strong")
        self.stat_cost = label(tr("workflow.cost", "Cost: —"), "strong")
        self.stat_tokens = label(tr("workflow.tokens", "Tokens: —"), "strong")
        self.stat_speed = label(tr("workflow.speed", "Speed: —"), "strong")
        cards_layout.addWidget(self.stat_latency)
        cards_layout.addWidget(self.stat_cost)
        cards_layout.addWidget(self.stat_tokens)
        cards_layout.addWidget(self.stat_speed)
        layout.addLayout(cards_layout)

        # Step breakdown table
        self.telemetry_table = QTableWidget(0, 5)
        self.telemetry_table.setHorizontalHeaderLabels([tr("workflow.node_2", "Node"), tr("workflow.provider", "Provider"), tr("workflow.latency_2", "Latency"), tr("workflow.cost_2", "Cost"), tr("workflow.tokens_2", "Tokens")])
        self.telemetry_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.telemetry_table, 1)

        # Output payload viewer
        layout.addWidget(label(tr("workflow.output_payload", "Output Payload:"), "strong"))
        self.output_view = QPlainTextEdit()
        self.output_view.setReadOnly(True)
        layout.addWidget(self.output_view, 1)

        return page

    # ---------------------------------------------------------------- Decision Advisor Tab
    def _build_decision_advisor_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)

        layout.addWidget(label(tr("workflow.cloud_vs_local_infrastructure_decision", "Cloud vs. Local Infrastructure Decision Advisor"), "h3"))
        layout.addWidget(label(tr("workflow.predictive_tco_modeling_comparing_hosted", "Predictive TCO modeling comparing hosted cloud tokens against dedicated workstation amortization and power."), "muted"))

        form = QFormLayout()
        self.queries_spin = QSpinBox()
        self.queries_spin.setRange(1_000, 50_000_000)
        self.queries_spin.setSingleStep(50_000)
        self.queries_spin.setValue(500_000)
        self.queries_spin.valueChanged.connect(self._recalculate_decision)
        form.addRow(tr("workflow.monthly_queries", "Monthly Queries:"), self.queries_spin)

        self.input_tokens_spin = QSpinBox()
        self.input_tokens_spin.setRange(10, 32_000)
        self.input_tokens_spin.setValue(1200)
        self.input_tokens_spin.valueChanged.connect(self._recalculate_decision)
        form.addRow(tr("workflow.avg_input_tokens_query", "Avg Input Tokens / Query:"), self.input_tokens_spin)

        self.output_tokens_spin = QSpinBox()
        self.output_tokens_spin.setRange(10, 8_000)
        self.output_tokens_spin.setValue(350)
        self.output_tokens_spin.valueChanged.connect(self._recalculate_decision)
        form.addRow(tr("workflow.avg_output_tokens_query", "Avg Output Tokens / Query:"), self.output_tokens_spin)

        layout.addLayout(form)

        # Decision Summary Banner
        self.decision_banner = Banner("info", tr("workflow.calculating", "Calculating..."))
        layout.addWidget(self.decision_banner)

        # Break-even chart (PRD §6.2) next to the comparison table
        chart_row = QHBoxLayout()
        chart_row.addWidget(label(tr("workflow.break_even_view", "Break-even view:"), "faint"))
        self.breakeven_mode = QComboBox()
        self.breakeven_mode.addItem(tr("workflow.monthly_cost_by_query_volume", "Monthly cost by query volume"), VOLUME)
        self.breakeven_mode.addItem(tr("workflow.cumulative_cost_over_days", "Cumulative cost over days"), DAYS)
        self.breakeven_mode.currentIndexChanged.connect(self._recalculate_decision)
        chart_row.addWidget(self.breakeven_mode)
        chart_row.addStretch(1)
        layout.addLayout(chart_row)
        self.breakeven_chart = BreakEvenChart()
        self.breakeven_summary = label("", "muted", wrap=True)

        # Comparison Table
        self.decision_table = QTableWidget(7, 3)
        self.decision_table.setHorizontalHeaderLabels([tr("workflow.metric_dimension", "Metric Dimension"), tr("workflow.cloud_api_openai", "Cloud API (OpenAI)"), tr("workflow.local_workstation_rtx_4090", "Local Workstation (RTX 4090)")])
        self.decision_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        results = QSplitter(Qt.Orientation.Vertical)
        chart_box = QWidget()
        chart_layout = QVBoxLayout(chart_box)
        chart_layout.setContentsMargins(0, 0, 0, 0)
        chart_layout.addWidget(self.breakeven_chart, 1)
        chart_layout.addWidget(self.breakeven_summary)
        results.addWidget(chart_box)
        results.addWidget(self.decision_table)
        layout.addWidget(results, 1)

        self._recalculate_decision()
        return page

    # ---------------------------------------------------------------- Adversarial Test Tab
    def _build_adversarial_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)

        layout.addWidget(label(tr("workflow.adversarial_test_suite_generator", "Adversarial Test Suite Generator"), "h3"))
        layout.addWidget(label(tr("workflow.generates_realistic_domain_specific_evaluation", "Generates realistic, domain-specific evaluation cases targeting difficult pronunciation, currency numbers, and technical terminology in Indonesian."), "muted"))

        btn_row = QHBoxLayout()
        gen_tts_btn = button(tr("workflow.generate_indonesian_tts_suite", "Generate Indonesian TTS Suite"), "sparkles", "primary")
        gen_tts_btn.clicked.connect(self._generate_tts_suite)
        btn_row.addWidget(gen_tts_btn)
        layout.addLayout(btn_row)

        self.test_suite_list = QListWidget()
        layout.addWidget(self.test_suite_list, 1)

        return page

    # ---------------------------------------------------------------- Graph & templates
    def _selected_privacy_mode(self) -> PrivacyMode:
        # QComboBox hands str-based enums back as plain strings; restore the enum.
        try:
            return PrivacyMode(self.privacy_combo.currentData())
        except ValueError:
            return PrivacyMode.HYBRID

    def _on_privacy_changed(self) -> None:
        mode = self._selected_privacy_mode()
        self.graph.privacy_mode = mode
        self.canvas.refresh_node()
        if self._selected_node_id:
            self._on_node_selected(self._selected_node_id)
        if mode == PrivacyMode.LOCAL_ONLY and self.graph.has_cloud_nodes():
            self._show_run_banner("warning", tr("workflow_page.local_only_mode_cloud_nodes_blocked",
                                                "Local-Only mode: cloud nodes are blocked. Switch them to a local "
                                                "provider to run this workflow."))
        elif self._run_banner_kind == "warning" and not self._running:
            self._show_run_banner("", "")

    def _on_template_selected(self) -> None:
        tid = self.template_combo.currentData()
        self._load_template(tid)

    def _load_template(self, template_id: str) -> None:
        graph = WorkflowGraph(name=template_id, privacy_mode=self._selected_privacy_mode())

        if template_id == "voice_assistant":
            n1 = create_node("input", "in_1", title=tr("workflow_page.template_microphone_input", "Microphone Input"), parameters={"value": "Transkripsikan laporan fiskal 2026."})
            n2 = create_node("stt", "stt_1", title=tr("workflow_page.template_whisper_local", "Whisper Local"), provider_id="local", model_id="openai/whisper-large-v3")
            n3 = create_node("llm", "llm_1", title=tr("workflow_page.template_qwen_cloud", "Qwen 2.5 Cloud"), provider_id="openrouter", model_id="qwen/qwen-2.5-72b-instruct")
            n4 = create_node("tts", "tts_1", title=tr("workflow_page.template_local_speecht5", "Local SpeechT5"), provider_id="local", model_id="microsoft/speecht5_tts")
            graph.add_node(n1)
            graph.add_node(n2)
            graph.add_node(n3)
            graph.add_node(n4)
            graph.connect("in_1", "output", "stt_1", "audio")
            graph.connect("stt_1", "transcript", "llm_1", "prompt")
            graph.connect("llm_1", "text", "tts_1", "text")

        elif template_id == "embedding_lab":
            n1 = create_node("input", "in_1", title=tr("workflow_page.template_corpus_ingestion", "Corpus Ingestion"), parameters={"value": "Analisis dampak AI lokal terhadap efisiensi infrastruktur."})
            n2 = create_node("embedding", "emb_local", title=tr("workflow_page.template_local_bge_m3", "Local BGE-M3"), provider_id="local", model_id="BAAI/bge-m3")
            n3 = create_node("embedding", "emb_cloud", title=tr("workflow_page.template_openai_embeddings", "OpenAI Embeddings"), provider_id="openai", model_id="text-embedding-3-small")
            graph.add_node(n1)
            graph.add_node(n2)
            graph.add_node(n3)
            graph.connect("in_1", "output", "emb_local", "text")
            graph.connect("in_1", "output", "emb_cloud", "text")

        elif template_id == "multimodal_rag":
            n1 = create_node("input", "in_1", title=tr("workflow_page.template_invoice_document", "Invoice Document"), parameters={"value": "Berapa total tagihan invoice ini?"})
            n2 = create_node("vision", "vis_1", title=tr("workflow_page.template_cloud_vision", "Cloud Vision (GPT-4o)"), provider_id="openai", model_id="gpt-4o")
            n3 = create_node("rag", "rag_1", title=tr("workflow_page.template_local_knowledge_index", "Local Knowledge Index"), provider_id="local", parameters={"top_k": 3})
            n4 = create_node("llm", "llm_1", title=tr("workflow_page.template_local_reasoning", "Local Reasoning (Qwen)"), provider_id="local", model_id="Qwen/Qwen2.5-7B-Instruct")
            graph.add_node(n1)
            graph.add_node(n2)
            graph.add_node(n3)
            graph.add_node(n4)
            graph.connect("in_1", "output", "vis_1", "prompt")
            graph.connect("vis_1", "text", "rag_1", "query")
            graph.connect("rag_1", "context", "llm_1", "context")

        self.set_graph(graph)

    def set_graph(self, graph: WorkflowGraph) -> None:
        """Show ``graph`` on the canvas (edited in place) and select its first node."""
        if self._running:
            # The run owns a snapshot; replacing the visible graph would apply its statuses and
            # telemetry to nodes that never executed.
            self._show_run_banner("warning", tr("workflow_page.a_run_is_in_progress", "A run is in progress. Stop it before opening another workflow."))
            return
        self.graph = graph
        index = self.privacy_combo.findData(graph.privacy_mode)
        if index >= 0 and index != self.privacy_combo.currentIndex():
            self.privacy_combo.blockSignals(True)  # follow the graph's mode without rewriting it
            try:
                self.privacy_combo.setCurrentIndex(index)
            finally:
                self.privacy_combo.blockSignals(False)
        self.canvas.set_graph(graph)
        if graph.nodes:
            self.canvas.select_node(next(iter(graph.nodes)))
        else:
            self._on_node_selected(None)

    def _add_node_type(self, ntype: str) -> None:
        self.canvas.add_node(ntype)

    def _remove_selected_node(self) -> None:
        if self._selected_node_id:
            self.canvas.remove_node(self._selected_node_id)

    # ---------------------------------------------------------------- Manifests
    def save_manifest(self, path: str | Path) -> bool:
        """Write the current workflow (nodes, edges, parameters, privacy mode, positions)."""
        try:
            target = self.graph.save(path)
        except ManifestError as exc:
            self._show_run_banner("danger", str(exc))
            return False
        self.ctx.toast(tr("workflow.saved_workflow_to_name", "Saved workflow to {name}", name=target.name), "success")
        return True

    def load_manifest(self, path: str | Path) -> bool:
        """Replace the canvas with a saved workflow manifest."""
        try:
            graph = WorkflowGraph.load(path)
        except ManifestError as exc:
            self._show_run_banner("danger", str(exc))
            return False
        self.set_graph(graph)
        self._show_run_banner("", "")
        return True

    def _save_manifest_dialog(self) -> None:
        suggested = f"{self.graph.name or 'workflow'}.json"
        path, _selected = QFileDialog.getSaveFileName(self, tr("workflow.save_workflow", "Save workflow"), suggested,
                                                      _manifest_filter())
        if path:
            self.save_manifest(path)

    def _open_manifest_dialog(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(self, tr("workflow.open_workflow", "Open workflow"), "",
                                                      _manifest_filter())
        if path:
            self.load_manifest(path)

    # ---------------------------------------------------------------- Inspector
    def _set_inspector_enabled(self, enabled: bool) -> None:
        for widget in (self.node_title_edit, self.provider_combo, self.model_combo, self.prompt_edit,
                       self.local_only_check, self.approve_check, self.params_host):
            widget.setEnabled(enabled)

    def _selected_node(self) -> BaseNode | None:
        return self.graph.nodes.get(self._selected_node_id) if self._selected_node_id else None

    def _on_node_selected(self, node_id: Any) -> None:
        self._selected_node_id = node_id if isinstance(node_id, str) else None
        node = self._selected_node()
        # Populating fires the editors' change signals; the guard keeps them from writing
        # the previous node's values (e.g. its provider) into the newly selected node.
        self._populating = True
        try:
            self._set_inspector_enabled(node is not None)
            self.inspector_hint.setText("")
            if node is None:
                self.node_kind_label.setText("—")
                self.node_title_edit.clear()
                self.provider_combo.clear()
                self.model_combo.clear()
                self.model_edit.clear()
                self.prompt_edit.clear()
                self.local_only_check.setChecked(False)
                self.approve_check.setChecked(False)
                self.destination_label.setText("")
                self.inspector_banner.set_text(tr("workflow.select_a_node_on_the", "Select a node on the canvas to configure parameters and "
                                               "execution target."))
                self._build_param_controls(None)
                self._update_compatibility(None)
                self.vram_label.setText("")
                return
            self.inspector_banner.set_text(html.escape(tr("workflow_page.editing_node_changes_apply_immediately",
                                                          "Editing “{title}”. Changes apply immediately.", title=node.title)))
            self.node_kind_label.setText(f"{node_type_label(node.node_type)} · {node.id}")
            self.node_title_edit.setText(node.title)
            self._fill_provider_combo(node)
            self._fill_model_combo(node)
            self.prompt_edit.setPlainText(self._prompt_text(node))
            self.local_only_check.setChecked(node.local_only)
            self._update_cloud_controls(node)
            self._build_param_controls(node)
            self._update_compatibility(node)
            self._show_vram_limit(node)
        finally:
            self._populating = False
        if node is not None:
            self._vram_timer.start()

    def _fill_provider_combo(self, node: BaseNode) -> None:
        combo = self.provider_combo
        combo.clear()
        allowed, reason = self.canvas.cloud_allowed(node)
        known = False
        for provider in list_providers():
            cloud = provider_is_cloud(provider.id)
            combo.addItem(tr("workflow_page.provider_cloud", "{name} (Cloud)", name=provider.name) if cloud
                          else tr("workflow_page.provider_local", "{name} (Local)", name=provider.name), provider.id)
            if cloud and not allowed:
                item = combo.model().item(combo.count() - 1)
                if item is not None:
                    item.setEnabled(False)
                    item.setToolTip(reason)
            known = known or provider.id == node.provider_id
        if not known:
            combo.addItem(tr("workflow.provider_id_not_available", "{provider_id} (not available)", provider_id=node.provider_id), node.provider_id)
        combo.setCurrentIndex(combo.findData(node.provider_id))

    def _update_cloud_controls(self, node: BaseNode) -> None:
        if node.is_cloud:
            name, url, host = describe_provider(node.provider_id)
            self.destination_label.setText(
                tr("workflow_page.sends_data_to_host_url", "Sends data to {host} ({url})", host=host, url=url) if url
                else tr("workflow_page.sends_data_to_host", "Sends data to {host}", host=host))
            allowed, reason = self.canvas.cloud_allowed(node)
            self.approve_check.setText(tr("workflow.always_allow_this_node_to_2", "Always allow this node to send to {name}", name=name))
            self.approve_check.setEnabled(allowed)
            self.approve_check.setChecked(node.cloud_approved)
            if not allowed:
                self.inspector_hint.setText(tr("workflow_page.reason_choose_a_local_provider",
                                               "{reason}. Choose a local provider to run this node.", reason=reason))
        else:
            self.destination_label.setText(tr("workflow.runs_on_this_device_nothing", "Runs on this device; nothing is sent to the cloud."))
            self.approve_check.setText(tr("workflow.always_allow_this_node_to", "Always allow this node to send to a cloud provider"))
            self.approve_check.setChecked(False)
            self.approve_check.setEnabled(False)

    def _on_title_changed(self, text: str) -> None:
        node = self._selected_node()
        if self._populating or node is None:
            return
        node.title = text
        self.canvas.refresh_node(node.id)

    def _on_provider_changed(self, index: int) -> None:
        node = self._selected_node()
        if self._populating or node is None or index < 0:
            return
        provider_id = self.provider_combo.itemData(index) or "local"
        ok, reason = self.canvas.set_node_provider(node.id, provider_id)
        self._populating = True
        try:
            if not ok:
                self.provider_combo.setCurrentIndex(self.provider_combo.findData(node.provider_id))
            self._update_cloud_controls(node)
            self._fill_model_combo(node)
            self._update_compatibility(node)
            self._update_param_notes(node)
            self._show_vram_limit(node)
        finally:
            self._populating = False
        self.inspector_hint.setText(reason if not ok else "")
        self._vram_timer.start()

    def _on_model_changed(self, text: str) -> None:
        node = self._selected_node()
        if self._populating or node is None:
            return
        node.model_id = text
        self.canvas.refresh_node(node.id)
        self._update_compatibility(node)
        self._vram_timer.start()

    # ---------------------------------------------------------------- Model picker
    def _discovered_models(self, node: BaseNode) -> list[str]:
        """Models for the node's provider and modality: live discovery, then the local registry."""
        modality = node.modality
        models = self.canvas.capability_matrix().models(node.provider_id, modality) if modality else []
        if node.provider_id == _ON_DEVICE_PROVIDER and modality in _LOCAL_FAMILIES:
            try:
                for record in self.ctx.registry.list_models(family=_LOCAL_FAMILIES[modality]):
                    if record.repo_id not in models:
                        models.append(record.repo_id)
            except Exception:  # noqa: BLE001 - an unreadable registry just means "no suggestions"
                log.debug("could not list local models for the picker", exc_info=True)
        return models

    def _fill_model_combo(self, node: BaseNode) -> None:
        combo = self.model_combo
        combo.blockSignals(True)
        try:
            combo.clear()
            for model_id in self._discovered_models(node):
                combo.addItem(model_id, model_id)
            combo.setEditText(node.model_id)
        finally:
            combo.blockSignals(False)
        if self.model_edit.text() != node.model_id:
            self.model_edit.setText(node.model_id)

    # ---------------------------------------------------------------- Capability validation
    def _update_compatibility(self, node: BaseNode | None) -> None:
        """Show why the node cannot run on its provider and offer one-click alternatives."""
        for widget in self.alternative_buttons:
            self.alternatives_layout.removeWidget(widget)
            widget.deleteLater()
        self.alternative_buttons = []
        result = self.canvas.compatibility(node) if node is not None else None
        if node is None or result is None or result.severity == "ok":
            self.compat_banner.setVisible(False)
            self.alternatives_host.setVisible(False)
            return
        self.compat_banner.setProperty("banner", "danger" if result.blocking else "warning")
        self.compat_banner.style().unpolish(self.compat_banner)
        self.compat_banner.style().polish(self.compat_banner)
        title = (tr("workflow_page.this_provider_cannot_run_this_node", "This provider cannot run this node.")
                 if result.blocking else tr("workflow_page.check_this_node_s_model", "Check this node's model."))
        self.compat_banner.set_text(f"<b>{html.escape(title)}</b> {html.escape(result.reason)}")
        self.compat_banner.setVisible(True)
        options = self.canvas.alternatives(node) if result.blocking else []
        for option in options:
            widget = button(tr("workflow.use_label", "Use {label}", label=option.label()), tooltip=tr("workflow.switch_this_node_to_this", "Switch this node to this provider"))
            widget.clicked.connect(lambda _checked=False, o=option: self._apply_alternative(o))
            self.alternatives_layout.addWidget(widget)
            self.alternative_buttons.append(widget)
        self.alternatives_host.setVisible(bool(options))

    def _apply_alternative(self, option: Any) -> None:
        node = self._selected_node()
        if node is None:
            return
        ok, reason = self.canvas.set_node_target(node.id, option.provider_id, option.model_id or None)
        self._on_node_selected(node.id)
        if ok:
            self.inspector_hint.setText(tr("workflow.switched_to_provider_name", "Switched to {provider_name}.", provider_name=option.provider_name))
        else:
            self.inspector_hint.setText(reason)

    def compatibility_problems(self, graph: WorkflowGraph | None = None) -> list[str]:
        """User-facing reasons why nodes of ``graph`` cannot run (same check as the runner)."""
        target = graph or self.graph
        return [tr("workflow_page.node_title_reason", "'{title}': {reason}", title=node.title, reason=result.reason)
                for node, result in target.compatibility_issues(self.canvas.capability_matrix())]

    # ---------------------------------------------------------------- Node parameters
    def _build_param_controls(self, node: BaseNode | None) -> None:
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        self.param_widgets = {}
        specs = NODE_PARAMETER_SPECS.get(node.node_type, ()) if node is not None else ()
        self.params_title.setVisible(bool(specs))
        self.params_host.setVisible(bool(specs))
        for spec in specs:
            widget = self._param_widget(spec, node.parameters.get(spec.key, spec.default))
            if spec.tooltip:
                widget.setToolTip(spec.display_tooltip())
            self.param_widgets[spec.key] = widget
            self.params_form.addRow(f"{spec.display_label()}:", widget)
        self._update_param_notes(node)

    def _param_widget(self, spec: ParamSpec, value: Any) -> QWidget:
        key = spec.key
        if spec.kind == "bool":
            widget = QCheckBox()
            widget.setChecked(bool(value) if not isinstance(value, str) else value.lower() in ("1", "true", "yes", "on"))
            widget.toggled.connect(lambda checked, k=key: self._on_param_changed(k, bool(checked)))
            return widget
        if spec.kind == "choice":
            widget = QComboBox()
            for text, data in spec.display_choices():
                widget.addItem(text, data)
            index = next((i for i, (_t, data) in enumerate(spec.choices) if data == value), -1)
            widget.setCurrentIndex(index if index >= 0 else 0)
            widget.currentIndexChanged.connect(
                lambda index, k=key, w=widget: self._on_param_changed(k, w.itemData(index)))
            return widget
        if spec.kind == "int":
            widget = QSpinBox()
            widget.setRange(int(spec.minimum if spec.minimum is not None else 0),
                            int(spec.maximum if spec.maximum is not None else 1_000_000))
            widget.setSingleStep(int(spec.step or 1))
            if spec.suffix:
                widget.setSuffix(spec.display_suffix())
            try:
                widget.setValue(int(float(value)))
            except (TypeError, ValueError):
                widget.setValue(int(spec.default or 0))
            widget.valueChanged.connect(lambda number, k=key: self._on_param_changed(k, int(number)))
            return widget
        if spec.kind == "float":
            widget = QDoubleSpinBox()
            widget.setDecimals(2)
            widget.setRange(float(spec.minimum if spec.minimum is not None else 0.0),
                            float(spec.maximum if spec.maximum is not None else 1_000.0))
            widget.setSingleStep(float(spec.step or 0.1))
            if spec.suffix:
                widget.setSuffix(spec.display_suffix())
            try:
                widget.setValue(float(value))
            except (TypeError, ValueError):
                widget.setValue(float(spec.default or 0.0))
            widget.valueChanged.connect(lambda number, k=key: self._on_param_changed(k, float(number)))
            return widget
        widget = QLineEdit()
        widget.setText("" if value is None else str(value))
        widget.textChanged.connect(lambda text, k=key: self._on_param_changed(k, text))
        return widget

    def _on_param_changed(self, key: str, value: Any) -> None:
        node = self._selected_node()
        if self._populating or node is None:
            return
        node.parameters[key] = value
        self._update_param_notes(node)
        if key in ("context_limit", "max_tokens"):
            self._show_vram_limit(node)

    def _update_param_notes(self, node: BaseNode | None) -> None:
        notes: list[str] = []
        if node is not None:
            provider = get_provider(node.provider_id)
            if provider is not None:
                try:
                    notes = parameter_notes(node, provider)
                except Exception:  # noqa: BLE001 - notes are advisory
                    notes = []
        self.param_notes_label.setText("\n".join(notes))

    # ---------------------------------------------------------------- Local context clamp (VRAM)
    def _show_vram_limit(self, node: BaseNode) -> None:
        limit = node.parameters.get("vram_context_limit") if node.node_type == "llm" else None
        if limit and not node.is_cloud:
            self.vram_label.setText(tr("workflow.on_this_device_the_context", "On this device the context is clamped to {int:,} tokens (what fits in memory, from the advisor).", int=int(limit)))
        else:
            self.vram_label.setText("")

    def _local_llm_records(self, graph: WorkflowGraph) -> dict[str, Any]:
        """Registry records of the models used by on-device LLM nodes (``None`` when not downloaded)."""
        records: dict[str, Any] = {}
        for node in graph.nodes.values():
            if node.node_type != "llm" or node.provider_id != _ON_DEVICE_PROVIDER or not node.model_id:
                continue
            try:
                records[node.id] = self.ctx.registry.get_model(node.model_id)
            except Exception:  # noqa: BLE001 - an unreadable registry just means "no clamp"
                records[node.id] = None
        return records

    def _update_vram_limit(self) -> None:
        """Ask the advisor (off the GUI thread) how much context fits for a local LLM node's model."""
        node = self._selected_node()
        if node is None or node.node_type != "llm" or node.provider_id != _ON_DEVICE_PROVIDER or not node.model_id:
            return
        try:
            record = self.ctx.registry.get_model(node.model_id)
        except Exception:  # noqa: BLE001
            record = None
        if record is None:
            if node.parameters.pop("vram_context_limit", None) is not None:
                self._show_vram_limit(node)
            return
        from noelle.app.context import summary_from_record
        from noelle.app.services.task_runner import runner

        node_id, model_id, ctx = node.id, node.model_id, self.ctx

        def work() -> int | None:
            return ctx.assess(summary_from_record(record)).context_tokens

        def done(tokens: Any) -> None:
            if not widget_alive(self):
                return
            target = self.graph.nodes.get(node_id)
            if target is None or target.model_id != model_id:
                return
            if isinstance(tokens, int) and tokens > 0:
                target.parameters["vram_context_limit"] = tokens
            else:
                target.parameters.pop("vram_context_limit", None)
            if self._selected_node_id == node_id:
                self._show_vram_limit(target)

        runner().submit(work, on_result=done, on_error=lambda _message: None)

    # ---------------------------------------------------------------- Provider discovery
    def refresh_capabilities(self, *, force: bool = True) -> bool:
        """Rebuild the capability matrix on a task thread (``force``: ignore the cache TTL)."""
        if self._discovering:
            return False
        from noelle.app.services.task_runner import runner

        self._discovering = True
        self.refresh_providers_btn.setEnabled(False)
        self.discovery_status.setText(tr("workflow.checking_providers", "Checking providers…"))
        facts = getattr(getattr(self.ctx, "runtime", None), "runtime_caps", None) or None
        service = discovery.service()

        def work() -> Any:
            return service.refresh(force=force, runtime_facts=facts)

        runner().submit(work, on_result=self._on_capabilities, on_error=self._on_capabilities_failed)
        return True

    def _on_capabilities(self, matrix: Any) -> None:
        if not widget_alive(self):
            return
        self._discovering = False
        self.refresh_providers_btn.setEnabled(True)
        self.canvas.set_capability_matrix(None)  # follow the refreshed discovery
        self._show_discovery_status(matrix)
        if self._selected_node_id:
            self._on_node_selected(self._selected_node_id)

    def _on_capabilities_failed(self, message: str) -> None:
        if not widget_alive(self):
            return
        self._discovering = False
        self.refresh_providers_btn.setEnabled(True)
        self.discovery_status.setText(tr("workflow.provider_check_failed_message", "Provider check failed: {message}", message=message))

    def _show_discovery_status(self, matrix: Any) -> None:
        matrix = matrix or self.canvas.capability_matrix()
        live = [e for e in matrix.providers.values() if e.live]
        if not matrix.created_at:
            self.discovery_status.setText(tr("workflow.provider_capabilities_built_in_table", "Provider capabilities: built-in table (not checked yet)."))
            return
        parts = [tr("workflow_page.provider_model_count", "{name}: {count} models", name=e.name, count=len(e.models))
                 for e in live]
        ollama = matrix.entry("ollama")
        if ollama is not None and ollama.status == "unavailable":
            parts.append(tr("workflow_page.ollama_is_not_running", "Ollama is not running"))
        if parts:
            self.discovery_status.setText(tr("workflow_page.providers_checked_details", "Providers checked. {details}",
                                             details="; ".join(parts)))
        else:
            self.discovery_status.setText(tr("workflow_page.providers_checked_no_live_lists",
                                             "Providers checked. No live model lists (no keys or servers)."))

    _PROMPT_PARAMETERS = {"input": "value", "tts": "text", "embedding": "text", "rag": "query"}

    def _prompt_parameter(self, node: BaseNode) -> str:
        """The parameter the node's own ``build_request`` reads for the inspector's text."""
        return self._PROMPT_PARAMETERS.get(node.node_type, "prompt")

    def _prompt_text(self, node: BaseNode) -> str:
        params = node.parameters
        for key in (self._prompt_parameter(node), "prompt", "text", "query", "value"):
            value = params.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    def _on_prompt_changed(self) -> None:
        node = self._selected_node()
        if self._populating or node is None:
            return
        node.parameters[self._prompt_parameter(node)] = self.prompt_edit.toPlainText()

    def _on_local_only_toggled(self, checked: bool) -> None:
        node = self._selected_node()
        if self._populating or node is None:
            return
        notice = self.canvas.set_node_local_only(node.id, checked)  # re-populates via node_changed
        if notice:
            self.inspector_hint.setText(notice)

    def _on_approval_toggled(self, checked: bool) -> None:
        node = self._selected_node()
        if self._populating or node is None:
            return
        self.canvas.set_node_cloud_approval(node.id, checked)

    def _on_canvas_node_changed(self, node_id: str) -> None:
        if node_id == self._selected_node_id:
            hint = self.inspector_hint.text()
            self._on_node_selected(node_id)
            if hint and not self.inspector_hint.text():
                self.inspector_hint.setText(hint)

    # ---------------------------------------------------------------- Running
    def _consent_timeout(self) -> float:
        if self.consent_timeout_s is not None:
            return float(self.consent_timeout_s)
        try:
            return max(5.0, float(self.ctx.settings.get("workflow.consent_timeout_s", DEFAULT_TIMEOUT_S)))
        except (TypeError, ValueError):
            return DEFAULT_TIMEOUT_S

    def _confirm_cloud_run(self, graph: WorkflowGraph) -> bool:
        """Run-level consent for Hybrid and Cloud-Only workflows that contain cloud nodes."""
        lines = []
        for node in graph.get_cloud_nodes():
            name, _url, host = describe_provider(node.provider_id)
            note = (tr("workflow_page.always_allowed", "always allowed") if node.cloud_approved
                    else tr("workflow_page.you_review_the_payload_first", "you review the payload first"))
            lines.append(f"• {node.title}: {name} → {host} ({note})")
        dlg = QMessageBox(self)
        dlg.setWindowTitle(tr("workflow.confirm_cloud_egress", "Confirm Cloud Egress"))
        dlg.setIcon(QMessageBox.Icon.Warning)
        if graph.privacy_mode == PrivacyMode.CLOUD_ONLY:
            dlg.setText(tr("workflow_page.confirm_cloud_only_run",
                           "Cloud-Only mode: this workflow will dispatch data to external cloud APIs:\n\n"
                           "{lines}\n\nProceed?", lines="\n".join(lines)))
        else:
            dlg.setText(tr("workflow_page.confirm_hybrid_run",
                           "Hybrid mode: this workflow will dispatch data to external cloud APIs:\n\n"
                           "{lines}\n\nProceed?", lines="\n".join(lines)))
        dlg.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        dlg.setDefaultButton(QMessageBox.StandardButton.Cancel)
        # exec() returns a plain int; compare as the enum so the check never depends on int/enum equality.
        return QMessageBox.StandardButton(dlg.exec()) == QMessageBox.StandardButton.Ok

    def _run_pipeline(self) -> None:
        if self._running:
            return
        graph = self.graph
        consent = False
        # Capability check first: never ask for cloud consent for a run the runner would refuse.
        problems = self.compatibility_problems(graph)
        if problems:
            message = tr("workflow_page.run_refused_incompatible_provider", "Run refused: incompatible provider. {problems}",
                         problems=" ".join(problems))
            self._show_run_banner("danger", message)
            for node_id in self.canvas.incompatible_nodes():
                self.canvas.set_node_status(node_id, "error")
            self.ctx.toast(tr("workflow.some_nodes_cannot_run_on", "Some nodes cannot run on their provider."), "error")
            return
        # Pre-dispatch Privacy Check (Local-Only graphs with cloud nodes are refused by the runner)
        if graph.privacy_mode in (PrivacyMode.HYBRID, PrivacyMode.CLOUD_ONLY) and graph.has_cloud_nodes():
            if not self._confirm_cloud_run(graph):
                return
            consent = True

        from noelle.app.services.task_runner import runner

        # The run works on a snapshot so edits made while it waits for approval cannot race it.
        snapshot = copy.deepcopy(graph)
        self._run_graph = snapshot
        self._running = True
        self.canvas.clear_statuses()
        self._consent_gate.timeout_s = self._consent_timeout()
        self.run_btn.setEnabled(False)
        self.run_btn.setText(tr("workflow.running", "Running..."))
        for widget in (self.template_combo, self.open_btn, self.canvas):
            widget.setEnabled(False)
        self._show_run_banner("info", tr("workflow_page.running_workflow", "Running workflow…"))
        gate = self._consent_gate
        signals = self._run_signals
        records = self._local_llm_records(snapshot)
        ctx = self.ctx

        def work() -> WorkflowResult:
            # Executes on a worker thread: progress and consent go through queued Qt signals.
            _apply_vram_limits(ctx, snapshot, records)
            run = WorkflowRunner(node_callback=signals.node_status.emit, consent_callback=gate.decide)
            return run.execute(snapshot, consent_given=consent)

        runner().submit(work, on_result=self._on_run_result, on_error=self._on_run_failed)

    def _on_run_result(self, res: WorkflowResult) -> None:
        graph = self._run_graph or self.graph
        self._finish_run()
        self._show_telemetry(res, graph)
        if not res.is_success:
            if res.error_code == ERROR_INCOMPATIBLE_PROVIDER:
                self.canvas.refresh_node()
            kind = "warning" if res.error_code == ERROR_CONSENT_DENIED else "danger"
            message = res.error_message or tr("workflow_page.execution_failed", "Execution failed.")
            self._show_run_banner(kind, message)
            self.ctx.toast(message, "warning" if kind == "warning" else "error")
            return
        self._show_run_banner("success", tr("workflow_page.run_finished_in_ms", "Run finished in {latency_ms:.0f} ms.",
                                            latency_ms=res.total_latency_ms))
        self.tabs.setCurrentIndex(1)

    def _on_run_failed(self, message: str) -> None:
        self._finish_run()
        self._show_run_banner("danger", message)
        self.ctx.toast(message, "error")

    def _show_telemetry(self, res: WorkflowResult, graph: WorkflowGraph) -> None:
        self.stat_latency.setText(tr("workflow.latency_total_latency_ms_1f", "Latency: {total_latency_ms:.1f} ms", total_latency_ms=res.total_latency_ms))
        self.stat_cost.setText(tr("workflow.cost_total_cost_usd_6f", "Cost: ${total_cost_usd:.6f}", total_cost_usd=res.total_cost_usd))
        self.stat_tokens.setText(tr("workflow.tokens_total_tokens", "Tokens: {total_tokens}", total_tokens=res.total_tokens))
        self.telemetry_table.setRowCount(0)
        for nid, tel in res.telemetry.items():
            node = graph.nodes.get(nid)
            row = self.telemetry_table.rowCount()
            self.telemetry_table.insertRow(row)
            self.telemetry_table.setItem(row, 0, QTableWidgetItem(node.title if node else nid))
            self.telemetry_table.setItem(row, 1, QTableWidgetItem(node.provider_id if node else "—"))
            self.telemetry_table.setItem(row, 2, QTableWidgetItem(f"{tel.latency_ms:.1f} ms"))
            self.telemetry_table.setItem(row, 3, QTableWidgetItem(f"${tel.cost_usd:.6f}"))
            self.telemetry_table.setItem(row, 4, QTableWidgetItem(str(tel.input_tokens + tel.output_tokens)))
        self.output_view.setPlainText(json.dumps(res.to_dict()["node_outputs"], indent=2, default=str))

    def _finish_run(self) -> None:
        self._running = False
        self.run_btn.setEnabled(True)
        self.run_btn.setText(tr("workflow.run_pipeline", "▶ Run Pipeline"))
        for widget in (self.template_combo, self.open_btn, self.canvas):
            widget.setEnabled(True)

    def _on_node_step(self, node_id: str, status: str) -> None:
        self.canvas.set_node_status(node_id, status)

    # ---------------------------------------------------------------- Payload consent (GUI thread)
    def _on_consent_requested(self, token: int, node: Any, preview: DispatchPreview) -> None:
        if self._consent_dialog is not None:  # one review at a time; the runner is sequential
            self._consent_gate.answer(token, ConsentDecision.DENY)
            return
        dlg = PayloadInspectorDialog(preview, self, timeout_s=self._consent_gate.timeout_s)
        self._consent_dialog = dlg
        self._consent_token = token
        dlg.finished.connect(self._on_consent_dialog_finished)
        dlg.open()

    def _on_consent_dialog_finished(self, _result: int) -> None:
        dlg, token = self._consent_dialog, self._consent_token
        self._consent_dialog = None
        self._consent_token = None
        if dlg is None or token is None:
            return
        decision = dlg.decision()
        if decision.allows and dlg.remember_node():
            node = self.graph.nodes.get(dlg.preview.node_id)
            if node is not None and node.provider_id == dlg.preview.provider_id:
                self.canvas.set_node_cloud_approval(node.id, True)
        self._consent_gate.answer(token, decision)
        dlg.deleteLater()

    def _on_consent_expired(self, token: int) -> None:
        if self._consent_dialog is not None and self._consent_token == token:
            self._consent_dialog.expire()

    def shutdown(self) -> None:
        """Deny any pending payload review so a waiting run thread finishes promptly."""
        self._consent_gate.cancel()
        if self._consent_dialog is not None:
            self._consent_dialog.expire()

    # ---------------------------------------------------------------- Run banner
    def _show_run_banner(self, kind: str, text: str) -> None:
        if self._run_banner is not None:
            self._run_banner_layout.removeWidget(self._run_banner)
            self._run_banner.deleteLater()
            self._run_banner = None
        self._run_banner_kind = kind if text else ""
        self._run_banner_message = text
        if text:
            self._run_banner = Banner(kind or "info", html.escape(text))
            self._run_banner_layout.addWidget(self._run_banner)
        self._run_banner_host.setVisible(bool(text))

    def run_banner_text(self) -> str:
        return self._run_banner_message

    def run_banner_kind(self) -> str:
        return self._run_banner_kind

    # ---------------------------------------------------------------- Decision advisor & test suite
    def _recalculate_decision(self) -> None:
        queries = self.queries_spin.value()
        in_toks = self.input_tokens_spin.value()
        out_toks = self.output_tokens_spin.value()
        assessment = self._advisor.evaluate(queries, in_toks, out_toks)

        self.decision_banner.set_text(
            tr("workflow.recommended_strategy_recommended_strategy_strategic", "Recommended Strategy: {recommended_strategy}\n{strategic_rationale}", recommended_strategy=assessment.recommended_strategy, strategic_rationale=assessment.strategic_rationale)
        )

        def per_month(value: float) -> str:
            return tr("workflow_page.usd_per_month", "${value:,.2f} / month", value=value)

        rows = [
            (tr("workflow_page.direct_api_costs", "Direct API Costs"), per_month(assessment.cloud_monthly_cost_usd), per_month(0.0)),
            (tr("workflow_page.local_electricity_overhead", "Local Electricity Overhead"), per_month(0.0), per_month(self._advisor.hardware.monthly_electricity_usd)),
            (tr("workflow_page.hardware_amortization", "Hardware Amortization"), per_month(0.0), per_month(self._advisor.hardware.monthly_amortization_usd)),
            (tr("workflow_page.total_monthly_net_cost", "Total Monthly Net Cost"), per_month(assessment.cloud_monthly_cost_usd), per_month(assessment.local_monthly_cost_usd)),
            (tr("workflow_page.monthly_net_savings", "Monthly Net Savings"),
             tr("workflow_page.usd_difference", "— (${value:,.2f} difference)", value=assessment.monthly_savings_usd),
             f"${assessment.monthly_savings_usd:,.2f} ({assessment.savings_percentage:.1f}%)"),
            (tr("workflow_page.average_latency", "Average Latency"),
             tr("workflow_page.latency_network_compute", "{latency_ms:.1f} ms (network + compute)", latency_ms=assessment.latency_cloud_ms),
             tr("workflow_page.latency_pcie_direct", "{latency_ms:.1f} ms (PCIe direct)", latency_ms=assessment.latency_local_ms)),
            (tr("workflow_page.break_even_threshold", "Break-Even Threshold"),
             tr("workflow_page.queries_per_day", "{count:,} queries / day", count=assessment.break_even_queries_per_day),
             tr("workflow_page.parity_reached_in_days", "Parity reached in {days:.1f} days", days=assessment.break_even_days)),
        ]

        for r_idx, (dimension, cloud_val, local_val) in enumerate(rows):
            self.decision_table.setItem(r_idx, 0, QTableWidgetItem(dimension))
            self.decision_table.setItem(r_idx, 1, QTableWidgetItem(cloud_val))
            self.decision_table.setItem(r_idx, 2, QTableWidgetItem(local_val))

        mode = self.breakeven_mode.currentData() or VOLUME
        curve = breakeven_curve(self._advisor, queries, in_toks, out_toks, mode=mode)
        self.breakeven_chart.set_curve(curve)
        self.breakeven_summary.setText(self.breakeven_chart.summary_text())

    def _generate_tts_suite(self) -> None:
        suite = generate_tts_suite(count=10)
        self.test_suite_list.clear()
        for tc in suite:
            challenges = ", ".join(tc.expected_challenges)
            item = QListWidgetItem(tr("workflow.upper_text_challenges_challenges", "[{upper}]  {text}\n  ↳ Challenges: {challenges}", upper=tc.category.upper(), text=tc.text, challenges=challenges))
            self.test_suite_list.addItem(item)
