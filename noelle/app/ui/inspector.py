"""Contextual right-hand inspector: current page, active model and machine state."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

from noelle.app.context import AppContext
from noelle.app.ui.navigation_bar import PAGE_INFO
from noelle.app.ui.widgets.common import Pill, divider, label
from noelle.runtime import tasks
from noelle.runtime.preflight import format_bytes, format_params

PAGE_HINTS = {
    "discover": "Browse and score open-weight models for this machine.",
    "mission": "Describe a task and let Noelle assemble a model plan.",
    "workspace": "Load a model, run inference and inspect its configuration.",
    "knowledge": "Index documents, inspect chunks and test retrieval.",
    "evaluate": "Run reproducible evaluations and compare results.",
    "labs": "Embedding, speech, vision and generator experiments.",
    "training": "Configure and monitor LoRA / QLoRA training runs.",
    "workflow": "Build batch graph workflows from reusable nodes.",
    "compare": "Run a shared prompt across several models.",
    "storage": "Inspect disks, model repositories, caches and downloads.",
    "server": "OpenAI-compatible local API server and endpoint aliases.",
}


class InspectorPanel(QFrame):
    """Always-visible context panel; toggled from the toolbar or the View menu."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setObjectName("Inspector")
        self.setMinimumWidth(258)
        self.setMaximumWidth(320)
        self._page_key = "discover"
        self._summary: Any | None = None
        self._metrics: Any | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self.layout_box = QVBoxLayout(body)
        self.layout_box.setContentsMargins(12, 12, 12, 12)
        self.layout_box.setSpacing(6)
        scroll.setWidget(body)
        outer.addWidget(scroll)

        self.layout_box.addWidget(label("INSPECTOR", "eyebrow"))
        self.page_title = label("", "h3", wrap=True)
        self.layout_box.addWidget(self.page_title)
        self.page_hint = label("", "faint", wrap=True)
        self.layout_box.addWidget(self.page_hint)

        self.layout_box.addWidget(divider())
        self.layout_box.addWidget(label("ACTIVE MODEL", "eyebrow"))
        self.model_name = label("No model selected", "h3", wrap=True)
        self.layout_box.addWidget(self.model_name)
        self.model_meta = label("", "faint", wrap=True)
        self.layout_box.addWidget(self.model_meta)
        self.model_compat = Pill("", "unknown")
        self.model_compat.hide()
        self.layout_box.addWidget(self.model_compat, 0, Qt.AlignmentFlag.AlignLeft)

        self.layout_box.addWidget(divider())
        self.layout_box.addWidget(label("SYSTEM", "eyebrow"))
        self.gpu = self._field("Accelerator", "—")
        self.memory = self._field("Usable memory", "—")
        self.runtime = self._field("Runtime", "stopped")
        self.loaded = self._field("Loaded models", "none")
        self.downloads = self._field("Downloads", "idle")

        self.layout_box.addStretch(1)
        self.set_page("discover")

        ctx.hardware.hardware_telemetry_updated.connect(self.update_metrics)
        ctx.runtime.state_changed.connect(self.update_runtime)
        ctx.downloads.job_updated.connect(lambda _r: self._update_downloads())

    # ----------------------------------------------------------------- API
    def set_page(self, key: str) -> None:
        self._page_key = key
        title, _icon = PAGE_INFO.get(key, (key.title(), "dot"))
        self.page_title.setText(title)
        self.page_hint.setText(PAGE_HINTS.get(key, ""))

    def set_model(self, summary: Any | None) -> None:
        self._summary = summary
        if summary is None:
            self.model_name.setText("No model selected")
            self.model_meta.setText("")
            self.model_compat.hide()
            return
        self.model_name.setText(summary.name)
        facts = [summary.namespace]
        task = tasks.task_label(summary.pipeline_tag)
        if task:
            facts.append(task)
        if summary.param_count:
            facts.append(f"{format_params(summary.param_count)} params")
        self.model_meta.setText(" · ".join(facts))
        compat = self.ctx.compat(summary)
        if compat is None:
            self.model_compat.hide()
            return
        self.model_compat.set_level(compat.level)
        score = f"{compat.score}/100 · " if compat.score is not None else ""
        self.model_compat.set_text(f"{score}{compat.label}")
        self.model_compat.setToolTip(compat.detail)
        self.model_compat.show()

    def update_metrics(self, metrics: Any) -> None:
        self._metrics = metrics
        self.gpu.setText(metrics.gpu.name)
        self.memory.setText(f"{format_bytes(metrics.budget_usable)} usable"
                            if metrics.budget_usable else "—")
        loaded = metrics.loaded_models or []
        self.loaded.setText(f"{len(loaded)}" if loaded else "none")
        self.loaded.setToolTip("\n".join(m["model_id"] for m in loaded))

    def update_runtime(self, state: str) -> None:
        self.runtime.setText(state)

    # -------------------------------------------------------------- internal
    def _field(self, caption: str, value: str) -> Any:
        host = QWidget()
        box = QVBoxLayout(host)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(label(caption, "faint"))
        value_label = label(value, "", wrap=True)
        box.addWidget(value_label)
        self.layout_box.addWidget(host)
        return value_label

    def _update_downloads(self) -> None:
        jobs = [j for j in self.ctx.downloads.jobs.values() if j.active]
        if not jobs:
            self.downloads.setText("idle")
            return
        done = sum(j.downloaded_bytes for j in jobs)
        total = sum(j.download_bytes for j in jobs)
        pct = f" · {done / total * 100:.0f}%" if total else ""
        self.downloads.setText(f"{len(jobs)} active{pct}")