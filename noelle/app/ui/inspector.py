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
from noelle.app.i18n import tr

PAGE_HINTS = {
    "discover": tr("inspector.hint_discover", "Browse and score open-weight models for this machine."),
    "mission": tr("inspector.hint_mission", "Describe a task and let Noelle assemble a model plan."),
    "workspace": tr("inspector.hint_workspace", "Load a model, run inference and inspect its configuration."),
    "knowledge": tr("inspector.hint_knowledge", "Index documents, inspect chunks and test retrieval."),
    "evaluate": tr("inspector.hint_evaluate", "Run reproducible evaluations and compare results."),
    "labs": tr("inspector.hint_labs", "Embedding, speech, vision and generator experiments."),
    "training": tr("inspector.hint_training", "Configure and monitor LoRA / QLoRA training runs."),
    "workflow": tr("inspector.hint_workflow", "Build batch graph workflows from reusable nodes."),
    "compare": tr("inspector.hint_compare", "Run a shared prompt across several models."),
    "storage": tr("inspector.hint_storage", "Inspect disks, model repositories, caches and downloads."),
    "server": tr("inspector.hint_server", "OpenAI-compatible local API server and endpoint aliases."),
}


def _runtime_state_text(state: str) -> str:
    """Display text for a runtime state value; unknown states are shown as they are."""
    names = {
        "stopped": tr("inspector.state_stopped", "stopped"),
        "starting": tr("inspector.state_starting", "starting"),
        "warming": tr("inspector.state_warming", "warming"),
        "ready": tr("inspector.state_ready", "ready"),
        "reconnecting": tr("inspector.state_reconnecting", "reconnecting"),
        "restarting": tr("inspector.state_restarting", "restarting"),
        "crashed": tr("inspector.state_crashed", "crashed"),
        "unresponsive": tr("inspector.state_unresponsive", "unresponsive"),
        "failed": tr("inspector.state_failed", "failed"),
    }
    return names.get(state, state)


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

        self.layout_box.addWidget(label(tr("inspector.inspector", "INSPECTOR"), "eyebrow"))
        self.page_title = label("", "h3", wrap=True)
        self.layout_box.addWidget(self.page_title)
        self.page_hint = label("", "faint", wrap=True)
        self.layout_box.addWidget(self.page_hint)

        self.layout_box.addWidget(divider())
        self.layout_box.addWidget(label(tr("inspector.active_model", "ACTIVE MODEL"), "eyebrow"))
        self.model_name = label(tr("inspector.no_model_selected", "No model selected"), "h3", wrap=True)
        self.layout_box.addWidget(self.model_name)
        self.model_meta = label("", "faint", wrap=True)
        self.layout_box.addWidget(self.model_meta)
        self.model_compat = Pill("", "unknown")
        self.model_compat.hide()
        self.layout_box.addWidget(self.model_compat, 0, Qt.AlignmentFlag.AlignLeft)

        self.layout_box.addWidget(divider())
        self.layout_box.addWidget(label(tr("inspector.system", "SYSTEM"), "eyebrow"))
        self.gpu = self._field(tr("inspector.accelerator", "Accelerator"), "—")
        self.memory = self._field(tr("inspector.usable_memory", "Usable memory"), "—")
        self.runtime = self._field(tr("inspector.runtime", "Runtime"), _runtime_state_text("stopped"))
        self.loaded = self._field(tr("inspector.loaded_models", "Loaded models"), tr("inspector.none", "none"))
        self.downloads = self._field(tr("nav.downloads", "Downloads"), tr("inspector.idle", "idle"))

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
            self.model_name.setText(tr("inspector.no_model_selected", "No model selected"))
            self.model_meta.setText("")
            self.model_compat.hide()
            return
        self.model_name.setText(summary.name)
        facts = [summary.namespace]
        task = tasks.task_label(summary.pipeline_tag)
        if task:
            facts.append(task)
        if summary.param_count:
            facts.append(tr("inspector.params", "{params} params", params=format_params(summary.param_count)))
        self.model_meta.setText(" · ".join(facts))
        compat = self.ctx.compat(summary)
        if compat is None:
            self.model_compat.hide()
            return
        self.model_compat.set_level(compat.level)
        if compat.score is not None:
            self.model_compat.set_text(tr("inspector.score_label", "{score}/100 · {label}", score=compat.score,
                                          label=compat.label))
        else:
            self.model_compat.set_text(compat.label)
        self.model_compat.setToolTip(compat.detail)
        self.model_compat.show()

    def update_metrics(self, metrics: Any) -> None:
        self._metrics = metrics
        self.gpu.setText(metrics.gpu.name)
        self.memory.setText(tr("inspector.usable_bytes", "{size} usable", size=format_bytes(metrics.budget_usable))
                            if metrics.budget_usable else "—")
        loaded = metrics.loaded_models or []
        self.loaded.setText(f"{len(loaded)}" if loaded else tr("inspector.none", "none"))
        self.loaded.setToolTip("\n".join(m["model_id"] for m in loaded))

    def update_runtime(self, state: str) -> None:
        self.runtime.setText(_runtime_state_text(state))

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
            self.downloads.setText(tr("inspector.idle", "idle"))
            return
        done = sum(j.downloaded_bytes for j in jobs)
        total = sum(j.download_bytes for j in jobs)
        if total:
            self.downloads.setText(tr("inspector.active_downloads_percent", "{count} active · {percent:.0f}%",
                                      count=len(jobs), percent=done / total * 100))
        else:
            self.downloads.setText(tr("inspector.active_downloads", "{count} active", count=len(jobs)))