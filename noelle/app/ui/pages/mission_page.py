"""Mission Mode: describe a goal, get a local stack, then run the plan step by step with your approval."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle import paths
from noelle.app.context import AppContext
from noelle.app.services import experiments, mission
from noelle.app.services.model_registry import ModelRecord
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.analysis_panel import profile_label
from noelle.app.ui.widgets.common import Banner, Panel, Pill, Spinner, button, clear_layout, divider, label
from noelle.runtime import advisor, evaluation
from noelle.runtime.preflight import format_bytes
from noelle.runtime.protocol import Command

# (goal text the planner reads, its label in the examples menu); the planner matches English and Indonesian keywords.
EXAMPLES = (("A local Indonesian legal assistant for my PDF contracts",
             tr("mission_page.example_legal", "A local Indonesian legal assistant for my PDF contracts")),
            ("A fast coding assistant for Python", tr("mission_page.example_coding", "A fast coding assistant for Python")),
            ("Transcribe my meeting recordings", tr("mission_page.example_transcribe", "Transcribe my meeting recordings")),
            ("Chat with my notes, English only, low memory",
             tr("mission_page.example_notes", "Chat with my notes, English only, low memory")),
            ("I need Indonesian document QA with 16 GB RAM and an RTX 3060",
             tr("mission_page.example_document_qa", "I need Indonesian document QA with 16 GB RAM and an RTX 3060")))
STATUS_LEVEL = {"pending": "unknown", "running": "info", "done": "green", "skipped": "unknown", "failed": "red",
                "manual": "yellow"}
STATUS_TEXT = {"pending": tr("mission_page.status_pending", "To do"), "running": tr("evaluate.running", "Running"),
               "done": tr("mission_page.status_done", "Done"), "skipped": tr("mission_page.status_skipped", "Skipped"),
               "failed": tr("mission_page.status_failed", "Failed"), "manual": tr("mission_page.status_manual", "Manual")}


class MissionPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.plan: mission.MissionPlan | None = None
        self._queue: list[mission.Step] = []
        self._current: mission.Step | None = None
        self._handle: Any = None
        self._planning = False

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 16, 22, 16)
        root.setSpacing(12)

        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label(tr("mission.mission_planner", "MISSION PLANNER"), "eyebrow"))
        titles.addWidget(label(tr("mission.plan_a_local_ai_mission", "Plan a local AI mission"), "h2"))
        titles.addWidget(label(tr("mission.describe_the_outcome_in_your", "Describe the outcome in your own words. Noelle matches models to this machine, "
                               "lists alternatives, and builds an approval-gated execution plan."), "muted", wrap=True))
        root.addLayout(titles)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)

        # ------------------------------------------------------------ objective
        setup = Panel()
        setup.setMinimumWidth(340)
        setup.setMaximumWidth(410)
        side = QVBoxLayout(setup)
        side.setContentsMargins(16, 14, 16, 14)
        side.setSpacing(8)
        side.addWidget(label(tr("mission_page.objective", "OBJECTIVE"), "eyebrow"))
        self.goal = QLineEdit()
        self.goal.setPlaceholderText(tr("mission.e_g_a_local_indonesian", "e.g. A local Indonesian legal assistant for my PDF contracts"))
        self.goal.returnPressed.connect(self.start_planning)
        side.addWidget(self.goal)
        self.plan_btn = button(tr("mission.plan_mission", "Plan mission"), "sparkles", "primary")
        self.plan_btn.clicked.connect(self.start_planning)
        side.addWidget(self.plan_btn)
        self.example = QComboBox()
        self.example.addItem(tr("mission.start_from_an_example", "Start from an example…"), None)
        for example, text in EXAMPLES:
            self.example.addItem(text, example)
        self.example.currentIndexChanged.connect(self._pick_example)
        side.addWidget(self.example)
        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self.spinner = Spinner(14)
        status_row.addWidget(self.spinner)
        self.status = label("", "faint", wrap=True)
        status_row.addWidget(self.status, 1)
        side.addLayout(status_row)
        self.banner = Banner("warning", "")
        self.banner.hide()
        side.addWidget(self.banner)

        side.addWidget(divider())
        side.addWidget(label(tr("mission.hardware_context", "HARDWARE CONTEXT"), "eyebrow"))
        budget = self.ctx.hardware.memory_budget()
        self.hw_gpu = self._fact(side, tr("mission_page.accelerator", "Accelerator"), self.ctx.hardware.gpu.name)
        self.hw_memory = self._fact(side, tr("mission_page.usable_memory", "Usable memory"),
                                    tr("mission.format_bytes_after_headroom", "{format_bytes} after headroom",
                                       format_bytes=format_bytes(budget.usable_bytes)))

        side.addWidget(divider())
        side.addWidget(label(tr("mission_page.task", "TASK"), "eyebrow"))
        self.task_class = label(tr("mission.not_planned_yet", "Not planned yet"), "muted", wrap=True)
        side.addWidget(self.task_class)
        self.task_detail = label("", "faint", wrap=True)
        side.addWidget(self.task_detail)
        side.addStretch(1)
        side.addWidget(label(tr("mission.every_download_conversion_and_server", "Every download, conversion and server start asks for approval before it runs."),
                             "faint", wrap=True))
        splitter.addWidget(setup)

        # ---------------------------------------------------------------- plan
        self.plan_scroll = QScrollArea()
        self.plan_scroll.setWidgetResizable(True)
        self.plan_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        plan_body = QWidget()
        self.plan_layout = QVBoxLayout(plan_body)
        self.plan_layout.setContentsMargins(4, 0, 4, 12)
        self.plan_layout.setSpacing(12)
        self.plan_scroll.setWidget(plan_body)
        splitter.addWidget(self.plan_scroll)
        splitter.setStretchFactor(1, 1)

        self._render_empty_state()
        ctx.hardware.hardware_telemetry_updated.connect(self._update_hardware)
        ctx.downloads.job_finished.connect(self._on_download_finished)

    def _fact(self, layout: QVBoxLayout, caption: str, value: str) -> Any:
        host = QWidget()
        box = QVBoxLayout(host)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(label(caption, "faint"))
        text = label(value, "mono")
        text.setWordWrap(True)
        box.addWidget(text)
        layout.addWidget(host)
        return text

    def _pick_example(self, _index: int) -> None:
        text = self.example.currentData()
        if text:
            self.goal.setText(str(text))
            self.goal.setFocus()

    def _update_hardware(self, metrics: Any) -> None:
        self.hw_gpu.setText(metrics.gpu.name)
        usable = metrics.budget_usable or self.ctx.hardware.memory_budget().usable_bytes
        self.hw_memory.setText(tr("mission.format_bytes_after_headroom", "{format_bytes} after headroom", format_bytes=format_bytes(usable)) if usable else "—")

    def _render_empty_state(self) -> None:
        clear_layout(self.plan_layout)
        panel = Panel()
        box = QVBoxLayout(panel)
        box.setContentsMargins(18, 16, 18, 16)
        box.setSpacing(6)
        box.addWidget(label(tr("mission.no_mission_planned", "NO MISSION PLANNED"), "eyebrow"))
        box.addWidget(label(tr("mission.describe_an_objective_on_the", "Describe an objective on the left and press Plan mission."), "muted", wrap=True))
        box.addWidget(label(tr("mission.the_planner_scores_candidate_models", "The planner scores candidate models against this machine, explains each choice, and "
                            "produces a step-by-step plan you approve before anything runs."), "faint", wrap=True))
        self.plan_layout.addWidget(panel)
        self.plan_layout.addStretch(1)

    # ----------------------------------------------------------- planning
    def start_planning(self) -> None:
        text = self.goal.text().strip()
        if not text or self._planning:
            return
        self._planning = True
        self.plan_btn.setEnabled(False)
        self.spinner.start()
        self.status.setText(tr("mission.reading_your_goal_checking_this", "Reading your goal, checking this machine and searching the Hub…"))
        self.task_class.setText(tr("mission.classifying_the_objective", "Classifying the objective…"))
        self.task_detail.setText("")
        self.banner.hide()
        hardware = self.ctx.hardware_profile()
        registry = self.ctx.registry
        planner = mission.Planner(search=mission.hub_search(self.ctx.hf), info=self.ctx.hf.model_info,
                                  hardware=hardware, local_models=registry.list_models(only_existing=True),
                                  measured=registry.measurements)
        runner().submit(planner.plan, text, on_result=self.set_plan, on_error=self._plan_failed,
                        on_finished=self._planning_done)

    def _planning_done(self) -> None:
        self._planning = False
        self.plan_btn.setEnabled(True)
        self.spinner.stop()

    def _plan_failed(self, message: str) -> None:
        self.status.setText("")
        self.task_class.setText(tr("mission.not_planned_yet", "Not planned yet"))
        self.task_detail.setText("")
        self.banner.set_text(tr("mission.b_could_not_plan_this", "<b>Could not plan this mission:</b> {message}", message=message))
        self.banner.show()

    def set_plan(self, plan: mission.MissionPlan) -> None:
        self.plan = plan
        self._queue = []
        self._current = None
        self.status.setText(tr("mission.plan_ready_title", "Plan ready — {title}.", title=plan.goal.title))
        self.task_class.setText(plan.goal.title)
        detail = [tr("mission_page.profile_value", "Profile: {profile}", profile=profile_label(plan.goal.profile))]
        if plan.eval_dataset:
            detail.append(tr("mission_page.eval_dataset", "Eval dataset: {dataset}", dataset=plan.eval_dataset))
        if plan.goal.commercial:
            detail.append(tr("mission_page.commercial_use", "Commercial use"))
        self.task_detail.setText(" · ".join(detail))
        self._render()

    # ------------------------------------------------------------ render
    def _render(self) -> None:
        clear_layout(self.plan_layout)
        plan = self.plan
        if plan is None:
            return
        summary = Panel()
        box = QVBoxLayout(summary)
        box.setContentsMargins(18, 16, 18, 16)
        box.setSpacing(6)
        box.addWidget(label(tr("mission.mission_plan", "MISSION PLAN"), "eyebrow"))
        box.addWidget(label(plan.goal.title, "h2", wrap=True))
        hw = plan.hardware_note or tr("mission_page.hardware_usable", "{name} · {memory} usable",
                                      name=plan.hardware.name, memory=format_bytes(plan.hardware.usable_bytes))
        profile = profile_label(plan.goal.profile)
        if plan.total_memory:
            hardware_text = tr("mission_page.hardware_profile_memory",
                               "Hardware: {hardware} · profile {profile} · estimated memory ~{memory}",
                               hardware=hw, profile=profile, memory=format_bytes(plan.total_memory))
        else:
            hardware_text = tr("mission_page.hardware_profile", "Hardware: {hardware} · profile {profile}",
                               hardware=hw, profile=profile)
        box.addWidget(label(hardware_text, "muted", wrap=True))
        for warning in plan.warnings:
            box.addWidget(label(f"⚠ {warning}", "faint", wrap=True))
        actions = QHBoxLayout()
        self.run_all_btn = button(tr("mission.run_all_steps", "Run all steps"), "play", "primary")
        self.run_all_btn.clicked.connect(self.run_all)
        actions.addWidget(self.run_all_btn)
        export = button(tr("mission.export_plan", "Export plan"), "download", "ghost")
        export.clicked.connect(self._export)
        actions.addWidget(export)
        actions.addStretch(1)
        box.addLayout(actions)
        self.plan_layout.addWidget(summary)

        self.plan_layout.addWidget(label(tr("mission.recommended_stack", "RECOMMENDED STACK"), "eyebrow"))
        for component in plan.components:
            self.plan_layout.addWidget(self._component_card(component))
        if plan.goal.task == "rag":
            store = Panel()
            row = QHBoxLayout(store)
            row.setContentsMargins(16, 12, 16, 12)
            row.addWidget(label(tr("mission.vector_store", "Vector store"), "muted"))
            row.addWidget(label(tr("mission.sqlite_sqlite_vec_on_this", "SQLite + sqlite-vec on this machine"), "h3"), 1)
            self.plan_layout.addWidget(store)

        self.plan_layout.addWidget(label(tr("mission_page.steps", "STEPS"), "eyebrow"))
        self.steps_host = QWidget()
        self.steps_layout = QVBoxLayout(self.steps_host)
        self.steps_layout.setContentsMargins(0, 0, 0, 0)
        self.steps_layout.setSpacing(8)
        self.plan_layout.addWidget(self.steps_host)
        self._render_steps()
        self.plan_layout.addStretch(1)

    def _component_card(self, component: mission.Component) -> QWidget:
        card = QFrame()
        card.setProperty("card", True)
        col = QVBoxLayout(card)
        col.setContentsMargins(16, 14, 16, 14)
        col.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(label(component.title.upper(), "eyebrow"))
        head.addStretch(1)
        col.addLayout(head)
        candidate = component.candidate
        if candidate is None:
            col.addWidget(label(tr("mission.nothing_suitable_found_note", "Nothing suitable found. {note}", note=component.note), "muted", wrap=True))
            return card
        title_row = QHBoxLayout()
        title_row.addWidget(label(candidate.model_id, "h3", wrap=True), 1)
        assessment = candidate.assessment
        title_row.addWidget(Pill(f"{assessment.score}/100 · {assessment.grade}", assessment.level))
        col.addLayout(title_row)
        rec = assessment.recommended
        if rec is not None:
            memory = f" · ~{format_bytes(rec.memory_bytes)}" if rec.memory_bytes else ""
            col.addWidget(label(tr("mission.runs_as_label_with_runtime", "Runs as {label} with {runtime}{memory} · {speed_text}", label=rec.label, runtime=rec.runtime, memory=memory, speed_text=assessment.speed_text()),
                                "muted", wrap=True))
        for reason in candidate.reasons[:4]:
            col.addWidget(label(f"• {reason}", "faint", wrap=True))
        if component.alternatives:
            alt_row = QHBoxLayout()
            alt_row.addWidget(label(tr("mission.alternatives", "Alternatives"), "faint"))
            combo = QComboBox()
            combo.addItem(tr("mission.keep_this_choice", "Keep this choice"), None)
            for alt in component.alternatives:
                combo.addItem(f"{alt.model_id} · {alt.assessment.score}/100", alt.model_id)
            combo.currentIndexChanged.connect(lambda _i, c=combo, comp=component: self._swap(comp, c.currentData()))
            alt_row.addWidget(combo, 1)
            open_btn = button(tr("mission.open_in_workspace", "Open in Workspace"), None, "link")
            open_btn.clicked.connect(lambda _=False, s=candidate.summary: self.ctx.open_model(s))
            alt_row.addWidget(open_btn)
            col.addLayout(alt_row)
        return card

    def _swap(self, component: mission.Component, model_id: str | None) -> None:
        if not model_id or self.plan is None or self._current is not None:
            return
        chosen = next((a for a in component.alternatives if a.model_id == model_id), None)
        if chosen is None or component.candidate is None:
            return
        component.alternatives = [a for a in component.alternatives if a is not chosen] + [component.candidate]
        component.candidate = chosen
        self.plan.steps = mission.build_steps(self.plan.goal, self.plan.components, self.plan.eval_dataset)
        self._render()

    def _render_steps(self) -> None:
        if self.plan is None:
            return
        clear_layout(self.steps_layout)
        for index, step in enumerate(self.plan.steps, start=1):
            row = QFrame()
            row.setProperty("card", True)
            line = QHBoxLayout(row)
            line.setContentsMargins(14, 10, 14, 10)
            line.setSpacing(12)
            line.addWidget(label(str(index), "h3"))
            text = QVBoxLayout()
            text.setSpacing(2)
            text.addWidget(label(step.title, wrap=True))
            text.addWidget(label(step.message or step.detail, "faint", wrap=True))
            line.addLayout(text, 1)
            line.addWidget(Pill(STATUS_TEXT.get(step.status, step.status), STATUS_LEVEL.get(step.status, "unknown")))
            if step.status in ("pending", "failed", "manual"):
                go = button(tr("mission.run", "Run") if step.status != "failed" else tr("mission.retry", "Retry"), "play", "ghost")
                go.setEnabled(self._current is None)
                go.clicked.connect(lambda _=False, s=step: self.run_steps([s]))
                line.addWidget(go)
            self.steps_layout.addWidget(row)
        if hasattr(self, "run_all_btn"):
            pending = any(s.status in ("pending", "failed") for s in self.plan.steps)
            self.run_all_btn.setEnabled(self._current is None and pending)

    # --------------------------------------------------------- execution
    def run_all(self) -> None:
        if self.plan is not None:
            self.run_steps([s for s in self.plan.steps if s.status in ("pending", "failed")])

    def run_steps(self, steps: list[mission.Step]) -> None:
        if self._current is not None:
            return
        self._queue = list(steps)
        self._advance()

    def _advance(self) -> None:
        self._current = None
        while self._queue:
            step = self._queue.pop(0)
            if step.approval and not self._approve(step):
                step.status, step.message = "skipped", tr("mission_page.skipped_declined",
                                                          "Skipped — you declined this step.")
                self._queue = []  # later steps usually depend on this one
                break
            self._current = step
            step.status, step.message = "running", ""
            self._render_steps()
            try:
                getattr(self, f"_step_{step.key}")(step)
            except Exception as exc:  # a broken step must not leave the page stuck in "running"
                self._finish(step, False, str(exc))
            return
        self._render_steps()

    def _approve(self, step: mission.Step) -> bool:
        answer = QMessageBox.question(self, tr("mission.allow_this_step", "Allow this step?"), step.approval or step.title,
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def _finish(self, step: mission.Step, ok: bool, message: str = "") -> None:
        if step is not self._current:
            return
        step.status = "done" if ok else "failed"
        step.message = message
        if not ok:
            self._queue = []
        self._handle = None
        self._advance()

    def _component_for(self, step: mission.Step) -> mission.Candidate | None:
        component = self.plan.component(step.role or "llm") if self.plan else None
        return component.candidate if component else None

    # each _step_<key> starts work and later calls _finish(step, ok, message)
    def _step_download(self, step: mission.Step) -> None:
        candidate = self._component_for(step)
        if candidate is None:
            self._finish(step, False, tr("mission_page.nothing_to_download", "Nothing to download."))
            return
        if self.ctx.registry.is_downloaded(candidate.model_id):
            self._finish(step, True, tr("mission_page.already_downloaded", "Already downloaded."))
            return
        rec = candidate.assessment.recommended
        include = None
        if rec is not None and rec.gguf_file:
            include = [rec.gguf_file, "*.json", "*.md", "tokenizer*"]
        self.ctx.downloads.start(candidate.model_id, summary=candidate.summary, include=include)
        step.message = tr("mission_page.downloading_progress_top_bar", "Downloading — progress is shown in the top bar.")
        self._render_steps()

    def _on_download_finished(self, repo_id: str, ok: bool) -> None:
        step = self._current
        if step is None or step.key != "download":
            return
        candidate = self._component_for(step)
        if candidate is None or candidate.model_id != repo_id:
            return
        job = self.ctx.downloads.job(repo_id)
        self._finish(step, ok, tr("mission_page.downloaded", "Downloaded.") if ok else tr(
            "mission_page.download_failed", "Download failed: {error}",
            error=getattr(job, 'error', '') or tr("mission_page.see_storage", "see Storage")))

    def _step_build(self, step: mission.Step) -> None:
        candidate = self._component_for(step)
        record = self.ctx.registry.get_model(candidate.model_id, source="hub") if candidate else None
        rec = candidate.assessment.recommended if candidate else None
        if record is None or rec is None:
            self._finish(step, False, tr("mission_page.download_model_first", "Download the model first."))
            return
        handle = self.ctx.runtime.request(Command.QUANTIZE, {**record.worker_payload(self.ctx.settings), "method": rec.precision})
        handle.status.connect(lambda p: self._progress(step, p.get("message", "")))
        handle.progress.connect(lambda p: self._progress(step, f"{p.get('stage', '')}: {p.get('message', '')}"))
        handle.finished.connect(lambda result: self._on_built(step, candidate, rec, result))
        handle.failed.connect(lambda p: self._finish(step, False, p.get(
            "message", tr("mission_page.conversion_failed", "Conversion failed."))))
        self._handle = handle

    def _on_built(self, step: mission.Step, candidate: mission.Candidate, rec: advisor.RunOption,
                  result: dict[str, Any]) -> None:
        summary = candidate.summary
        derived = ModelRecord(repo_id=result.get("derived_id") or f"local/{summary.name}-{rec.precision}",
                              pipeline_tag=summary.pipeline_tag, local_path=result.get("output_dir"),
                              precision=result.get("precision") or rec.precision, engine=result.get("engine"),
                              gguf_file=result.get("gguf_file"), source="quantized", base_model=summary.id,
                              size_bytes=result.get("size_bytes"), param_count=summary.param_count,
                              license=summary.license)
        self.ctx.registry.upsert_model(derived)
        self._finish(step, True, tr("mission_page.built", "Built {repo} ({size}).", repo=derived.repo_id,
                                    size=format_bytes(result.get('size_bytes'))))

    def _step_install(self, step: mission.Step) -> None:
        candidate = self._component_for(step)
        rec = candidate.assessment.recommended if candidate else None
        if rec is not None and rec.runtime == "llama.cpp":
            from noelle.app.ui.component_dialog import ensure_llama_cpp

            installed = {"ok": False}
            ready = ensure_llama_cpp(self, lambda: installed.update(ok=True), reason=rec.reason)
            ok = ready or installed["ok"]
            self._finish(step, ok, tr("mission_page.llama_cpp_installed", "llama.cpp tools are installed.") if ok
                         else tr("mission_page.install_them_retry", "Install them, then retry."))
            return
        QMessageBox.information(self, tr("mission.install_a_component", "Install a component"), (rec.reason if rec else None) or step.detail)
        step.status, step.message = "manual", tr("mission_page.install_package_retry",
                                                 "Install the package, restart the runtime, then retry.")
        self._current = None
        self._queue = []
        self._render_steps()

    def _step_knowledge(self, step: mission.Step) -> None:
        candidate = self._component_for(step)
        files, _ = QFileDialog.getOpenFileNames(self, tr("mission.documents_for_the_knowledge_base", "Documents for the knowledge base"), str(Path.home()),
                                                tr("mission_page.documents", "Documents")
                                                + " (*.pdf *.docx *.md *.txt *.html *.csv);;"
                                                + tr("mission_page.all_files", "All files") + " (*)")
        if not files:
            self._finish(step, False, tr("mission_page.no_documents_selected", "No documents selected."))
            return
        slug = re.sub(r"[^a-z0-9]+", "-", (self.plan.goal.text if self.plan else "mission").lower()).strip("-")[:40]
        collection = f"mission-{slug or 'docs'}"
        payload: dict[str, Any] = {"collection": collection, "files": files}
        if candidate is not None:
            payload["embedding_model"] = candidate.model_id
            record = self.ctx.registry.get_model(candidate.model_id)
            if record is not None and record.local_path:
                payload["embedding_local_path"] = record.local_path
        handle = self.ctx.runtime.request(Command.RAG_INGEST, payload)
        handle.progress.connect(lambda p: self._progress(step, tr(
            "mission_page.indexing_progress", "Indexing {file} {current}/{total}", file=p.get('file') or '',
            current=p.get('current', ''), total=p.get('total', ''))))
        handle.finished.connect(lambda r: self._finish(
            step, True,
            tr("mission_page.indexed_files", "Indexed {files} file(s) into '{collection}' "
               "({documents} document(s), {chunks} chunks).", files=len(files), collection=collection,
               documents=r.get('documents_added', 0), chunks=r.get('chunks_added', 0))))
        handle.failed.connect(lambda p: self._finish(step, False, p.get(
            "message", tr("mission_page.indexing_failed", "Indexing failed."))))
        self._handle = handle

    def _llm_record(self) -> tuple[ModelRecord | None, dict[str, Any] | None]:
        component = self.plan.component("llm") if self.plan else None
        candidate = component.candidate if component else None
        if candidate is None:
            return None, None
        rec = candidate.assessment.recommended
        local = {r.precision: r for r in self.ctx.registry.list_models()
                 if r.base_model == candidate.model_id and r.source == "quantized" and r.exists_on_disk()}
        if rec is not None and rec.precision in local:
            record = local[rec.precision]
            return record, record.worker_payload(self.ctx.settings)
        record = self.ctx.registry.get_model(candidate.model_id, source="hub")
        if record is None:
            return None, None
        payload = record.worker_payload(self.ctx.settings)
        if rec is not None and rec.status == advisor.READY and rec.precision not in ("auto",) and \
                rec.runtime == "transformers" and rec.quality != advisor.REFERENCE:
            payload["precision"] = rec.precision  # load-time quantization (bitsandbytes)
        return record, payload

    def _step_test(self, step: mission.Step) -> None:
        record, payload = self._llm_record()
        if record is None or payload is None or not self.plan or not self.plan.eval_dataset:
            self._finish(step, False, tr("mission_page.download_language_model_first",
                                         "Download the language model first."))
            return
        dataset = evaluation.load_dataset(f"builtin:{self.plan.eval_dataset}")
        params = {"max_new_tokens": 192, "temperature": 0.0}
        request = {"models": [payload], "cases": [c.to_dict() for c in dataset.cases], "params": params}
        handle = self.ctx.runtime.request(Command.RUN_EVAL, request)
        handle.progress.connect(lambda p: self._progress(step, tr("mission_page.case_progress", "Case {current}/{total}",
                                                                  current=p.get('current'), total=p.get('total'))))
        handle.finished.connect(lambda result: self._on_tested(step, result, dataset, params, [payload], [record]))
        handle.failed.connect(lambda p: self._finish(step, False, p.get(
            "message", tr("mission_page.evaluation_failed", "Evaluation failed."))))
        self._handle = handle

    def _on_tested(self, step: mission.Step, result: dict[str, Any], dataset: evaluation.EvalDataset,
                   params: dict[str, Any], models: list[dict[str, Any]], records: list[Any]) -> None:
        hardware = experiments.hardware_snapshot(self.ctx.hardware_profile(),
                                                 getattr(self.ctx.runtime, "last_heartbeat_payload", None))
        experiments.record_evaluation(self.ctx.registry, result, dataset=dataset.meta(), params=params,
                                      hardware=hardware, models=models, records=records, kind="mission",
                                      name=f"Mission · {dataset.title}")
        run = (result.get("models") or [{}])[0]
        summary = run.get("summary") or {}
        accuracy = summary.get("accuracy")
        speed = summary.get("tokens_per_second")
        head = (tr("mission_page.accuracy", "Accuracy {percent:.0f}%", percent=accuracy * 100) if accuracy is not None
                else tr("mission_page.status_done", "Done"))
        text = tr("mission_page.saved_in_evaluation_lab", "{result}{speed} · saved in the Evaluation Lab.",
                  result=head, speed=f" · {speed:.1f} tok/s" if speed else "")
        self._finish(step, run.get("status") == "finished", text)

    def _step_serve(self, step: mission.Step) -> None:
        record, _payload = self._llm_record()
        if record is None:
            self._finish(step, False, tr("mission_page.download_language_model_first",
                                         "Download the language model first."))
            return
        alias = None if step.alias else re.search(r"'([^']+)'", step.title)
        name = step.alias or (alias.group(1) if alias else "noelle-chat")
        aliases = dict(self.ctx.settings.get("server.aliases") or {})
        aliases[name] = record.api_name
        self.ctx.settings.set("server.aliases", aliases)
        if self.ctx.server.state not in ("running", "starting"):
            self.ctx.server.start()
        self._finish(step, True, tr("mission_page.alias_served", "'{name}' → {model} on {url}.", name=name,
                                    model=record.api_name,
                                    url=self.ctx.server.base_url or tr("mission_page.the_local_api", "the local API")))

    def _progress(self, step: mission.Step, message: str) -> None:
        if step is self._current and message.strip(": "):
            step.message = message.strip(": ")[:200]
            self._render_steps()

    # ------------------------------------------------------------ export
    def _export(self) -> None:
        if self.plan is None:
            return
        folder = paths.exports_dir()
        folder.mkdir(parents=True, exist_ok=True)
        default = folder / f"mission-{time.strftime('%Y%m%d-%H%M')}.md"
        path, _ = QFileDialog.getSaveFileName(self, tr("mission.export_mission_plan", "Export mission plan"), str(default), "Markdown (*.md)")
        if path:
            Path(path).write_text(self.plan.to_markdown(), encoding="utf-8")
            self.ctx.toast(tr("mission.saved_name", "Saved {name}", name=Path(path).name), "success")

    def shutdown(self) -> None:
        if self._handle is not None:
            self._handle.cancel()
        self._queue = []
