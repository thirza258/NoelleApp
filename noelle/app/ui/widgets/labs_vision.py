"""Vision Extraction Lab tab (PRD §5.4): images with ground-truth JSON, field schema, accuracy table."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle.app.ui.widgets.common import Panel, button, label
from noelle.app.ui.widgets.labs_common import (
    BackendPicker,
    ExportBar,
    LabRunPanel,
    ProviderLookup,
    fill_table,
    log,
    make_table,
    setup_scroll,
    unique_targets,
)

RESULT_HEADERS = [tr("labs_vision.header_backend", "Backend"), tr("labs_vision.header_cases", "Cases"),
                  tr("labs_vision.header_field_accuracy_exact", "Field accuracy (exact)"),
                  tr("labs_vision.header_field_accuracy_fuzzy", "Field accuracy (fuzzy)"),
                  tr("labs_vision.header_numeric_fidelity", "Numeric fidelity"),
                  tr("labs_vision.header_missing_fields", "Missing fields"),
                  tr("labs_vision.header_extra_fields", "Extra fields"), tr("labs_vision.header_valid_json", "Valid JSON"),
                  tr("labs_vision.header_latency_p50", "Latency p50"), tr("labs_vision.header_latency_p95", "Latency p95"),
                  tr("labs_vision.header_cost", "Cost"), tr("labs_vision.header_errors", "Errors")]
FIELD_HEADERS = [tr("labs_vision.header_backend", "Backend"), tr("labs_vision.header_case", "Case"),
                 tr("labs_vision.header_field", "Field"), tr("labs_vision.header_expected", "Expected"),
                 tr("labs_vision.header_extracted", "Extracted"), tr("labs_vision.header_exact", "Exact"),
                 tr("labs_vision.header_fuzzy", "Fuzzy")]


def run_vision_lab(cases: list[Any], schema: list[Any], fuzzy_threshold: float, targets: list[Any],
                   providers: dict[str, Any], allow_cloud: bool, *, progress: Any = None, cancel: Any = None) -> Any:
    """Background job: every target reads every image; answers are scored field by field."""
    from noelle.evaluation.labs.vision_lab import VisionExtractionLab

    lab = VisionExtractionLab(schema, fuzzy_threshold=fuzzy_threshold, provider_lookup=providers.get)
    lab.cases = list(cases)
    return lab.run(targets, progress=progress, cancel=cancel, allow_cloud=allow_cloud)


class VisionLabTab(QWidget):
    def __init__(self, ctx: Any, providers: ProviderLookup, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.providers = providers
        self.cases: list[Any] = []
        self.report: Any = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 10, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)

        setup = Panel()
        side = QVBoxLayout(setup)
        side.setContentsMargins(16, 14, 16, 14)
        side.setSpacing(9)
        side.addWidget(label(tr("labs_vision.eyebrow_images", "IMAGES"), "eyebrow"))
        side.addWidget(label(tr("labs_vision.a_folder_of_images",
                                "A folder of images, each with a name.json ground truth next to it, or a JSONL manifest "
                                "with image and ground_truth per line."), "faint", wrap=True))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.folder_btn = button(tr("labs_vision.load_folder", "Load folder…"), "folder", "ghost")
        self.folder_btn.clicked.connect(self._choose_folder)
        self.manifest_btn = button(tr("labs_vision.load_manifest", "Load manifest…"), "file", "ghost")
        self.manifest_btn.clicked.connect(self._choose_manifest)
        row.addWidget(self.folder_btn)
        row.addWidget(self.manifest_btn)
        side.addLayout(row)
        self.cases_info = label(tr("labs_vision.no_images_loaded", "No images loaded."), "faint", wrap=True)
        side.addWidget(self.cases_info)

        side.addWidget(label(tr("labs_vision.field_schema", "FIELD SCHEMA"), "eyebrow"))
        self.schema_edit = QPlainTextEdit()
        self.schema_edit.setPlaceholderText(tr("labs_vision.optional_field_names_separated_by", "Optional. Field names separated by commas (invoice_number, date, total) "
                                            "or a JSON schema. Empty: the ground-truth keys are used."))
        self.schema_edit.setMaximumHeight(110)
        side.addWidget(self.schema_edit)
        form = QFormLayout()
        form.setVerticalSpacing(6)
        self.fuzzy_spin = QDoubleSpinBox()
        self.fuzzy_spin.setRange(0.5, 1.0)
        self.fuzzy_spin.setSingleStep(0.05)
        self.fuzzy_spin.setDecimals(2)
        self.fuzzy_spin.setValue(0.85)
        self.fuzzy_spin.setToolTip(tr("labs_vision.text_fields_count_as_a", "Text fields count as a fuzzy match when their similarity reaches this value."))
        form.addRow(tr("labs_vision.fuzzy_threshold", "Fuzzy threshold"), self.fuzzy_spin)
        side.addLayout(form)

        side.addWidget(label(tr("labs_common.eyebrow_backends", "BACKENDS"), "eyebrow"))
        self.picker = BackendPicker(ctx, "vision", tr("labs_vision.data_images_and_schema", "the images and the field schema"),
                                    hint=tr("labs_vision.download_a_vision_language_model",
                                            "Download a vision-language model on Discover (Vision & Multimodal), or add "
                                            "a cloud provider's API key in Settings."))
        self.picker.changed.connect(self._update_run_state)
        side.addWidget(self.picker)
        self.run_panel = LabRunPanel(tr("labs_vision.run_extraction", "Run extraction"))
        self.run_panel.run_btn.clicked.connect(self.run)
        self.run_panel.finished.connect(self._update_run_state)
        self.run_panel.inputs = [self.folder_btn, self.manifest_btn, self.schema_edit, self.fuzzy_spin, self.picker]
        side.addWidget(self.run_panel)
        side.addStretch(1)
        splitter.addWidget(setup_scroll(setup))

        results = QWidget()
        res = QVBoxLayout(results)
        res.setContentsMargins(4, 0, 0, 0)
        res.setSpacing(8)
        head = QHBoxLayout()
        self.result_title = label(tr("labs_vision.no_results_yet", "No results yet"), "h3")
        head.addWidget(self.result_title, 1)
        self.export_bar = ExportBar("vision-lab", self.run_panel.show_error)
        head.addWidget(self.export_bar)
        res.addLayout(head)
        self.result_meta = label("", "faint", wrap=True)
        res.addWidget(self.result_meta)
        self.table = make_table(RESULT_HEADERS, 0)
        res.addWidget(self.table, 2)
        res.addWidget(label(tr("labs_vision.eyebrow_fields", "FIELDS"), "eyebrow"))
        self.fields = make_table(FIELD_HEADERS, 4)
        res.addWidget(self.fields, 3)
        splitter.addWidget(results)
        splitter.setStretchFactor(1, 1)
        self._update_run_state()

    # ------------------------------------------------------------- lifecycle
    def on_activated(self) -> None:
        if not self.run_panel.running:
            self.picker.refresh()

    def shutdown(self) -> None:
        self.run_panel.shutdown()

    # ----------------------------------------------------------------- cases
    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, tr("labs_vision.folder_of_images_and_ground", "Folder of images and ground-truth JSON"), str(Path.home()))
        if path:
            self.load_cases(path)

    def _choose_manifest(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("labs_vision.load_vision_manifest", "Load vision manifest"), str(Path.home()),
                                              tr("labs_vision.manifest_file_filter", "JSON Lines (*.jsonl);;All files (*)"))
        if path:
            self.load_cases(path)

    def load_cases(self, path: str) -> bool:
        from noelle.evaluation.labs.common import LabInputError
        from noelle.evaluation.labs.vision_lab import VisionExtractionLab

        probe = VisionExtractionLab()
        try:
            count = probe.load_cases(path)
        except LabInputError as exc:
            self.run_panel.show_error(str(exc))
            return False
        self.run_panel.error.clear()
        self.cases = probe.cases
        fields = sorted({key for case in self.cases for key in case.ground_truth})
        self.cases_info.setText(tr("labs_vision.cases_info", "{count} image(s) · {name} · ground-truth fields: {fields}",
                                   count=count, name=Path(path).name, fields=', '.join(fields[:8]))
                                + (" …" if len(fields) > 8 else ""))
        log.info("labs: %d vision case(s) loaded", count)
        self._update_run_state()
        return True

    def schema(self) -> list[Any]:
        from noelle.evaluation.labs.vision_lab import parse_schema

        try:
            return parse_schema(self.schema_edit.toPlainText())
        except ValueError as exc:  # invalid JSON (LabInputError is a ValueError too)
            raise ValueError(tr("labs_vision.field_schema_not_valid", "The field schema is not valid: {error}",
                                error=exc)) from exc

    # ------------------------------------------------------------------- run
    def _update_run_state(self) -> None:
        ready = bool(self.cases) and bool(self.picker.selected())
        self.run_panel.run_btn.setEnabled(ready and not self.run_panel.running)

    def run(self) -> bool:
        if self.run_panel.running or not self.cases:
            return False
        backends = self.picker.selected()
        if not backends:
            self.run_panel.show_error(tr("labs_vision.choose_at_least_one_vision_backend", "Choose at least one vision backend."))
            return False
        try:
            schema = self.schema()
        except ValueError as exc:
            self.run_panel.show_error(str(exc))
            return False
        allow_cloud = self.picker.cloud_allowed()
        if any(not b.is_local for b in backends) and not allow_cloud:
            self.picker.refresh()
            self.run_panel.show_error(tr("labs_common.cloud_backends_not_allowed", "Cloud backends are not allowed right now."),
                                      tr("labs_common.tick_allow_cloud_or_choose_local",
                                         "Tick \"Allow cloud backends\" (and turn off local-only mode) or choose "
                                         "local backends only."))
            return False
        providers = self.providers.resolve(b.provider_id for b in backends)
        log.info("labs: vision run started: %d backend(s) (%d cloud), %d image(s), %d schema field(s)", len(backends),
                 sum(1 for b in backends if not b.is_local), len(self.cases), len(schema))
        self.run_panel.start("vision lab", run_vision_lab, list(self.cases), schema, self.fuzzy_spin.value(),
                             unique_targets(backends), providers, allow_cloud, on_result=self.show_report,
                             status=tr("labs_vision.reading_images_per_backend", "Reading {count} image(s) per backend…",
                                       count=len(self.cases)))
        return True

    def show_report(self, report: Any) -> None:
        from noelle.evaluation import stats

        self.report = report
        rows = [[row["model"], row["cases"], stats.fmt_pct(row["field_accuracy"]), stats.fmt_pct(row["fuzzy_accuracy"]),
                 stats.fmt_pct(row["numeric_fidelity"]), row["missing"], row["extra"], stats.fmt_pct(row["json_rate"]),
                 stats.fmt_ms(row["latency_ms_p50"]), stats.fmt_ms(row["latency_ms_p95"]),
                 stats.fmt_cost_display(row["cost_usd"], row["cost_known"]), row["errors"]] for row in report.rows()]
        fill_table(self.table, RESULT_HEADERS, rows, left_columns=1, error_column=len(RESULT_HEADERS) - 1)
        field_rows = []
        for case in report.cases:
            comparison = case.comparison
            if case.error:
                field_rows.append([case.model, case.case_id, "—", "—",
                                   tr("labs_vision.cell_error", "error: {error}", error=case.error), "—", "—"])
            if comparison is None:
                continue
            yes, no = tr("labs_vision.cell_yes", "yes"), tr("labs_vision.cell_no", "no")
            for field in comparison.fields:
                status = (tr("labs_vision.cell_extra", "extra") if field.get("extra")
                          else (tr("labs_vision.cell_missing", "missing") if field.get("missing") else ""))
                field_rows.append([case.model, case.case_id, field["field"], field.get("expected"),
                                   status or field.get("actual"), yes if field["exact"] else no,
                                   yes if field["fuzzy"] else no])
        fill_table(self.fields, FIELD_HEADERS, field_rows, left_columns=len(FIELD_HEADERS))
        self.result_title.setText(tr("labs_vision.results_vision_extraction", "Results · vision extraction"))
        meta = tr("labs_vision.result_meta", "{images} image(s) · {fields} schema field(s) · fuzzy threshold {threshold:g}",
                  images=len({c.case_id for c in report.cases}), fields=len(report.schema),
                  threshold=report.fuzzy_threshold)
        if report.cancelled:
            meta += " · " + tr("labs_common.cancelled_partial_results", "cancelled: partial results")
        self.result_meta.setText(meta)
        self.export_bar.set_report(report)
