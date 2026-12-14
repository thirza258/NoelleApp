"""STT Robustness Lab tab (PRD §5.2): clips or the adversarial suite, noise conditions, WER/CER/RTF table."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle.app.ui.widgets.common import Banner, Panel, button, label
from noelle.app.ui.widgets.labs_common import (
    BackendPicker,
    ExportBar,
    LabRunPanel,
    ProviderLookup,
    fill_table,
    fmt_rtf,
    local_backends,
    log,
    make_table,
    setup_scroll,
    unique_targets,
)

CATEGORIES = (("numbers", tr("labs_stt.category_numeric_sequences", "Numeric sequences")),
              ("jargon", tr("labs_stt.category_technical_jargon", "Technical jargon")),
              ("code_switching", tr("labs_stt.category_code_switching", "Indonesian–English code-switching")))
LANGUAGES = ((tr("labs_common.language_indonesian", "Indonesian"), "id"),
             (tr("labs_common.language_english", "English"), "en"))
RESULT_HEADERS = [tr("labs_stt.header_backend", "Backend"), tr("labs_stt.header_condition", "Condition"),
                  tr("labs_stt.header_clips", "Clips"), "WER", "CER", tr("labs_stt.header_corpus_wer", "Corpus WER"),
                  tr("labs_stt.header_latency_p50", "Latency p50"), "RTF", tr("labs_stt.header_cost", "Cost"),
                  tr("labs_stt.header_errors", "Errors")]
CLIP_HEADERS = [tr("labs_stt.header_clip", "Clip"), tr("labs_stt.header_reference_transcript", "Reference transcript"),
                tr("labs_stt.header_audio", "Audio")]
NO_TTS_NOTE = tr("labs_stt.no_tts_note",
                 "Synthesizing audio for the suite needs a text-to-speech model on this device. Download one on "
                 "Discover (Audio & Speech), or record the sentences yourself: export them, fill in each row's "
                 "audio_path and load the file as a manifest.")


def parse_snr_levels(text: str) -> list[float]:
    """``"20, 10, 5"`` -> ``[20.0, 10.0, 5.0]`` (order kept, duplicates dropped)."""
    levels: list[float] = []
    for part in re.split(r"[,\s;]+", text.strip()):
        if not part:
            continue
        try:
            value = float(part.lower().removesuffix("db"))
        except ValueError:
            raise ValueError(tr("labs_stt.snr_levels_must_be_numbers", "SNR levels must be numbers in dB, got '{part}'",
                                part=part)) from None
        if value not in levels:
            levels.append(value)
    return levels


def run_stt_lab(samples: list[Any], conditions: list[Any], language: str, targets: list[Any],
                providers: dict[str, Any], allow_cloud: bool, *, progress: Any = None, cancel: Any = None) -> Any:
    """Background job: transcribe every clip under every condition with every target."""
    from noelle.evaluation.labs.stt_lab import STTRobustnessLab

    lab = STTRobustnessLab(conditions, seed=0, language=language, provider_lookup=providers.get)
    lab.samples = list(samples)
    return lab.run(targets, progress=progress, cancel=cancel, allow_cloud=allow_cloud)


def synthesize_suite(cases: list[dict[str, Any]], provider: Any, model_id: str, folder: Path, *,
                     progress: Any = None, cancel: Any = None) -> list[Any]:
    """Background job: speak every reference text with a local TTS model; returns the clips made so far."""
    from noelle.evaluation.labs.audio_ab_lab import audio_extension
    from noelle.evaluation.labs.common import LabCancelled, LabError, check_cancel, emit
    from noelle.evaluation.labs.stt_lab import STTSample
    from noelle.providers.base import Modality, NodeRequest

    folder.mkdir(parents=True, exist_ok=True)
    samples: list[Any] = []
    try:
        for index, case in enumerate(cases, start=1):
            check_cancel(cancel)
            response = provider.execute(NodeRequest(modality=Modality.TTS, prompt=case["text"], model=model_id,
                                                    language=case.get("language") or "id"))
            if response.is_error:
                raise LabError(tr("labs_stt.speech_synthesis_failed", "speech synthesis failed: {error}",
                                  error=response.error_message))
            audio = response.output if isinstance(response.output, bytes) else b""
            if not audio:
                raise LabError(tr("labs_stt.tts_model_returned_no_audio", "the text-to-speech model returned no audio"))
            path = folder / f"{case['id']}{audio_extension(audio)}"
            path.write_bytes(audio)
            samples.append(STTSample(str(case["id"]), str(case["text"]), audio_path=str(path)))
            emit(progress, stage="synthesize", done=index, total=len(cases))
    except LabCancelled:
        pass
    return samples


class STTLabTab(QWidget):
    def __init__(self, ctx: Any, providers: ProviderLookup, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.providers = providers
        self.samples: list[Any] = []  # STTSample with audio
        self.clip_source = ""
        self.suite: list[dict[str, Any]] = []  # generated reference texts (no audio yet)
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
        side.addWidget(label(tr("labs_stt.eyebrow_clips", "CLIPS"), "eyebrow"))
        side.addWidget(label(tr("labs_stt.audio_with_reference_transcripts",
                                "Audio with reference transcripts: a folder of name.wav + name.txt pairs, or a JSONL/CSV "
                                "manifest with audio_path and text columns."), "faint", wrap=True))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.folder_btn = button(tr("labs_stt.load_folder", "Load folder…"), "folder", "ghost")
        self.folder_btn.clicked.connect(self._choose_folder)
        self.manifest_btn = button(tr("labs_stt.load_manifest", "Load manifest…"), "file", "ghost")
        self.manifest_btn.clicked.connect(self._choose_manifest)
        row.addWidget(self.folder_btn)
        row.addWidget(self.manifest_btn)
        side.addLayout(row)
        self.clips_info = label(tr("labs_stt.no_clips_loaded", "No clips loaded."), "faint", wrap=True)
        side.addWidget(self.clips_info)

        side.addWidget(label(tr("labs_stt.adversarial_suite", "ADVERSARIAL SUITE"), "eyebrow"))
        self.category_checks: dict[str, QCheckBox] = {}
        for key, text in CATEGORIES:
            check = QCheckBox(text)
            check.setChecked(True)
            self.category_checks[key] = check
            side.addWidget(check)
        suite_form = QFormLayout()
        suite_form.setVerticalSpacing(6)
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 500)
        self.count_spin.setValue(12)
        suite_form.addRow(tr("labs_stt.sentences", "Sentences"), self.count_spin)
        self.suite_language = QComboBox()
        for text, code in LANGUAGES:
            self.suite_language.addItem(text, code)
        suite_form.addRow(tr("labs_stt.language", "Language"), self.suite_language)
        side.addLayout(suite_form)
        suite_row = QHBoxLayout()
        suite_row.setSpacing(6)
        self.generate_btn = button(tr("labs_stt.generate_texts", "Generate texts"), "sparkles")
        self.generate_btn.clicked.connect(self.generate_suite)
        self.export_suite_btn = button(tr("labs_stt.export_texts", "Export texts…"), "download", "ghost",
                                       tooltip=tr("labs_stt.save_the_texts_as_a", "Save the texts as a JSONL manifest to record them yourself"))
        self.export_suite_btn.clicked.connect(self._export_suite)
        self.export_suite_btn.setEnabled(False)
        suite_row.addWidget(self.generate_btn)
        suite_row.addWidget(self.export_suite_btn)
        side.addLayout(suite_row)
        self.suite_info = label("", "faint", wrap=True)
        side.addWidget(self.suite_info)
        synth_row = QHBoxLayout()
        synth_row.setSpacing(6)
        self.tts_combo = QComboBox()
        self.tts_combo.setToolTip(tr("labs_stt.text_to_speech_model_on", "Text-to-speech model on this device used to speak the suite"))
        self.synth_btn = button(tr("labs_stt.synthesize_audio", "Synthesize audio"), "volume")
        self.synth_btn.clicked.connect(self.synthesize)
        synth_row.addWidget(self.tts_combo, 1)
        synth_row.addWidget(self.synth_btn)
        self.synth_host = QWidget()
        self.synth_host.setLayout(synth_row)
        synth_row.setContentsMargins(0, 0, 0, 0)
        side.addWidget(self.synth_host)
        self.no_tts = Banner("info", NO_TTS_NOTE)
        side.addWidget(self.no_tts)

        side.addWidget(label(tr("labs_stt.eyebrow_conditions", "CONDITIONS"), "eyebrow"))
        cond_form = QFormLayout()
        cond_form.setVerticalSpacing(6)
        self.snr_edit = QLineEdit("20, 10, 5")
        self.snr_edit.setToolTip(tr("labs_stt.signal_to_noise_ratios_in", "Signal-to-noise ratios in dB, separated by commas. Lower is noisier."))
        cond_form.addRow(tr("labs_stt.snr_levels_db", "SNR levels (dB)"), self.snr_edit)
        self.language = QComboBox()
        for text, code in LANGUAGES:
            self.language.addItem(text, code)
        cond_form.addRow(tr("labs_stt.spoken_language", "Spoken language"), self.language)
        side.addLayout(cond_form)
        self.white_check = QCheckBox(tr("labs_stt.white_noise", "White noise"))
        self.white_check.setChecked(True)
        self.babble_check = QCheckBox(tr("labs_stt.babble_overlapping_talkers", "Babble (overlapping talkers)"))
        self.babble_check.setChecked(True)
        side.addWidget(self.white_check)
        side.addWidget(self.babble_check)
        side.addWidget(label(tr("labs_stt.the_clean_recording_is_always", "The clean recording is always included as the baseline."), "faint", wrap=True))

        side.addWidget(label(tr("labs_common.eyebrow_backends", "BACKENDS"), "eyebrow"))
        self.picker = BackendPicker(ctx, "stt", tr("labs_stt.data_audio_clips", "the audio clips"),
                                    hint=tr("labs_stt.download_a_speech_recognition_model",
                                            "Download a speech recognition model (for example Whisper) on Discover."))
        self.picker.changed.connect(self._update_run_state)
        side.addWidget(self.picker)
        self.run_panel = LabRunPanel(tr("labs_stt.run_robustness_test", "Run robustness test"))
        self.run_panel.run_btn.clicked.connect(self.run)
        self.run_panel.finished.connect(self._update_run_state)
        self.run_panel.inputs = [self.folder_btn, self.manifest_btn, self.generate_btn, self.export_suite_btn,
                                 self.synth_host, self.snr_edit, self.language, self.white_check, self.babble_check,
                                 self.picker]
        side.addWidget(self.run_panel)
        side.addStretch(1)
        splitter.addWidget(setup_scroll(setup))

        results = QWidget()
        res = QVBoxLayout(results)
        res.setContentsMargins(4, 0, 0, 0)
        res.setSpacing(8)
        head = QHBoxLayout()
        self.result_title = label(tr("labs_stt.no_results_yet", "No results yet"), "h3")
        head.addWidget(self.result_title, 1)
        self.export_bar = ExportBar("stt-lab", self.run_panel.show_error)
        head.addWidget(self.export_bar)
        res.addLayout(head)
        self.result_meta = label("", "faint", wrap=True)
        res.addWidget(self.result_meta)
        self.table = make_table(RESULT_HEADERS, 0)
        res.addWidget(self.table, 3)
        res.addWidget(label(tr("labs_stt.eyebrow_clips", "CLIPS"), "eyebrow"))
        self.clips_table = make_table(CLIP_HEADERS, 1)
        res.addWidget(self.clips_table, 2)
        splitter.addWidget(results)
        splitter.setStretchFactor(1, 1)
        self._refresh_tts()
        self._update_run_state()

    # ------------------------------------------------------------- lifecycle
    def on_activated(self) -> None:
        if not self.run_panel.running:
            self.picker.refresh()
            self._refresh_tts()

    def shutdown(self) -> None:
        self.run_panel.shutdown()

    def _refresh_tts(self) -> None:
        current = self.tts_combo.currentData()
        self.tts_combo.clear()
        for backend in local_backends(self.ctx, "tts"):
            self.tts_combo.addItem(backend.label, backend.model_id)
        if current is not None and self.tts_combo.findData(current) >= 0:
            self.tts_combo.setCurrentIndex(self.tts_combo.findData(current))
        has_tts = self.tts_combo.count() > 0
        self.synth_host.setVisible(has_tts)
        self.no_tts.setVisible(not has_tts)
        self._update_run_state()

    # ----------------------------------------------------------------- clips
    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, tr("labs_stt.folder_of_audio_clips_and", "Folder of audio clips and transcripts"), str(Path.home()))
        if path:
            self.load_clips(path)

    def _choose_manifest(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("labs_stt.load_stt_manifest", "Load STT manifest"), str(Path.home()),
                                              tr("labs_stt.manifest_file_filter", "Manifests (*.jsonl *.csv);;All files (*)"))
        if path:
            self.load_clips(path)

    def load_clips(self, path: str) -> bool:
        from noelle.evaluation.labs.common import LabInputError
        from noelle.evaluation.labs.stt_lab import STTRobustnessLab

        probe = STTRobustnessLab()
        source = Path(path)
        try:
            count = probe.load_folder(source) if source.is_dir() else probe.load_manifest(source)
        except LabInputError as exc:
            self.run_panel.show_error(str(exc))
            return False
        self.run_panel.error.clear()
        self.set_samples(probe.samples, source.name)
        log.info("labs: %d STT clip(s) loaded", count)
        return True

    def set_samples(self, samples: list[Any], source: str) -> None:
        self.samples = list(samples)
        self.clip_source = source
        self.clips_info.setText(tr("labs_stt.len_clip_s_ready_source", "{len} clip(s) ready · {source}", len=len(self.samples), source=source) if self.samples else tr("labs_stt.no_clips_loaded", "No clips loaded."))
        fill_table(self.clips_table, CLIP_HEADERS,
                   [[s.sample_id, s.reference,
                     Path(s.audio_path).name if s.audio_path else tr("labs_stt.audio_in_memory", "in memory")]
                    for s in self.samples], left_columns=3)
        self._update_run_state()

    # ----------------------------------------------------------------- suite
    def generate_suite(self) -> None:
        from noelle.evaluation.generators.stt_generator import generate_stt_suite

        categories = [key for key, check in self.category_checks.items() if check.isChecked()]
        if not categories:
            self.run_panel.show_error(tr("labs_stt.choose_at_least_one_suite_category", "Choose at least one suite category."))
            return
        language = self.suite_language.currentData() or "id"
        cases = generate_stt_suite(categories, count=self.count_spin.value(), language=language)
        self.suite = [case.to_dict() for case in cases]
        self.run_panel.error.clear()
        self.export_suite_btn.setEnabled(bool(self.suite))
        index = self.language.findData(language)
        if index >= 0:
            self.language.setCurrentIndex(index)
        not_recorded = tr("labs_stt.audio_not_recorded_yet", "not recorded yet")
        fill_table(self.clips_table, CLIP_HEADERS, [[c["id"], c["text"], not_recorded] for c in self.suite],
                   left_columns=3)
        if self.tts_combo.count():
            self.suite_info.setText(tr("labs_stt.len_reference_text_s_synthesize", "{len} reference text(s). Synthesize audio to test with them.", len=len(self.suite)))
        else:
            self.suite_info.setText(tr("labs_stt.len_reference_text_s_they", "{len} reference text(s). They need audio before they can be tested: see below.", len=len(self.suite)))
        self._update_run_state()

    def _export_suite(self) -> None:
        if not self.suite:
            return
        from noelle.evaluation.labs.common import labs_dir

        default = labs_dir() / f"stt-suite-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        path, _ = QFileDialog.getSaveFileName(self, tr("labs_stt.export_suite_texts", "Export suite texts"), str(default), "JSON Lines (*.jsonl)")
        if path:
            self.export_suite(path)

    def export_suite(self, path: str) -> Path | None:
        target = Path(path)
        try:
            from noelle.storage import atomic

            atomic.atomic_write_text(target, "".join(json.dumps(case, ensure_ascii=False) + "\n"
                                                     for case in self.suite))
        except OSError as exc:
            self.run_panel.show_error(tr("labs_stt.could_not_save_the_suite", "Could not save the suite: {error}", error=exc))
            return None
        return target

    def synthesize(self) -> bool:
        if self.run_panel.running or not self.suite or not self.tts_combo.count():
            if not self.suite:
                self.run_panel.show_error(tr("labs_stt.generate_the_suite_texts_first", "Generate the suite texts first."))
            return False
        from noelle.evaluation.labs.common import labs_dir

        model_id = self.tts_combo.currentData()
        provider = self.providers.resolve(["local"]).get("local")
        folder = labs_dir() / "stt_suites" / time.strftime("%Y%m%d-%H%M%S")
        log.info("labs: synthesizing %d STT suite clip(s) on this device", len(self.suite))
        self.run_panel.start("STT suite synthesis", synthesize_suite, list(self.suite), provider, model_id, folder,
                             on_result=self._synthesized,
                             status=tr("labs_stt.synthesizing_the_suite", "Synthesizing the suite…"))
        return True

    def _synthesized(self, samples: list[Any]) -> None:
        if samples:
            self.set_samples(samples, tr("labs_stt.source_synthesized_suite", "synthesized adversarial suite"))
        if len(samples) < len(self.suite):
            self.suite_info.setText(tr("labs_stt.len_of_len_2_clip", "{len} of {len_2} clip(s) synthesized.", len=len(samples), len_2=len(self.suite)))

    # ------------------------------------------------------------------- run
    def _update_run_state(self) -> None:
        ready = bool(self.samples) and bool(self.picker.selected())
        self.run_panel.run_btn.setEnabled(ready and not self.run_panel.running)

    def conditions(self) -> list[Any]:
        from noelle.evaluation.labs.stt_lab import default_conditions

        kinds = [kind for kind, check in (("white", self.white_check), ("babble", self.babble_check))
                 if check.isChecked()]
        levels = parse_snr_levels(self.snr_edit.text())
        if kinds and not levels:
            raise ValueError(tr("labs_stt.enter_at_least_one_snr_level", "Enter at least one SNR level, for example 20, 10, 5"))
        return default_conditions(levels, kinds)

    def run(self) -> bool:
        if self.run_panel.running or not self.samples:
            return False
        backends = self.picker.selected()
        if not backends:
            self.run_panel.show_error(tr("labs_stt.choose_at_least_one_stt_backend",
                                         "Choose at least one speech recognition backend."))
            return False
        try:
            conditions = self.conditions()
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
        log.info("labs: STT run started: %d backend(s) (%d cloud), %d clip(s), %d condition(s)", len(backends),
                 sum(1 for b in backends if not b.is_local), len(self.samples), len(conditions))
        self.run_panel.start("STT lab", run_stt_lab, list(self.samples), conditions,
                             self.language.currentData() or "id", unique_targets(backends), providers, allow_cloud,
                             on_result=self.show_report,
                             status=tr("labs_stt.transcribing_clips_conditions",
                                       "Transcribing {clips} clip(s) × {conditions} condition(s)…",
                                       clips=len(self.samples), conditions=len(conditions)))
        return True

    def show_report(self, report: Any) -> None:
        from noelle.evaluation import stats
        from noelle.evaluation.labs.stt_lab import condition_label

        self.report = report
        rows = [[row["model"], condition_label(row["condition"]), row["clips"], stats.fmt_pct(row["wer"]), stats.fmt_pct(row["cer"]),
                 stats.fmt_pct(row["corpus_wer"]), stats.fmt_ms(row["latency_ms_p50"]), fmt_rtf(row["rtf"]),
                 stats.fmt_cost_display(row["cost_usd"], row["cost_known"]), row["errors"]] for row in report.rows()]
        fill_table(self.table, RESULT_HEADERS, rows, left_columns=2, error_column=len(RESULT_HEADERS) - 1)
        errors = sorted({c.error for c in report.cases if c.error})
        for r, row in enumerate(report.rows()):
            if row["errors"]:
                first = next((c.error for c in report.cases if c.model == row["model"]
                              and c.condition == row["condition"] and c.error), "")
                item = self.table.item(r, len(RESULT_HEADERS) - 1)
                if item is not None:
                    item.setToolTip(first)
        self.result_title.setText(tr("labs_stt.results_stt_robustness", "Results · STT robustness"))
        meta = tr("labs_stt.result_meta", "{clips} clip(s) · conditions: {conditions}",
                  clips=report.samples, conditions=', '.join(condition_label(c) for c in report.conditions))
        if report.cancelled:
            meta += " · " + tr("labs_common.cancelled_partial_results", "cancelled: partial results")
        if errors:
            meta += " · " + tr("labs_stt.distinct_errors_hover", "{count} distinct error(s), hover the Errors column",
                               count=len(errors))
        self.result_meta.setText(meta)
        self.export_bar.set_report(report)
