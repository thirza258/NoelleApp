"""TTS A/B Lab tab (PRD §5.3): two systems, blind pairs, votes and 1-5 scores, objective clip metrics.

The listener only sees "A" and "B" (the order is shuffled per pair with a fresh random seed per
session). System names, per-clip metrics, the summary and the export stay hidden until every pair is
voted or the listener clicks "Finish and reveal": revealing a pair early would let the listener
recognise the systems by ear in the remaining pairs. Every vote is written to the session store
immediately.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QSpinBox,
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
    fmt_rtf,
    log,
    make_table,
    setup_scroll,
    unique_targets,
)

SENTENCE_CATEGORIES = ((tr("labs_tts.category_all", "All categories"), ""),
                       (tr("labs_tts.category_numbers", "Numbers and currency"), "numbers"),
                       (tr("labs_tts.category_technical", "Technical terms"), "technical"),
                       (tr("labs_tts.category_acronyms", "Acronyms"), "acronyms"),
                       (tr("labs_tts.category_names", "Names and honorifics"), "names"),
                       (tr("labs_tts.category_code_switching", "Code-switching"), "code_switching"),
                       (tr("labs_tts.category_phonetics", "Phonetics"), "phonetics"),
                       (tr("labs_tts.category_long_form", "Long-form"), "long_form"))
LANGUAGES = ((tr("labs_common.language_indonesian", "Indonesian"), "id"),
             (tr("labs_common.language_english", "English"), "en"))
SUMMARY_HEADERS = [tr("labs_tts.header_system", "System"), tr("labs_tts.header_wins", "Wins"),
                   tr("labs_tts.header_losses", "Losses"), tr("labs_tts.header_ties", "Ties"),
                   tr("labs_tts.header_win_rate", "Win rate"), tr("labs_tts.header_mean_score", "Mean score"),
                   tr("labs_tts.header_mean_latency", "Mean latency"), tr("labs_tts.header_mean_rtf", "Mean RTF"),
                   tr("labs_tts.header_cost", "Cost"), tr("labs_tts.header_errors", "Errors")]
METRIC_ROWS = [tr("labs_tts.header_system", "System"), tr("labs_tts.metric_generation_latency", "Generation latency"),
               tr("labs_tts.metric_real_time_factor", "Real-time factor"), tr("labs_tts.metric_audio_length", "Audio length"),
               tr("labs_tts.metric_output_sample_rate", "Output sample rate"),
               tr("labs_tts.metric_spectral_bandwidth", "Spectral bandwidth"),
               tr("labs_tts.metric_spectral_centroid", "Spectral centroid"), tr("labs_tts.header_cost", "Cost"),
               tr("labs_tts.metric_error", "Error")]
BLIND_NOTE = tr("labs_tts.blind_note",
                "System names, clip metrics and results appear once every pair is voted (or when you click "
                "Finish and reveal), so they cannot influence your choices.")


def create_ab_session(texts: list[str], system_x: Any, system_y: Any, providers: dict[str, Any], allow_cloud: bool,
                      seed: int, *, progress: Any = None, cancel: Any = None) -> Any:
    """Background job: synthesize every sentence with both systems and save the session (JSON + audio)."""
    from noelle.evaluation.labs.audio_ab_lab import AudioABLab

    lab = AudioABLab(provider_lookup=providers.get)
    session = lab.create_session(texts, system_x, system_y, seed=seed, progress=progress, cancel=cancel,
                                 allow_cloud=allow_cloud)
    if session.trials:
        session.save()
    return session


def _hz(value: Any) -> str:
    return "—" if value is None else f"{float(value):,.0f} Hz"


def clip_metrics(candidate: Any, system_label: str) -> list[str]:
    """One column of the per-clip metrics table (rows: ``METRIC_ROWS``)."""
    from noelle.evaluation import stats

    acoustics = candidate.acoustics or {}
    length = candidate.audio_duration_s or acoustics.get("duration_s")
    return [system_label, stats.fmt_ms(candidate.latency_ms) if not candidate.error else "—",
            fmt_rtf(candidate.real_time_factor or None), "—" if not length else f"{float(length):.2f} s",
            _hz(acoustics.get("sample_rate")), _hz(acoustics.get("bandwidth_hz")), _hz(acoustics.get("centroid_hz")),
            stats.fmt_cost_display(candidate.cost_usd, candidate.cost_known), candidate.error or "—"]


class TTSLabTab(QWidget):
    def __init__(self, ctx: Any, providers: ProviderLookup, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.providers = providers
        self.session: Any = None
        self.index = 0
        self.seed_override: int | None = None  # tests pin the blind order
        self._reveal_requested = False
        self._player: Any = None
        self._audio_out: Any = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 10, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)

        setup = Panel()
        side = QVBoxLayout(setup)
        side.setContentsMargins(16, 14, 16, 14)
        side.setSpacing(9)
        side.addWidget(label(tr("labs_tts.eyebrow_sentences", "SENTENCES"), "eyebrow"))
        form = QFormLayout()
        form.setVerticalSpacing(6)
        self.category = QComboBox()
        for text, key in SENTENCE_CATEGORIES:
            self.category.addItem(text, key)
        form.addRow(tr("labs_tts.category", "Category"), self.category)
        self.sentence_language = QComboBox()
        for text, code in LANGUAGES:
            self.sentence_language.addItem(text, code)
        form.addRow(tr("labs_tts.language", "Language"), self.sentence_language)
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 100)
        self.count_spin.setValue(8)
        form.addRow(tr("labs_tts.sentences", "Sentences"), self.count_spin)
        side.addLayout(form)
        self.fill_btn = button(tr("labs_tts.fill_with_difficult_sentences", "Fill with difficult sentences"), "sparkles")
        self.fill_btn.clicked.connect(self.fill_sentences)
        side.addWidget(self.fill_btn)
        self.sentences = QPlainTextEdit()
        self.sentences.setPlaceholderText(tr("labs_tts.one_sentence_per_line_paste", "One sentence per line. Paste your own, or fill with difficult ones."))
        self.sentences.setMinimumHeight(140)
        self.sentences.textChanged.connect(self._update_run_state)
        side.addWidget(self.sentences)

        side.addWidget(label(tr("labs_tts.eyebrow_systems", "SYSTEMS"), "eyebrow"))
        side.addWidget(label(tr("labs_tts.tick_exactly_two_text_to", "Tick exactly two text-to-speech backends."), "faint", wrap=True))
        self.picker = BackendPicker(ctx, "tts", tr("labs_tts.data_sentences", "the sentences"),
                                    hint=tr("labs_tts.download_tts_models_or_add_key",
                                            "Download text-to-speech models on Discover (Audio & Speech), or add a "
                                            "cloud provider's API key in Settings."))
        self.picker.changed.connect(self._update_run_state)
        side.addWidget(self.picker)
        self.run_panel = LabRunPanel(tr("labs_tts.generate_pairs", "Generate pairs"), "volume")
        self.run_panel.run_btn.clicked.connect(self.run)
        self.run_panel.finished.connect(self._update_run_state)
        self.run_panel.inputs = [self.fill_btn, self.sentences, self.picker, self.category, self.sentence_language,
                                 self.count_spin]
        side.addWidget(self.run_panel)
        side.addStretch(1)
        splitter.addWidget(setup_scroll(setup))

        results = QWidget()
        res = QVBoxLayout(results)
        res.setContentsMargins(4, 0, 0, 0)
        res.setSpacing(8)
        head = QHBoxLayout()
        self.result_title = label(tr("labs_tts.no_session_yet", "No session yet"), "h3")
        head.addWidget(self.result_title, 1)
        self.export_bar = ExportBar("tts-ab-lab", self.run_panel.show_error)
        head.addWidget(self.export_bar)
        res.addLayout(head)
        self.result_meta = label("", "faint", wrap=True, selectable=True)
        res.addWidget(self.result_meta)

        listen = Panel()
        box = QVBoxLayout(listen)
        box.setContentsMargins(16, 12, 16, 12)
        box.setSpacing(8)
        nav = QHBoxLayout()
        self.prev_btn = button("", "chevron-left", "ghost", tooltip=tr("labs_tts.previous_pair", "Previous pair"))
        self.prev_btn.clicked.connect(self._previous)
        self.trial_label = label(tr("labs_tts.pair_of", "Pair — of —"), "h3")
        self.next_btn = button("", "chevron-right", "ghost", tooltip=tr("labs_tts.next_pair", "Next pair"))
        self.next_btn.clicked.connect(self._next)
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.trial_label, 1)
        nav.addWidget(self.next_btn)
        box.addLayout(nav)
        self.sentence_label = label(tr("labs_tts.generate_pairs_to_start_listening", "Generate pairs to start listening."), "muted", wrap=True)
        box.addWidget(self.sentence_label)
        play_row = QHBoxLayout()
        play_row.setSpacing(8)
        self.play_a = button(tr("labs_tts.play_a", "Play A"), "play")
        self.play_a.clicked.connect(self._play_a)
        self.play_b = button(tr("labs_tts.play_b", "Play B"), "play")
        self.play_b.clicked.connect(self._play_b)
        self.score_a = self._score_combo(tr("labs_tts.score_tooltip_a", "Optional 1-5 score for clip A (5 = excellent)"))
        self.score_b = self._score_combo(tr("labs_tts.score_tooltip_b", "Optional 1-5 score for clip B (5 = excellent)"))
        play_row.addWidget(self.play_a)
        play_row.addWidget(label(tr("labs_tts.score", "Score"), "faint"))
        play_row.addWidget(self.score_a)
        play_row.addSpacing(16)
        play_row.addWidget(self.play_b)
        play_row.addWidget(label(tr("labs_tts.score", "Score"), "faint"))
        play_row.addWidget(self.score_b)
        play_row.addStretch(1)
        box.addLayout(play_row)
        vote_row = QHBoxLayout()
        vote_row.setSpacing(8)
        self.vote_a = button(tr("labs_tts.a_is_better", "A is better"), "check", "primary")
        self.vote_a.clicked.connect(self._vote_a)
        self.vote_same = button(tr("labs_tts.no_preference", "No preference"))
        self.vote_same.clicked.connect(self._vote_same)
        self.vote_b = button(tr("labs_tts.b_is_better", "B is better"), "check", "primary")
        self.vote_b.clicked.connect(self._vote_b)
        for widget in (self.vote_a, self.vote_same, self.vote_b):
            vote_row.addWidget(widget)
        vote_row.addStretch(1)
        self.reveal_btn = button(tr("labs_tts.finish_and_reveal", "Finish and reveal"), "eye", "ghost",
                                 tooltip=tr("labs_tts.stop_listening_and_show_the", "Stop listening and show the systems, metrics and results"))
        self.reveal_btn.clicked.connect(self.reveal)
        vote_row.addWidget(self.reveal_btn)
        box.addLayout(vote_row)
        self.vote_state = label(BLIND_NOTE, "faint", wrap=True)
        box.addWidget(self.vote_state)
        self.metrics = make_table([tr("labs_tts.header_metric", "Metric"), "A", "B"], None)
        self.metrics.setMinimumHeight(150)
        self.metrics.hide()
        box.addWidget(self.metrics, 1)
        box.addStretch(0)
        res.addWidget(listen, 3)
        res.addWidget(label(tr("labs_tts.eyebrow_summary", "SUMMARY"), "eyebrow"))
        self.summary_note = label("", "faint", wrap=True)
        res.addWidget(self.summary_note)
        self.summary = make_table(SUMMARY_HEADERS, 0)
        res.addWidget(self.summary, 1)
        splitter.addWidget(results)
        splitter.setStretchFactor(1, 1)
        self._refresh_views()
        self._update_run_state()

    @staticmethod
    def _score_combo(tooltip: str) -> QComboBox:
        combo = QComboBox()
        combo.addItem("—", None)
        for value in range(1, 6):
            combo.addItem(str(value), value)
        combo.setToolTip(tooltip)
        return combo

    # ------------------------------------------------------------- lifecycle
    def on_activated(self) -> None:
        if not self.run_panel.running:
            self.picker.refresh()

    def shutdown(self) -> None:
        self.run_panel.shutdown()
        if self._player is not None:
            self._player.stop()

    # ------------------------------------------------------------- sentences
    def fill_sentences(self) -> None:
        from noelle.evaluation.generators.tts_generator import generate_tts_suite

        key = self.category.currentData() or None
        cases = generate_tts_suite([key] if key else None, count=self.count_spin.value(),
                                   language=self.sentence_language.currentData() or "id")
        self.sentences.setPlainText("\n".join(case.text for case in cases))

    def sentence_list(self) -> list[str]:
        return [line.strip() for line in self.sentences.toPlainText().splitlines() if line.strip()]

    # ------------------------------------------------------------------- run
    def _update_run_state(self) -> None:
        ready = len(self.picker.selected()) == 2 and bool(self.sentence_list())
        self.run_panel.run_btn.setEnabled(ready and not self.run_panel.running)

    def run(self) -> bool:
        if self.run_panel.running:
            return False
        backends = self.picker.selected()
        texts = self.sentence_list()
        if len(backends) != 2:
            self.run_panel.show_error(tr("labs_tts.tick_exactly_two_backends_to_compare",
                                         "Tick exactly two text-to-speech backends to compare."))
            return False
        if not texts:
            self.run_panel.show_error(tr("labs_tts.add_at_least_one_sentence", "Add at least one sentence."))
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
        system_x, system_y = unique_targets(backends)
        seed = self.seed_override if self.seed_override is not None else random.SystemRandom().randrange(1, 2**31)
        log.info("labs: TTS A/B session started: %d sentence(s), %d cloud system(s)", len(texts),
                 sum(1 for b in backends if not b.is_local))
        self.run_panel.start("TTS A/B session", create_ab_session, texts, system_x, system_y, providers, allow_cloud,
                             seed, on_result=self.set_session,
                             status=tr("labs_tts.synthesizing_pairs", "Synthesizing {count} pair(s)…", count=len(texts)))
        return True

    def set_session(self, session: Any) -> None:
        self.session = session
        self.index = 0
        self._reveal_requested = False
        self.result_title.setText(tr("labs_tts.session_session_id", "Session {session_id}", session_id=session.session_id))
        meta = tr("labs_tts.pair_count", "{count} pair(s)", count=len(session.trials))
        if session.path:
            meta += " · " + tr("labs_tts.saved_to_path", "saved to {path}", path=session.path)
        if session.cancelled:
            meta += " · " + tr("labs_tts.cancelled_only_pairs_made", "cancelled: only the pairs made so far")
        self.result_meta.setText(meta)
        self._refresh_views()

    @property
    def revealed(self) -> bool:
        """Systems are shown once every pair is voted or the listener chose to finish early."""
        if self.session is None or not self.session.trials:
            return False
        return self._reveal_requested or self.session.voted == len(self.session.trials)

    def reveal(self) -> None:
        if self.session is None or not self.session.trials:
            return
        self._reveal_requested = True
        log.info("labs: TTS A/B systems revealed after %d of %d vote(s)", self.session.voted,
                 len(self.session.trials))
        self._refresh_views()

    def _refresh_views(self) -> None:
        self._render_trial()
        self._render_summary()
        # the Markdown/JSON reports name the system behind every A/B clip: only after the reveal
        self.export_bar.set_report(self.session if self.revealed else None)
        self.reveal_btn.setEnabled(self.session is not None and bool(self.session.trials) and not self.revealed)

    # ------------------------------------------------------------- listening
    def current_trial(self) -> Any:
        if self.session is None or not self.session.trials:
            return None
        return self.session.trials[min(self.index, len(self.session.trials) - 1)]

    def _previous(self) -> None:
        if self.index > 0:
            self.index -= 1
            self._render_trial()

    def _next(self) -> None:
        if self.session is not None and self.index < len(self.session.trials) - 1:
            self.index += 1
            self._render_trial()

    def _render_trial(self) -> None:
        trial = self.current_trial()
        has = trial is not None
        for widget in (self.play_a, self.play_b, self.score_a, self.score_b, self.vote_a, self.vote_same,
                       self.vote_b):
            widget.setEnabled(has)
        total = len(self.session.trials) if self.session is not None else 0
        self.prev_btn.setEnabled(has and self.index > 0)
        self.next_btn.setEnabled(has and self.index < total - 1)
        if not has:
            self.trial_label.setText(tr("labs_tts.pair_of", "Pair — of —"))
            self.sentence_label.setText(tr("labs_tts.generate_pairs_to_start_listening", "Generate pairs to start listening."))
            self.metrics.hide()
            self.vote_state.setText(BLIND_NOTE)
            return
        self.trial_label.setText(tr("labs_tts.pair_value_of_total", "Pair {value} of {total}", value=self.index + 1, total=total))
        self.sentence_label.setText(trial.text)
        for slot, combo in (("A", self.score_a), ("B", self.score_b)):
            value = trial.scores.get(trial.system_key(slot))
            combo.setCurrentIndex(max(0, combo.findData(value)) if value is not None else 0)
        if not self.revealed:
            self.metrics.hide()
            if trial.vote is None:
                self.vote_state.setText(BLIND_NOTE)
            else:
                choice = {"A": "A", "B": "B", "same": tr("labs_tts.choice_no_preference", "no preference")}[trial.vote]
                self.vote_state.setText(tr("labs_tts.vote_recorded_choice_blind_note", "Vote recorded: {choice}. {blind_note}", choice=choice, blind_note=BLIND_NOTE))
            return
        names = {"x": self.session.system_x.get("label"), "y": self.session.system_y.get("label")}
        label_a, label_b = names[trial.system_key("A")], names[trial.system_key("B")]
        if trial.vote is None:
            self.vote_state.setText(tr("labs_tts.not_voted_a_was_label", "Not voted. A was {label_a}, B was {label_b}.", label_a=label_a, label_b=label_b))
        else:
            choice = {"A": f"A ({label_a})", "B": f"B ({label_b})",
                      "same": tr("labs_tts.choice_no_preference", "no preference")}[trial.vote]
            self.vote_state.setText(tr("labs_tts.you_voted_choice_a_was", "You voted: {choice}. A was {label_a}, B was {label_b}.", choice=choice, label_a=label_a, label_b=label_b))
        column_a = clip_metrics(trial.presented("A"), label_a or "A")
        column_b = clip_metrics(trial.presented("B"), label_b or "B")
        fill_table(self.metrics, [tr("labs_tts.header_metric", "Metric"), "A", "B"],
                   [[name, a, b] for name, a, b in zip(METRIC_ROWS, column_a, column_b)], left_columns=1)
        self.metrics.show()

    def _play_a(self) -> None:
        self.play("A")

    def _play_b(self) -> None:
        self.play("B")

    def clip_path(self, slot: str) -> Path | None:
        trial = self.current_trial()
        if trial is None or self.session is None or not self.session.path:
            return None
        name = trial.audio_files.get(trial.system_key(slot))
        return Path(self.session.path).parent / name if name else None

    def play(self, slot: str) -> None:
        path = self.clip_path(slot)
        if path is None or not path.is_file():
            self.run_panel.show_error(tr("labs_tts.clip_has_no_audio", "Clip {slot} has no audio: its synthesis failed.",
                                         slot=slot))
            return
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        except ImportError:
            self.run_panel.show_error(tr("labs_tts.audio_playback_not_available", "Audio playback is not available on this system."),
                                      tr("labs_tts.the_clip_is_saved_at", "The clip is saved at {path}.", path=path))
            return
        if self._player is None:
            self._audio_out = QAudioOutput(self)
            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_out)
        self._player.stop()
        self._player.setSource(QUrl.fromLocalFile(str(path)))
        self._player.play()

    # ----------------------------------------------------------------- votes
    def _vote_a(self) -> None:
        self.vote("A")

    def _vote_same(self) -> None:
        self.vote("same")

    def _vote_b(self) -> None:
        self.vote("B")

    def vote(self, choice: str) -> bool:
        trial = self.current_trial()
        if trial is None:
            return False
        scores = {"A": self.score_a.currentData(), "B": self.score_b.currentData()}
        self.session.record(min(self.index, len(self.session.trials) - 1), choice, scores=scores)
        try:
            self.session.save()
        except OSError as exc:
            self.run_panel.show_error(tr("labs_tts.vote_recorded_but_not_saved",
                                         "The vote is recorded but could not be saved: {error}", error=exc))
        log.info("labs: TTS A/B vote recorded (%d of %d voted)", self.session.voted, len(self.session.trials))
        self._refresh_views()
        return True

    def _render_summary(self) -> None:
        from noelle.evaluation import stats

        if self.session is None or not self.session.trials:
            self.summary_note.setText("")
            self.summary.show()
            fill_table(self.summary, SUMMARY_HEADERS, [])
            return
        if not self.revealed:
            self.summary.hide()
            self.summary_note.setText(tr("labs_tts.voted_of_len_pair_s", "{voted} of {len} pair(s) voted. Results appear when every pair is voted or you click Finish and reveal.", voted=self.session.voted, len=len(self.session.trials)))
            return
        self.summary_note.setText("")
        self.summary.show()
        summary = self.session.aggregate()
        rows = []
        for key in ("x", "y"):
            s = summary[key]
            rows.append([s["label"], s["wins"], s["losses"], s["ties"], stats.fmt_pct(s["win_rate"]),
                         "—" if s["mean_score"] is None else f"{s['mean_score']:.2f} ({s['scored']})",
                         stats.fmt_ms(s["latency_ms_mean"]), fmt_rtf(s["rtf_mean"]),
                         stats.fmt_cost_display(s["cost_usd"], s["cost_known"]), s["errors"]])
        fill_table(self.summary, SUMMARY_HEADERS, rows, left_columns=1, error_column=len(SUMMARY_HEADERS) - 1)
