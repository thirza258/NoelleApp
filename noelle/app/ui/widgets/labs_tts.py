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

SENTENCE_CATEGORIES = (("All categories", ""), ("Numbers and currency", "numbers"), ("Technical terms", "technical"),
                       ("Acronyms", "acronyms"), ("Names and honorifics", "names"),
                       ("Code-switching", "code_switching"), ("Phonetics", "phonetics"), ("Long-form", "long_form"))
LANGUAGES = (("Indonesian", "id"), ("English", "en"))
SUMMARY_HEADERS = ["System", "Wins", "Losses", "Ties", "Win rate", "Mean score", "Mean latency", "Mean RTF", "Cost",
                   "Errors"]
METRIC_ROWS = ["System", "Generation latency", "Real-time factor", "Audio length", "Output sample rate",
               "Spectral bandwidth", "Spectral centroid", "Cost", "Error"]
BLIND_NOTE = ("System names, clip metrics and results appear once every pair is voted (or when you click "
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
            stats.fmt_cost(candidate.cost_usd, candidate.cost_known), candidate.error or "—"]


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
        side.addWidget(label("SENTENCES", "eyebrow"))
        form = QFormLayout()
        form.setVerticalSpacing(6)
        self.category = QComboBox()
        for text, key in SENTENCE_CATEGORIES:
            self.category.addItem(text, key)
        form.addRow("Category", self.category)
        self.sentence_language = QComboBox()
        for text, code in LANGUAGES:
            self.sentence_language.addItem(text, code)
        form.addRow("Language", self.sentence_language)
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 100)
        self.count_spin.setValue(8)
        form.addRow("Sentences", self.count_spin)
        side.addLayout(form)
        self.fill_btn = button("Fill with difficult sentences", "sparkles")
        self.fill_btn.clicked.connect(self.fill_sentences)
        side.addWidget(self.fill_btn)
        self.sentences = QPlainTextEdit()
        self.sentences.setPlaceholderText("One sentence per line. Paste your own, or fill with difficult ones.")
        self.sentences.setMinimumHeight(140)
        self.sentences.textChanged.connect(self._update_run_state)
        side.addWidget(self.sentences)

        side.addWidget(label("SYSTEMS", "eyebrow"))
        side.addWidget(label("Tick exactly two text-to-speech backends.", "faint", wrap=True))
        self.picker = BackendPicker(ctx, "tts", "the sentences",
                                    hint="Download text-to-speech models on Discover (Audio & Speech), or add a "
                                         "cloud provider's API key in Settings.")
        self.picker.changed.connect(self._update_run_state)
        side.addWidget(self.picker)
        self.run_panel = LabRunPanel("Generate pairs", "volume")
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
        self.result_title = label("No session yet", "h3")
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
        self.prev_btn = button("", "chevron-left", "ghost", tooltip="Previous pair")
        self.prev_btn.clicked.connect(self._previous)
        self.trial_label = label("Pair — of —", "h3")
        self.next_btn = button("", "chevron-right", "ghost", tooltip="Next pair")
        self.next_btn.clicked.connect(self._next)
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.trial_label, 1)
        nav.addWidget(self.next_btn)
        box.addLayout(nav)
        self.sentence_label = label("Generate pairs to start listening.", "muted", wrap=True)
        box.addWidget(self.sentence_label)
        play_row = QHBoxLayout()
        play_row.setSpacing(8)
        self.play_a = button("Play A", "play")
        self.play_a.clicked.connect(self._play_a)
        self.play_b = button("Play B", "play")
        self.play_b.clicked.connect(self._play_b)
        self.score_a = self._score_combo("Optional 1-5 score for clip A (5 = excellent)")
        self.score_b = self._score_combo("Optional 1-5 score for clip B (5 = excellent)")
        play_row.addWidget(self.play_a)
        play_row.addWidget(label("Score", "faint"))
        play_row.addWidget(self.score_a)
        play_row.addSpacing(16)
        play_row.addWidget(self.play_b)
        play_row.addWidget(label("Score", "faint"))
        play_row.addWidget(self.score_b)
        play_row.addStretch(1)
        box.addLayout(play_row)
        vote_row = QHBoxLayout()
        vote_row.setSpacing(8)
        self.vote_a = button("A is better", "check", "primary")
        self.vote_a.clicked.connect(self._vote_a)
        self.vote_same = button("No preference")
        self.vote_same.clicked.connect(self._vote_same)
        self.vote_b = button("B is better", "check", "primary")
        self.vote_b.clicked.connect(self._vote_b)
        for widget in (self.vote_a, self.vote_same, self.vote_b):
            vote_row.addWidget(widget)
        vote_row.addStretch(1)
        self.reveal_btn = button("Finish and reveal", "eye", "ghost",
                                 tooltip="Stop listening and show the systems, metrics and results")
        self.reveal_btn.clicked.connect(self.reveal)
        vote_row.addWidget(self.reveal_btn)
        box.addLayout(vote_row)
        self.vote_state = label(BLIND_NOTE, "faint", wrap=True)
        box.addWidget(self.vote_state)
        self.metrics = make_table(["Metric", "A", "B"], None)
        self.metrics.setMinimumHeight(150)
        self.metrics.hide()
        box.addWidget(self.metrics, 1)
        box.addStretch(0)
        res.addWidget(listen, 3)
        res.addWidget(label("SUMMARY", "eyebrow"))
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
            self.run_panel.show_error("Tick exactly two text-to-speech backends to compare.")
            return False
        if not texts:
            self.run_panel.show_error("Add at least one sentence.")
            return False
        allow_cloud = self.picker.cloud_allowed()
        if any(not b.is_local for b in backends) and not allow_cloud:
            self.picker.refresh()
            self.run_panel.show_error("Cloud backends are not allowed right now.",
                                      "Tick \"Allow cloud backends\" (and turn off local-only mode) or choose "
                                      "local backends only.")
            return False
        providers = self.providers.resolve(b.provider_id for b in backends)
        system_x, system_y = unique_targets(backends)
        seed = self.seed_override if self.seed_override is not None else random.SystemRandom().randrange(1, 2**31)
        log.info("labs: TTS A/B session started: %d sentence(s), %d cloud system(s)", len(texts),
                 sum(1 for b in backends if not b.is_local))
        self.run_panel.start("TTS A/B session", create_ab_session, texts, system_x, system_y, providers, allow_cloud,
                             seed, on_result=self.set_session, status=f"Synthesizing {len(texts)} pair(s)…")
        return True

    def set_session(self, session: Any) -> None:
        self.session = session
        self.index = 0
        self._reveal_requested = False
        self.result_title.setText(f"Session {session.session_id}")
        meta = f"{len(session.trials)} pair(s)"
        if session.path:
            meta += f" · saved to {session.path}"
        if session.cancelled:
            meta += " · cancelled: only the pairs made so far"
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
            self.trial_label.setText("Pair — of —")
            self.sentence_label.setText("Generate pairs to start listening.")
            self.metrics.hide()
            self.vote_state.setText(BLIND_NOTE)
            return
        self.trial_label.setText(f"Pair {self.index + 1} of {total}")
        self.sentence_label.setText(trial.text)
        for slot, combo in (("A", self.score_a), ("B", self.score_b)):
            value = trial.scores.get(trial.system_key(slot))
            combo.setCurrentIndex(max(0, combo.findData(value)) if value is not None else 0)
        if not self.revealed:
            self.metrics.hide()
            if trial.vote is None:
                self.vote_state.setText(BLIND_NOTE)
            else:
                choice = {"A": "A", "B": "B", "same": "no preference"}[trial.vote]
                self.vote_state.setText(f"Vote recorded: {choice}. {BLIND_NOTE}")
            return
        names = {"x": self.session.system_x.get("label"), "y": self.session.system_y.get("label")}
        label_a, label_b = names[trial.system_key("A")], names[trial.system_key("B")]
        if trial.vote is None:
            self.vote_state.setText(f"Not voted. A was {label_a}, B was {label_b}.")
        else:
            choice = {"A": f"A ({label_a})", "B": f"B ({label_b})", "same": "no preference"}[trial.vote]
            self.vote_state.setText(f"You voted: {choice}. A was {label_a}, B was {label_b}.")
        column_a = clip_metrics(trial.presented("A"), label_a or "A")
        column_b = clip_metrics(trial.presented("B"), label_b or "B")
        fill_table(self.metrics, ["Metric", "A", "B"],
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
            self.run_panel.show_error(f"Clip {slot} has no audio: its synthesis failed.")
            return
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        except ImportError:
            self.run_panel.show_error("Audio playback is not available on this system.",
                                      f"The clip is saved at {path}.")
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
            self.run_panel.show_error(f"The vote is recorded but could not be saved: {exc}")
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
            self.summary_note.setText(f"{self.session.voted} of {len(self.session.trials)} pair(s) voted. Results "
                                      "appear when every pair is voted or you click Finish and reveal.")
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
                         stats.fmt_cost(s["cost_usd"], s["cost_known"]), s["errors"]])
        fill_table(self.summary, SUMMARY_HEADERS, rows, left_columns=1, error_column=len(SUMMARY_HEADERS) - 1)
