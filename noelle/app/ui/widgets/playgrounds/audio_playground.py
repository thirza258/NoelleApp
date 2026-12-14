"""Audio playground: speech recognition (file or microphone) and speech synthesis."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable, Mapping

from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle.app.context import AppContext
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.audio_visualizer import MicRecorder, WaveformView, request_microphone
from noelle.app.ui.widgets.common import ErrorLine, Spinner, button, human_duration, label
from noelle.runtime import tasks
from noelle.runtime.protocol import Command

AUDIO_FILTER = tr("audio_playground.audio_filter", "Audio (*.wav *.flac *.ogg *.mp3 *.m4a *.aiff *.aif);;All files (*)")
LANGUAGES = [(tr("audio_playground.auto_detect", "Auto-detect"), ""), (tr("audio_playground.english", "English"), "en"),
             (tr("audio_playground.spanish", "Spanish"), "es"), (tr("audio_playground.french", "French"), "fr"),
             (tr("audio_playground.german", "German"), "de"), (tr("audio_playground.italian", "Italian"), "it"),
             (tr("audio_playground.portuguese", "Portuguese"), "pt"), (tr("audio_playground.dutch", "Dutch"), "nl"),
             (tr("audio_playground.indonesian", "Indonesian"), "id"),
             (tr("audio_playground.japanese", "Japanese"), "ja"), (tr("audio_playground.korean", "Korean"), "ko"),
             (tr("audio_playground.chinese", "Chinese"), "zh"), (tr("audio_playground.hindi", "Hindi"), "hi"),
             (tr("audio_playground.arabic", "Arabic"), "ar"), (tr("audio_playground.russian", "Russian"), "ru")]
SPEECH_TEXT = "Noelle runs open models right on your own machine."
SFX_PROMPT = "chugging train coming into station with horn"
NO_REFERENCE = tr("audio_playground.no_reference", "None (automatic voice)")


def tts_engine_for(payload: Mapping[str, Any] | None) -> str:
    """Which synthesis controls a model needs: ``stable-audio``, ``omnivoice`` or plain ``speech``."""
    data = payload if isinstance(payload, Mapping) else {}
    library = str(data.get("library_name") or "").strip().lower()
    model_id = str(data.get("model_id") or "").strip().lower()
    if library == "stable-audio-3" or (not library and "stable-audio-3" in model_id):
        return "stable-audio"
    if library == "omnivoice" or (not library and "omnivoice" in model_id):
        return "omnivoice"
    return "speech"


def _envelope_for(path: str) -> list[float]:
    from noelle.runtime.audio_dsp import load_audio, waveform_envelope

    audio, _sr = load_audio(path)
    return waveform_envelope(audio, 600)


def _srt_time(seconds: float | None) -> str:
    seconds = float(seconds or 0)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{int(secs):02d},{int((secs % 1) * 1000):03d}"


class AudioPlayground(QWidget):
    def __init__(self, ctx: AppContext, payload: Callable[[], dict[str, Any]], family: str) -> None:
        super().__init__()
        self.ctx = ctx
        self.payload = payload
        self.family = family
        self.audio_path: str | None = None
        self.output_path: str | None = None
        self._chunks: list[dict[str, Any]] = []
        self._handle: Any = None
        self._on_done: Callable[[dict[str, Any]], None] | None = None
        self._player: Any = None
        self._audio_out: Any = None
        self.reference_audio: str | None = None
        self.tts_kind = ""
        self.recorder = MicRecorder(self)
        self.recorder.envelope.connect(lambda env: self.wave.set_envelope(env, live=True))
        self.recorder.error.connect(lambda msg: self.ctx.toast(msg, "error"))

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(12)
        if family == tasks.ASR:
            self._build_asr(root)
        else:
            self._build_tts(root)

    # ================================================================== ASR
    def _build_asr(self, root: QVBoxLayout) -> None:
        root.addWidget(label(tr("audio.speech_recognition", "Speech recognition"), "h2"))
        root.addWidget(label(tr("audio.transcribe_a_file_or_a", "Transcribe a file or a microphone recording. Audio never leaves this machine."), "muted"))
        source = QHBoxLayout()
        pick = button(tr("audio.choose_file", "Choose file…"), "folder")
        pick.clicked.connect(self._pick_audio)
        source.addWidget(pick)
        self.record_btn = button(tr("audio.record", "Record"), "mic", checkable=True)
        self.record_btn.toggled.connect(self._toggle_record)
        source.addWidget(self.record_btn)
        self.file_label = label(tr("audio.drop_an_audio_file_here", "Drop an audio file here"), "faint")
        source.addWidget(self.file_label, 1)
        root.addLayout(source)
        self.setAcceptDrops(True)
        self.wave = WaveformView()
        root.addWidget(self.wave)
        options = QHBoxLayout()
        options.addWidget(label(tr("audio.language", "Language"), "muted"))
        self.language = QComboBox()
        for text, code in LANGUAGES:
            self.language.addItem(text, code)
        options.addWidget(self.language)
        self.timestamps = QCheckBox(tr("audio.timestamps", "Timestamps"))
        self.timestamps.setChecked(True)
        options.addWidget(self.timestamps)
        self.translate = QCheckBox(tr("audio.translate_to_english", "Translate to English"))
        options.addWidget(self.translate)
        options.addStretch(1)
        self.run_btn = button(tr("audio.transcribe", "Transcribe"), "play", "primary")
        self.run_btn.clicked.connect(self._transcribe)
        options.addWidget(self.run_btn)
        self.spinner = Spinner(16)
        options.addWidget(self.spinner)
        root.addLayout(options)
        self.status = label("", "faint", wrap=True)
        root.addWidget(self.status)
        self.error = ErrorLine()
        root.addWidget(self.error)
        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText(tr("audio.the_transcript_appears_here", "The transcript appears here."))
        self.transcript.setMaximumHeight(130)
        root.addWidget(self.transcript)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([tr("audio.start", "Start"), tr("audio.end", "End"), tr("audio.text", "Text")])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        root.addWidget(self.table, 1)
        export = QHBoxLayout()
        export.addStretch(1)
        srt = button(tr("audio.export_srt", "Export .srt"), "save", "ghost")
        srt.clicked.connect(self._export_srt)
        export.addWidget(srt)
        txt = button(tr("audio_playground.export_txt", "Export .txt"), "save", "ghost")
        txt.clicked.connect(self._export_txt)
        export.addWidget(txt)
        root.addLayout(export)

    def dragEnterEvent(self, event: Any) -> None:  # noqa: N802
        if self.family == tasks.ASR and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: Any) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.set_audio(url.toLocalFile())
                return

    def _pick_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("audio.choose_audio", "Choose audio"), "", AUDIO_FILTER)
        if path:
            self.set_audio(path)

    def set_audio(self, path: str) -> None:
        self.audio_path = path
        self.file_label.setText(Path(path).name)
        runner().submit(_envelope_for, path, on_result=lambda env: self.wave.set_envelope(env),
                        on_error=lambda msg: self.file_label.setText(tr("audio.name_preview_unavailable_msg", "{name} (preview unavailable: {msg})", name=Path(path).name, msg=msg)))

    def _toggle_record(self, on: bool) -> None:
        if on:
            def granted(ok: bool) -> None:
                if not ok:
                    self.record_btn.setChecked(False)
                    self.ctx.toast(tr("audio.microphone_access_is_blocked_allow", "Microphone access is blocked. Allow it in System Settings › Privacy & Security › "
                                   "Microphone."), "error")
                    return
                self.recorder.start()
                if self.recorder.recording:
                    self.record_btn.setText(tr("audio.stop", "Stop"))
                    self.file_label.setText(tr("audio.recording", "Recording…"))
                else:
                    self.record_btn.setChecked(False)

            request_microphone(granted)
        else:
            self.record_btn.setText(tr("audio.record", "Record"))
            if self.recorder.recording:
                path = self.recorder.stop()
                if path:
                    self.set_audio(path)

    def _transcribe(self) -> None:
        if self._handle is not None:
            return
        if not self.audio_path:
            self.ctx.toast(tr("audio.choose_or_record_audio_first", "Choose or record audio first."), "info")
            return
        payload = {**self.payload(), "audio_path": self.audio_path, "language": self.language.currentData() or None,
                   "translate": self.translate.isChecked(), "timestamps": self.timestamps.isChecked()}
        self._run(Command.TRANSCRIBE, payload, self._on_transcribed)

    def _on_transcribed(self, result: dict[str, Any]) -> None:
        self.transcript.setPlainText(result.get("text", ""))
        self._chunks = result.get("chunks") or []
        self.table.setRowCount(len(self._chunks))
        for i, chunk in enumerate(self._chunks):
            self.table.setItem(i, 0, QTableWidgetItem(f"{chunk.get('start') or 0:.2f}s"))
            self.table.setItem(i, 1, QTableWidgetItem(f"{chunk.get('end') or 0:.2f}s" if chunk.get("end") else "—"))
            self.table.setItem(i, 2, QTableWidgetItem(chunk.get("text", "")))
        metrics = result.get("metrics") or {}
        rtf = metrics.get("real_time_factor")
        if rtf:
            self.status.setText(tr("audio_playground.transcribed_real_time",
                                   "{duration} of audio in {seconds:.1f} s · {speed:.1f}× real time",
                                   duration=human_duration(result.get("duration_s")),
                                   seconds=metrics.get("total_ms", 0) / 1000, speed=1 / rtf))
        else:
            self.status.setText(tr("audio_playground.transcribed", "{duration} of audio in {seconds:.1f} s",
                                   duration=human_duration(result.get("duration_s")),
                                   seconds=metrics.get("total_ms", 0) / 1000))

    def _export_srt(self) -> None:
        if not self._chunks:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("audio.export_subtitles", "Export subtitles"), "transcript.srt", "SubRip (*.srt)")
        if path:
            blocks = [f"{i}\n{_srt_time(c.get('start'))} --> {_srt_time(c.get('end') or c.get('start'))}\n"
                      f"{c.get('text', '')}\n" for i, c in enumerate(self._chunks, start=1)]
            Path(path).write_text("\n".join(blocks), encoding="utf-8")

    def _export_txt(self) -> None:
        text = self.transcript.toPlainText()
        if not text:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("audio.export_transcript", "Export transcript"), "transcript.txt",
                                              tr("audio_playground.text_filter", "Text (*.txt)"))
        if path:
            Path(path).write_text(text, encoding="utf-8")

    # ================================================================== TTS
    def _build_tts(self, root: QVBoxLayout) -> None:
        self.tts_title = label(tr("audio.speech_synthesis", "Speech synthesis"), "h2")
        root.addWidget(self.tts_title)
        self.tts_caption = label("", "muted", wrap=True)
        self.tts_caption.hide()
        root.addWidget(self.tts_caption)
        self.text = QPlainTextEdit(SPEECH_TEXT)
        self.text.setFixedHeight(110)
        root.addWidget(self.text)
        # OmniVoice: voice cloning from a reference recording + its transcript, or voice design.
        self.reference_row = QWidget()
        reference = QHBoxLayout(self.reference_row)
        reference.setContentsMargins(0, 0, 0, 0)
        reference.setSpacing(10)
        reference.addWidget(label(tr("audio.reference_voice", "Reference voice"), "muted"))
        pick_reference = button(tr("audio.choose_reference", "Choose reference…"), "folder")
        pick_reference.clicked.connect(self._pick_reference)
        reference.addWidget(pick_reference)
        self.reference_label = label(NO_REFERENCE, "faint")
        reference.addWidget(self.reference_label, 1)
        clear_reference = button(tr("audio.clear", "Clear"), None, "ghost")
        clear_reference.clicked.connect(self._clear_reference)
        reference.addWidget(clear_reference)
        root.addWidget(self.reference_row)
        self.reference_text = QLineEdit()
        self.reference_text.setPlaceholderText(tr("audio.transcript_the_exact_words_spoken", "Transcript: the exact words spoken in the reference recording"))
        root.addWidget(self.reference_text)
        self.instruct = QLineEdit()
        self.instruct.setPlaceholderText(tr("audio.voice_design_optional_e_g", "Voice design (optional), e.g. female, low pitch, british accent"))
        root.addWidget(self.instruct)
        controls = QHBoxLayout()
        controls.setSpacing(14)
        self.voice_label = label(tr("audio.voice", "Voice"), "muted")
        controls.addWidget(self.voice_label)
        self.voice = QSpinBox()
        self.voice.setRange(0, 99)
        self.voice.setToolTip(tr("audio.speaker_index_for_multi_speaker", "Speaker index for multi-speaker models"))
        controls.addWidget(self.voice)
        self.speed_label = label(tr("audio.speed", "Speed"), "muted")
        controls.addWidget(self.speed_label)
        self.speed = QSlider(Qt.Orientation.Horizontal)
        self.speed.setRange(50, 200)
        self.speed.setValue(100)
        self.speed.setFixedWidth(140)
        self.speed_value = label("1.00×", "mono")
        self.speed.valueChanged.connect(lambda v: self.speed_value.setText(f"{v / 100:.2f}×"))
        controls.addWidget(self.speed)
        controls.addWidget(self.speed_value)
        self.pitch_label = label(tr("audio.pitch", "Pitch"), "muted")
        controls.addWidget(self.pitch_label)
        self.pitch = QSlider(Qt.Orientation.Horizontal)
        self.pitch.setRange(-12, 12)
        self.pitch.setFixedWidth(140)
        self.pitch_value = label(tr("audio.0_st", "+0 st"), "mono")
        self.pitch.valueChanged.connect(lambda v: self.pitch_value.setText(
            tr("audio_playground.pitch_semitones", "{value:+d} st", value=v)))
        controls.addWidget(self.pitch)
        controls.addWidget(self.pitch_value)
        # Stable Audio 3: length of the generated sound effect.
        self.duration_label = label(tr("audio.duration", "Duration"), "muted")
        controls.addWidget(self.duration_label)
        self.duration = QDoubleSpinBox()
        self.duration.setRange(1.0, 120.0)
        self.duration.setSingleStep(0.5)
        self.duration.setDecimals(1)
        self.duration.setValue(7.0)
        self.duration.setSuffix(" s")
        self.duration.setToolTip(tr("audio.length_of_the_generated_sound", "Length of the generated sound (Stable Audio 3 small models: up to 120 s)"))
        controls.addWidget(self.duration)
        controls.addStretch(1)
        self.run_btn = button(tr("audio.synthesize", "Synthesize"), "volume", "primary")
        self.run_btn.clicked.connect(self._synthesize)
        controls.addWidget(self.run_btn)
        self.spinner = Spinner(16)
        controls.addWidget(self.spinner)
        root.addLayout(controls)
        self.status = label("", "faint", wrap=True)
        root.addWidget(self.status)
        self.error = ErrorLine()
        root.addWidget(self.error)
        self.wave = WaveformView(120)
        self.wave.seek_requested.connect(self._seek)
        root.addWidget(self.wave)
        playback = QHBoxLayout()
        self.play_btn = button(tr("audio.play", "Play"), "play")
        self.play_btn.clicked.connect(self._toggle_play)
        self.play_btn.setEnabled(False)
        playback.addWidget(self.play_btn)
        self.save_btn = button(tr("audio_playground.save_wav", "Save .wav…"), "save", "ghost")
        self.save_btn.clicked.connect(self._save_wav)
        self.save_btn.setEnabled(False)
        playback.addWidget(self.save_btn)
        playback.addStretch(1)
        root.addLayout(playback)
        root.addStretch(1)
        self._apply_tts_kind(tts_engine_for(self._current_payload()))

    def _current_payload(self) -> dict[str, Any]:
        try:
            data = self.payload()
        except Exception:  # noqa: BLE001 - the page may not have a model (or its variants) yet
            return {}
        return dict(data) if isinstance(data, Mapping) else {}

    def _refresh_tts_kind(self) -> None:
        if self.family != tasks.ASR:
            self._apply_tts_kind(tts_engine_for(self._current_payload()))

    def _apply_tts_kind(self, kind: str) -> None:
        """Show the controls the selected model understands (rebuilt per model, refreshed when shown)."""
        if kind == self.tts_kind:
            return
        self.tts_kind = kind
        sfx, omni = kind == "stable-audio", kind == "omnivoice"
        self.tts_title.setText(tr("audio.sound_effects", "Sound effects") if sfx else tr("audio.speech_synthesis", "Speech synthesis"))
        if sfx:
            self.tts_caption.setText(tr("audio.describe_a_sound_stable_audio", "Describe a sound. Stable Audio 3 generates sound effects (not speech) from "
                                     "English prompts."))
        elif omni:
            self.tts_caption.setText(tr("audio.clone_a_voice_from_a", "Clone a voice from a short reference recording and its transcript, or "
                                     "describe a voice. Leave both empty for an automatic voice."))
        self.tts_caption.setVisible(sfx or omni)
        for widget in (self.reference_row, self.reference_text, self.instruct):
            widget.setVisible(omni)
        for widget in (self.duration_label, self.duration):
            widget.setVisible(sfx)
        for widget in (self.voice_label, self.voice):
            widget.setVisible(kind == "speech")
        for widget in (self.speed_label, self.speed, self.speed_value, self.pitch_label, self.pitch,
                       self.pitch_value):
            widget.setVisible(not sfx)
        self.run_btn.setText(tr("audio.generate", "Generate") if sfx else tr("audio.synthesize", "Synthesize"))
        current = self.text.toPlainText().strip()  # swap only an untouched sample text
        if sfx and current in ("", SPEECH_TEXT):
            self.text.setPlainText(SFX_PROMPT)
        elif not sfx and current == SFX_PROMPT:
            self.text.setPlainText(SPEECH_TEXT)

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        self._refresh_tts_kind()

    def on_activated(self) -> None:
        self._refresh_tts_kind()

    def _pick_reference(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("audio.choose_a_reference_voice", "Choose a reference voice"), "", AUDIO_FILTER)
        if path:
            self.set_reference_audio(path)

    def set_reference_audio(self, path: str | None) -> None:
        self.reference_audio = path or None
        self.reference_label.setText(Path(path).name if path else NO_REFERENCE)

    def _clear_reference(self) -> None:
        self.set_reference_audio(None)
        self.reference_text.clear()

    def _tts_extras(self) -> dict[str, Any] | None:
        """Engine options for the payload's ``extras``; None when the inputs are incomplete (error shown)."""
        if self.tts_kind == "stable-audio":
            return {"duration": round(float(self.duration.value()), 2)}
        if self.tts_kind != "omnivoice":
            return {}
        extras: dict[str, Any] = {}
        transcript = self.reference_text.text().strip()
        if self.reference_audio:
            if not transcript:
                self.error.set_error(tr("audio.add_the_transcript_of_the", "Add the transcript of the reference audio."),
                                     tr("audio.omnivoice_needs_the_exact_words", "OmniVoice needs the exact words spoken in the reference recording to clone "
                                     "the voice."))
                return None
            extras.update(ref_audio=self.reference_audio, ref_text=transcript)
        elif transcript:
            self.error.set_error(tr("audio.choose_the_reference_audio_for", "Choose the reference audio for this transcript, or clear the transcript."))
            return None
        design = self.instruct.text().strip()
        if design:
            extras["instruct"] = design
        return extras

    def _synthesize(self) -> None:
        if self._handle is not None:
            return
        base = self._current_payload()
        self._apply_tts_kind(tts_engine_for(base))
        text = self.text.toPlainText().strip()
        if not text:
            return
        self.error.clear()
        extras = self._tts_extras()
        if extras is None:
            return
        payload = {**base, "text": text, "voice": self.voice.value(), "speed": self.speed.value() / 100,
                   "pitch": float(self.pitch.value())}
        if extras:
            payload["extras"] = extras
        self._run(Command.SYNTHESIZE_SPEECH, payload, self._on_synthesized)

    def _on_synthesized(self, result: dict[str, Any]) -> None:
        self.output_path = result.get("audio_path")
        self.wave.set_envelope(result.get("envelope") or [])
        metrics = result.get("metrics") or {}
        self.status.setText(tr("audio.get_1f_s_at_get", "{get:.1f} s at {get_2} Hz · generated in {value:.1f} s", get=result.get('duration_s', 0), get_2=result.get('sampling_rate'), value=metrics.get('total_ms', 0) / 1000))
        self.play_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self._ensure_player()
        self._player.setSource(QUrl.fromLocalFile(self.output_path))

    def _ensure_player(self) -> None:
        if self._player is None:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            self._audio_out = QAudioOutput(self)
            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_out)
            self._player.positionChanged.connect(self._on_position)
            self._player.playbackStateChanged.connect(self._on_playback_state)

    def _toggle_play(self) -> None:
        if self._player is None:
            return
        from PySide6.QtMultimedia import QMediaPlayer

        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            self._player.play()

    def _on_position(self, position: int) -> None:
        duration = self._player.duration() if self._player else 0
        self.wave.set_playhead(position / duration if duration else None)

    def _on_playback_state(self, state: Any) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        self.play_btn.setText(tr("audio.pause", "Pause") if state == QMediaPlayer.PlaybackState.PlayingState else tr("audio.play", "Play"))

    def _seek(self, fraction: float) -> None:
        if self._player is not None and self._player.duration():
            self._player.setPosition(int(self._player.duration() * fraction))

    def _save_wav(self) -> None:
        if not self.output_path:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("audio.save_audio", "Save audio"), Path(self.output_path).name, "WAV (*.wav)")
        if path:
            shutil.copyfile(self.output_path, path)

    # =============================================================== shared
    def _run(self, cmd: Command, payload: dict[str, Any], on_done: Callable[[dict[str, Any]], None]) -> None:
        self.error.clear()
        self.spinner.start()
        self.run_btn.setEnabled(False)
        self.status.setText(tr("audio.working", "Working…"))
        handle = self.ctx.runtime.request(cmd, payload)
        handle.status.connect(self._on_status)
        handle.finished.connect(self._on_run_finished)
        handle.failed.connect(self._on_run_failed)
        self._handle = handle
        self._on_done = on_done

    def _on_status(self, payload: dict[str, Any]) -> None:
        self.status.setText(str(payload.get("message") or ""))

    def _on_run_finished(self, result: dict[str, Any]) -> None:
        callback, self._on_done = self._on_done, None
        self._handle = None
        self.spinner.stop()
        self.run_btn.setEnabled(True)
        if callback is not None:
            callback(result)

    def _on_run_failed(self, error: dict[str, Any]) -> None:
        self._on_done = None
        self._handle = None
        self.spinner.stop()
        self.run_btn.setEnabled(True)
        self.status.setText(tr("audio.failed", "Failed."))
        self.error.set_error(str(error.get("message") or tr("audio_playground.request_failed", "The request failed.")),
                             str(error["hint"]) if error.get("hint") else None)

    def shutdown(self) -> None:
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        self._on_done = None
        if self.recorder.recording:
            self.recorder.stop()
        if self._player is not None:
            self._player.stop()
