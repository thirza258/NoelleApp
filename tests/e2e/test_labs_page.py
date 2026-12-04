"""Labs page (offscreen): embedding benchmark with the hashing baseline, cancel, export, the cloud gate under
local-only mode, and the STT / TTS A/B / vision tabs driven by fake providers (no ML models)."""

from __future__ import annotations

import io
import json
import os
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import Qt, QThreadPool

pytestmark = pytest.mark.e2e
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

CLOUD_KEY_VARS = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


def _wav(samples: np.ndarray, rate: int = 16000) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _tone(freq: float, seconds: float = 0.25, rate: int = 16000) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    return _wav(0.3 * np.sin(2 * np.pi * freq * t), rate)


@pytest.fixture()
def page(qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    from noelle.app import main as appmain
    from noelle.app.ui.pages.labs_page import LabsPage
    from noelle.providers import credentials

    for name in CLOUD_KEY_VARS:  # cloud backends must not depend on the developer's or CI's environment
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(credentials, "_memory_keys", {})
    ctx = appmain.build_context()
    widget = LabsPage(ctx)
    qtbot.addWidget(widget)
    widget.resize(1300, 860)
    widget.show()
    widget.on_activated()
    yield widget
    widget.shutdown()
    QThreadPool.globalInstance().waitForDone(30_000)
    ctx.hardware.stop()


def _export(monkeypatch: pytest.MonkeyPatch, bar: Any, target: Path, kind: str) -> Path:
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    written = bar.export(kind)
    assert written is not None and written.is_file()
    return written


def _wait_idle(qtbot: Any, tab: Any) -> None:
    qtbot.waitUntil(lambda: not tab.run_panel.running, timeout=30_000)


# ----------------------------------------------------------------------------- navigation
def test_labs_is_in_the_navigation() -> None:
    from noelle.app import icons
    from noelle.app.ui.navigation_bar import PAGES

    keys = [key for key, _text, _icon in PAGES]
    entry = PAGES[keys.index("labs")]
    assert entry[1] == "Labs" and entry[2] in icons._PATHS
    assert keys.index("labs") == keys.index("evaluate") + 1


# ----------------------------------------------------------------------------- embedding lab
def test_embedding_lab_runs_hashing_baseline_and_exports(page: Any, qtbot: Any, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.ui.widgets.labs_embedding import HASHING_BACKEND

    tab = page.embedding
    assert tab.docs_spin.minimum() <= 5000 <= tab.docs_spin.maximum()
    assert tab.docs_spin.minimum() <= 10_000 <= tab.docs_spin.maximum()
    assert not tab.run_panel.run_btn.isEnabled()  # no corpus yet
    tab.generate_synthetic(200, 20, seed=1)
    qtbot.waitUntil(lambda: tab.corpus is not None and not tab._loading, timeout=10_000)
    assert "200 passages" in tab.corpus_info.text()
    tab.picker.set_checked([HASHING_BACKEND.key])
    tab.batch_spin.setValue(50)
    tab.k_edit.setText("1, 5, 10")
    assert tab.run_panel.run_btn.isEnabled()
    tab.run_panel.run_btn.click()
    _wait_idle(qtbot, tab)
    assert tab.report is not None and not tab.report.cancelled
    assert not tab.run_panel.error.message()

    assert tab.table.rowCount() == 1
    headers = [tab.table.horizontalHeaderItem(c).text() for c in range(tab.table.columnCount())]
    assert headers[:5] == ["Backend", "Deployment", "Recall@1", "Recall@5", "Recall@10"]
    assert "nDCG@10" in headers and "MRR" in headers and "Cost" in headers and "Footprint" in headers
    assert "Batch p50" in headers and "Batch p95" in headers
    assert all(tab.table.item(0, c) is not None for c in range(len(headers)))  # one cell per column
    assert tab.table.item(0, 0).text() == HASHING_BACKEND.label
    assert tab.table.item(0, 1).text() == "local"
    recall10 = float(tab.table.item(0, headers.index("Recall@10")).text().rstrip("%"))
    assert recall10 >= 90.0  # the synthetic codes are lexical: the hashing baseline finds them
    assert tab.table.item(0, headers.index("Status")).text() == "ok"

    result = tab.report.results[0]
    assert tab.recall_chart.series and tab.recall_chart.series[0][0] == HASHING_BACKEND.label
    assert len(tab.pr_chart.series[0][1]) == len(result.pr_curve)
    assert tab.hist_backend.count() == 1 and tab.histogram.series
    for chart in (tab.recall_chart, tab.pr_chart, tab.histogram):
        assert not chart.grab().isNull()  # paints without raising

    markdown = _export(monkeypatch, tab.export_bar, tmp_path / "embedding.md", "md").read_text(encoding="utf-8")
    assert "Embedding Retrieval Lab" in markdown and "Recall@10" in markdown and HASHING_BACKEND.label in markdown
    data = json.loads(_export(monkeypatch, tab.export_bar, tmp_path / "embedding", "json").read_text(encoding="utf-8"))
    assert data["lab"] == "embedding_retrieval" and len(data["results"]) == 1
    assert data["corpus"]["documents"] == 200 and data["results"][0]["pr_curve"]
    assert (tmp_path / "embedding.json").is_file()  # the missing suffix is added


class GatedEmbedder:
    """Hashing vectors, but the second batch waits until the test releases it."""

    is_local = True

    def __init__(self) -> None:
        from noelle.evaluation.labs.corpus import HashingEmbeddingProvider

        self.id = "gated"
        self.name = "Gated embedder"
        self.inner = HashingEmbeddingProvider("gated", 256)
        self.calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()

    def execute(self, request: Any) -> Any:
        self.calls += 1
        if self.calls == 2:
            self.entered.set()
            self.release.wait(30)
        return self.inner.execute(request)


def test_embedding_lab_cancel_mid_run_keeps_finished_backends(page: Any, qtbot: Any) -> None:
    from noelle.app.ui.widgets.labs_common import Backend
    from noelle.app.ui.widgets.labs_embedding import HASHING_BACKEND

    tab = page.embedding
    gated = GatedEmbedder()
    page.providers.register("gated", gated)
    tab.picker.add_backend(Backend("gated", "gated-256", "Gated test embedder", True))
    tab.generate_synthetic(200, 20, seed=2)
    qtbot.waitUntil(lambda: tab.corpus is not None and not tab._loading, timeout=10_000)
    tab.picker.set_checked([HASHING_BACKEND.key, "gated:gated-256"])
    tab.batch_spin.setValue(50)  # 1 query batch + 4 document batches per backend
    assert tab.run()
    qtbot.waitUntil(gated.entered.is_set, timeout=30_000)
    assert tab.run_panel.cancel_btn.isVisible() and not tab.run_panel.run_btn.isEnabled()
    assert not tab.picker.isEnabled()  # inputs are locked while the job runs
    tab.run_panel.cancel_btn.click()
    assert "Stopping" in tab.run_panel.status.text()
    gated.release.set()
    _wait_idle(qtbot, tab)

    assert tab.report is not None and tab.report.cancelled
    assert gated.calls == 2  # the batch in flight finished, no further batch started
    assert tab.table.rowCount() == 1 and tab.table.item(0, 0).text() == HASHING_BACKEND.label
    assert "cancelled" in tab.result_meta.text()
    assert "Cancelled" in tab.run_panel.status.text()
    assert tab.run_panel.run_btn.isEnabled() and tab.picker.isEnabled()


def test_cloud_backends_are_gated_and_disabled_under_local_only(page: Any, qtbot: Any,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    tab = page.embedding
    picker = tab.picker
    asked: list[list[str]] = []
    monkeypatch.setattr(picker, "confirm_cloud", lambda backends: asked.append([b.destination for b in backends])
                        or True)

    page.ctx.settings.set("privacy.local_only", True)
    page.on_activated()
    cloud_keys = [b.key for b in picker.backends if not b.is_local]
    assert "openai:text-embedding-3-small" in cloud_keys
    assert not picker.allow_cloud.isEnabled()
    item = picker.item_for("openai:text-embedding-3-small")
    assert item is not None and not item.flags() & Qt.ItemFlag.ItemIsEnabled
    assert "api.openai.com" in item.text()
    picker.allow_cloud.setChecked(True)  # even a programmatic tick is refused
    assert not picker.allow_cloud.isChecked() and not picker.cloud_allowed() and asked == []
    picker.set_checked(["openai:text-embedding-3-small"])
    assert picker.selected() == []
    assert "Local-only" in picker.hint.text()

    page.ctx.settings.set("privacy.local_only", False)
    page.on_activated()
    assert picker.allow_cloud.isEnabled()
    item = picker.item_for("openai:text-embedding-3-small")
    assert not item.flags() & Qt.ItemFlag.ItemIsEnabled  # still needs the explicit opt-in
    picker.allow_cloud.setChecked(True)
    assert asked and "api.openai.com" in asked[0]  # the confirmation names the destination
    assert picker.cloud_allowed()
    picker.set_checked(["openai:text-embedding-3-small"])
    assert [b.key for b in picker.selected()] == ["openai:text-embedding-3-small"]

    # local-only switched on after consent: the run refuses before anything is sent
    tab.generate_synthetic(60, 5)
    qtbot.waitUntil(lambda: tab.corpus is not None and not tab._loading, timeout=10_000)
    page.ctx.settings.set("privacy.local_only", True)
    assert not tab.run()
    assert not tab.run_panel.running and "not allowed" in tab.run_panel.error.message()
    assert not picker.allow_cloud.isChecked() and picker.selected() == []

    # declining the confirmation keeps cloud backends off
    page.ctx.settings.set("privacy.local_only", False)
    page.on_activated()
    monkeypatch.setattr(picker, "confirm_cloud", lambda _backends: False)
    picker.allow_cloud.setChecked(True)
    assert not picker.allow_cloud.isChecked() and not picker.cloud_allowed()


# ----------------------------------------------------------------------------- STT lab
class FakeASR:
    is_local = True

    def __init__(self) -> None:
        self.id = self.name = "fake-asr"
        self.calls = 0

    def execute(self, request: Any) -> Any:
        from noelle.providers.base import NodeResponse, TelemetryRecord

        self.calls += 1
        text = "satu dua tiga" if request.extra["condition"] == "clean" else "satu dua"
        return NodeResponse(output=text, telemetry=TelemetryRecord(latency_ms=40.0), provider_id=self.id,
                            model_id=request.model)


def test_stt_tab_runs_conditions_and_offers_the_suite(page: Any, qtbot: Any, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.ui.widgets.labs_common import Backend

    tab = page.stt
    page.tabs.setCurrentWidget(tab)
    folder = tmp_path / "clips"
    folder.mkdir()
    for stem in ("clip-1", "clip-2"):
        (folder / f"{stem}.wav").write_bytes(_tone(220.0, 0.5))
        (folder / f"{stem}.txt").write_text("satu dua tiga", encoding="utf-8")
    assert tab.load_clips(str(folder))
    assert tab.clips_table.rowCount() == 2 and "2 clip(s)" in tab.clips_info.text()
    asr = FakeASR()
    page.providers.register("fake-asr", asr)
    tab.picker.add_backend(Backend("fake-asr", "tiny", "Fake ASR", True))
    tab.picker.set_checked(["fake-asr:tiny"])
    tab.snr_edit.setText("10")
    tab.babble_check.setChecked(False)
    assert tab.run()
    _wait_idle(qtbot, tab)
    assert tab.report is not None and asr.calls == 4  # 2 clips x (clean, white@10dB)
    assert tab.table.rowCount() == 2
    assert [tab.table.item(r, 1).text() for r in range(2)] == ["clean", "white@10dB"]
    assert tab.table.item(0, 3).text() == "0.0%" and tab.table.item(1, 3).text() == "33.3%"
    assert tab.table.item(0, 7).text() != "—"  # RTF
    data = json.loads(_export(monkeypatch, tab.export_bar, tmp_path / "stt.json", "json").read_text(encoding="utf-8"))
    assert data["lab"] == "stt_robustness" and len(data["summary"]) == 2

    tab.snr_edit.setText("loud")
    assert not tab.run() and "SNR" in tab.run_panel.error.message()

    tab.generate_suite()  # texts only: no text-to-speech model is downloaded here
    assert len(tab.suite) == tab.count_spin.value()
    assert {case["category"] for case in tab.suite} <= {"numbers", "jargon", "code_switching"}
    assert tab.no_tts.isVisibleTo(tab) and not tab.synth_host.isVisibleTo(tab)
    exported = tab.export_suite(str(tmp_path / "suite.jsonl"))
    rows = [json.loads(line) for line in exported.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(tab.suite) and all("audio_path" in row for row in rows)
    assert len(tab.samples) == 2  # the loaded clips stay usable


# ----------------------------------------------------------------------------- TTS A/B lab
class ToneTTS:
    is_local = True

    def __init__(self, provider_id: str, freq: float) -> None:
        self.id = self.name = provider_id
        self.freq = freq

    def execute(self, request: Any) -> Any:
        from noelle.providers.base import NodeResponse, TelemetryRecord

        return NodeResponse(output=_tone(self.freq), telemetry=TelemetryRecord(latency_ms=30.0),
                            provider_id=self.id, model_id=request.model)


def test_tts_tab_blind_pairs_votes_and_metrics(page: Any, qtbot: Any, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.ui.widgets.labs_common import Backend
    from noelle.evaluation.labs.audio_ab_lab import ABSession

    tab = page.tts
    page.tabs.setCurrentWidget(tab)
    page.providers.register("tone-low", ToneTTS("tone-low", 300.0))
    page.providers.register("tone-high", ToneTTS("tone-high", 2500.0))
    tab.picker.add_backend(Backend("tone-low", "v1", "Low voice", True))
    tab.picker.add_backend(Backend("tone-high", "v1", "High voice", True))
    tab.count_spin.setValue(3)
    tab.fill_sentences()
    assert len(tab.sentence_list()) == 3
    tab.picker.set_checked(["tone-low:v1"])
    assert not tab.run_panel.run_btn.isEnabled()  # exactly two systems are needed
    tab.picker.set_checked(["tone-low:v1", "tone-high:v1"])
    assert tab.run_panel.run_btn.isEnabled()
    tab.seed_override = 7
    assert tab.run()
    _wait_idle(qtbot, tab)
    session = tab.session
    assert session is not None and len(session.trials) == 3 and Path(session.path).is_file()
    assert tab.trial_label.text() == "Pair 1 of 3"
    assert tab.clip_path("A").is_file() and tab.clip_path("B").is_file()

    def assert_blind() -> None:
        visible = tab.vote_state.text() + tab.summary_note.text()
        assert "Low voice" not in visible and "High voice" not in visible
        assert tab.metrics.isHidden() and tab.summary.isHidden()
        assert not tab.export_bar.md_btn.isEnabled() and not tab.export_bar.json_btn.isEnabled()
        assert tab.reveal_btn.isEnabled() and not tab.revealed

    assert_blind()
    tab.score_a.setCurrentIndex(tab.score_a.findData(4))
    assert tab.vote("A")
    assert_blind()  # one vote must not reveal the systems: the listener would recognise them later
    assert "Vote recorded: A" in tab.vote_state.text() and "1 of 3" in tab.summary_note.text()
    trial = session.trials[0]
    stored = ABSession.load(session.path)  # every vote is saved immediately
    assert stored.trials[0].vote == "A" and stored.trials[0].scores == {trial.system_key("A"): 4}

    tab._next()
    assert tab.trial_label.text() == "Pair 2 of 3" and tab.score_a.currentData() is None
    tab.vote("same")
    assert_blind()
    tab._next()
    tab.vote("B")  # the last pair: everything is revealed
    assert tab.revealed and not tab.reveal_btn.isEnabled()
    assert not tab.metrics.isHidden() and not tab.summary.isHidden()
    assert "Low voice" in tab.vote_state.text() and "High voice" in tab.vote_state.text()
    rows = {tab.metrics.item(r, 0).text(): (tab.metrics.item(r, 1).text(), tab.metrics.item(r, 2).text())
            for r in range(tab.metrics.rowCount())}
    assert set(rows["System"]) == {"Low voice", "High voice"}
    assert rows["Output sample rate"] == ("16,000 Hz", "16,000 Hz")
    assert rows["Spectral bandwidth"][0].endswith("Hz") and rows["Audio length"][0] == "0.25 s"
    assert rows["Generation latency"][0] == "30.0 ms"
    tab._previous()
    tab._previous()
    winner_label = (session.system_x if trial.winner == "x" else session.system_y)["label"]
    assert winner_label in tab.vote_state.text() and not tab.metrics.isHidden()
    summary = {tab.summary.item(r, 0).text(): tab.summary.item(r, 1).text() for r in range(tab.summary.rowCount())}
    assert set(summary) == {"Low voice", "High voice"} and sum(int(v) for v in summary.values()) == 2
    markdown = _export(monkeypatch, tab.export_bar, tmp_path / "ab.md", "md").read_text(encoding="utf-8")
    assert "TTS A/B Lab" in markdown and "Win rate" in markdown and "Clip acoustics" in markdown


def test_tts_tab_finish_and_reveal_early(page: Any, qtbot: Any) -> None:
    from noelle.app.ui.widgets.labs_common import Backend

    tab = page.tts
    page.providers.register("tone-a", ToneTTS("tone-a", 400.0))
    page.providers.register("tone-b", ToneTTS("tone-b", 1800.0))
    tab.picker.add_backend(Backend("tone-a", "v1", "Voice A1", True))
    tab.picker.add_backend(Backend("tone-b", "v1", "Voice B1", True))
    tab.picker.set_checked(["tone-a:v1", "tone-b:v1"])
    tab.sentences.setPlainText("Satu.\nDua.\nTiga.")
    assert tab.run()
    _wait_idle(qtbot, tab)
    tab.vote("A")
    assert not tab.revealed and tab.summary.isHidden()
    tab.reveal()
    assert tab.revealed and not tab.summary.isHidden() and tab.export_bar.md_btn.isEnabled()
    assert "Voice A1" in tab.vote_state.text() or "Voice B1" in tab.vote_state.text()


# ----------------------------------------------------------------------------- vision lab
class FakeVision:
    is_local = True

    def __init__(self) -> None:
        self.id = self.name = "fake-vision"

    def execute(self, request: Any) -> Any:
        from noelle.providers.base import NodeResponse, TelemetryRecord

        answer = json.dumps({"invoice_number": "INV-001", "total": 1250000, "vendor": "Toko Maju"})
        return NodeResponse(output=answer, telemetry=TelemetryRecord(latency_ms=120.0), provider_id=self.id,
                            model_id=request.model)


def test_vision_tab_scores_fields(page: Any, qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.ui.widgets.labs_common import Backend

    tab = page.vision
    page.tabs.setCurrentWidget(tab)
    folder = tmp_path / "invoices"
    folder.mkdir()
    for stem in ("inv-a", "inv-b"):
        (folder / f"{stem}.png").write_bytes(b"\x89PNG\r\n\x1a\nnot-a-real-image")
        (folder / f"{stem}.json").write_text(json.dumps({"invoice_number": "INV-001", "total": "Rp 1.250.000",
                                                         "date": "2026-01-31"}), encoding="utf-8")
    assert tab.load_cases(str(folder)) and "2 image(s)" in tab.cases_info.text()
    page.providers.register("fake-vision", FakeVision())
    tab.picker.add_backend(Backend("fake-vision", "vlm", "Fake VLM", True))
    tab.picker.set_checked(["fake-vision:vlm"])
    tab.schema_edit.setPlainText("{not json")
    assert not tab.run() and "schema" in tab.run_panel.error.message()
    tab.schema_edit.setPlainText("")
    assert tab.run()
    _wait_idle(qtbot, tab)
    assert tab.table.rowCount() == 1
    headers = [tab.table.horizontalHeaderItem(c).text() for c in range(tab.table.columnCount())]
    row = {h: tab.table.item(0, c).text() for c, h in enumerate(headers)}
    assert row["Field accuracy (exact)"] == "66.7%"  # invoice number and total right, date missing
    assert row["Numeric fidelity"] == "100.0%" and row["Missing fields"] == "2" and row["Extra fields"] == "2"
    assert tab.fields.rowCount() == 2 * 4  # 3 truth fields + 1 extra per image
    data = json.loads(_export(monkeypatch, tab.export_bar, tmp_path / "v.json", "json").read_text(encoding="utf-8"))
    assert data["lab"] == "vision_extraction" and data["summary"][0]["field_accuracy"] == pytest.approx(2 / 3)
