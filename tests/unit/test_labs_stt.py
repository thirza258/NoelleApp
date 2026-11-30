"""STT Robustness Lab: WER/CER per noise condition with a fake ASR provider."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from noelle.evaluation.labs import stt_lab
from noelle.evaluation.labs.common import LabConsentError, ModelTarget, write_report
from noelle.providers.base import NodeResponse, TelemetryRecord

REFERENCES = {"clip-1": "satu dua tiga empat lima", "clip-2": "kecerdasan buatan lokal itu cepat"}
# condition -> what the "noisy" fake model hears for clip-1 / clip-2
NOISY_TRANSCRIPTS = {
    "clean": REFERENCES,
    "white@20dB": {"clip-1": "satu dua tiga empat enam", "clip-2": "kecerdasan buatan lokal itu cepat"},
    "white@5dB": {"clip-1": "satu dua empat lima", "clip-2": "kecerdasan buatan itu cepat"},
    "babble@5dB": {"clip-1": "satu tiga lima", "clip-2": "buatan cepat sekali"},
}


class FakeASR:
    def __init__(self, provider_id: str, *, perfect: bool = False, local: bool = True) -> None:
        self.id = provider_id
        self.name = provider_id
        self.is_local = local
        self.perfect = perfect
        self.audio_hashes: dict[tuple[str, str], str] = {}

    def execute(self, request: Any) -> NodeResponse:
        sample, condition = request.extra["sample_id"], request.extra["condition"]
        with wave.open(io.BytesIO(request.audio_bytes), "rb") as handle:
            assert handle.getnframes() > 0 and handle.getsampwidth() == 2
        self.audio_hashes[(sample, condition)] = hashlib.sha256(request.audio_bytes).hexdigest()
        text = REFERENCES[sample] if self.perfect else NOISY_TRANSCRIPTS[condition][sample]
        return NodeResponse(output=text, telemetry=TelemetryRecord(latency_ms=250.0, cost_usd=0.0),
                            provider_id=self.id, model_id=request.model)


def _tone(seconds: float = 1.0, rate: int = 16000, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)
    return (0.4 * envelope * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _manifest(tmp_path: Path) -> Path:
    rows = []
    for index, clip in enumerate(REFERENCES, start=1):
        path = tmp_path / f"{clip}.wav"
        path.write_bytes(stt_lab.wav_bytes(_tone(1.0 + 0.5 * index, freq=180.0 * index), 16000))
        rows.append({"id": clip, "audio_path": path.name, "text": REFERENCES[clip]})
    manifest = tmp_path / "clips.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return manifest


def _lab(providers: dict[str, Any], conditions: str = "clean, white@20, white@5, babble@5") -> stt_lab.STTRobustnessLab:
    return stt_lab.STTRobustnessLab(stt_lab.parse_conditions(conditions), seed=11, provider_lookup=providers.get,
                                    power_monitor=None)


def test_wer_cer_per_noise_condition(tmp_path: Path) -> None:
    noisy, perfect = FakeASR("asr-noisy"), FakeASR("asr-perfect", perfect=True)
    lab = _lab({"asr-noisy": noisy, "asr-perfect": perfect})
    assert lab.load_manifest(_manifest(tmp_path)) == 2
    events: list[dict[str, Any]] = []
    report = lab.run([ModelTarget("asr-noisy", "whisper-small", "Noisy"), ModelTarget("asr-perfect", "whisper-large")],
                     progress=events.append)
    assert len(report.cases) == 2 * 2 * 4 and events[-1]["done"] == 16 and not report.cancelled
    rows = {(r["model"], r["condition"]): r for r in report.rows()}
    assert rows[("Noisy", "clean")]["wer"] == 0.0
    assert rows[("Noisy", "white@20dB")]["wer"] == pytest.approx((0.2 + 0.0) / 2)
    assert rows[("Noisy", "white@5dB")]["wer"] == pytest.approx((0.2 + 0.2) / 2)
    # corpus WER: (1 + 1) edits over 5 + 5 reference words
    assert rows[("Noisy", "white@5dB")]["corpus_wer"] == pytest.approx(2 / 10)
    assert rows[("Noisy", "babble@5dB")]["wer"] > rows[("Noisy", "white@5dB")]["wer"]
    assert rows[("Noisy", "babble@5dB")]["cer"] > 0
    assert all(rows[("asr-perfect:whisper-large", c)]["wer"] == 0.0 for c in report.conditions)
    assert rows[("Noisy", "clean")]["rtf"] == pytest.approx(0.25 / ((1.5 + 2.0) / 2), rel=0.2)
    # identical audio for every model, different audio per condition
    assert noisy.audio_hashes == perfect.audio_hashes
    assert len({noisy.audio_hashes[("clip-1", c)] for c in report.conditions}) == 4

    markdown = write_report(tmp_path / "stt.md", report).read_text(encoding="utf-8")
    assert "WER by condition" in markdown and "babble@5dB" in markdown
    data = json.loads(write_report(tmp_path / "stt.json", report).read_text(encoding="utf-8"))
    assert len(data["summary"]) == 8 and data["cases"][0]["hypothesis"]


def test_noise_hits_the_requested_snr_and_is_seeded() -> None:
    # speech-like (aperiodic) signal: shifted copies are uncorrelated with it, as with real speech
    t = np.arange(32000) / 16000
    clean = (0.2 * np.random.default_rng(5).standard_normal(32000) * (0.5 + 0.5 * np.sin(2 * np.pi * 2 * t)))
    clean = clean.astype(np.float32)
    for kind in ("white", "babble"):
        for snr in (20.0, 10.0, 0.0):
            noisy = stt_lab.add_noise(clean, stt_lab.NoiseCondition(kind, snr), np.random.default_rng([3, 1]))
            assert noisy.shape == clean.shape and float(np.max(np.abs(noisy))) <= 1.0
            assert stt_lab.measured_snr_db(clean, noisy) == pytest.approx(snr, abs=0.5)
    a = stt_lab.add_noise(clean, stt_lab.NoiseCondition("white", 5.0), np.random.default_rng([7, 0, 1]))
    b = stt_lab.add_noise(clean, stt_lab.NoiseCondition("white", 5.0), np.random.default_rng([7, 0, 1]))
    assert np.array_equal(a, b)
    assert np.array_equal(stt_lab.add_noise(clean, stt_lab.CLEAN, np.random.default_rng(0)), clean)


def test_conditions_parsing_and_wav_round_trip(tmp_path: Path) -> None:
    names = [c.name for c in stt_lab.parse_conditions("clean, white@10, babble@5dB")]
    assert names == ["clean", "white@10dB", "babble@5dB"]
    with pytest.raises(ValueError):
        stt_lab.parse_conditions("pink@3")
    assert [c.name for c in stt_lab.default_conditions((10,), ("white",))] == ["clean", "white@10dB"]

    stereo = tmp_path / "stereo.wav"
    frames = (np.stack([_tone(0.2), -_tone(0.2) * 0], axis=1) * 32767).astype("<i2")
    with wave.open(str(stereo), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(frames.tobytes())
    samples, rate = stt_lab.read_audio(stereo)
    assert rate == 8000 and samples.ndim == 1 and samples.shape[0] == frames.shape[0]


def test_cancel_consent_and_bad_manifest(tmp_path: Path) -> None:
    noisy = FakeASR("asr-noisy")
    lab = _lab({"asr-noisy": noisy, "asr-cloud": FakeASR("asr-cloud", local=False)})
    lab.load_manifest(_manifest(tmp_path))
    cancel = threading.Event()

    def progress(event: dict[str, Any]) -> None:
        if event["done"] == 3:
            cancel.set()

    report = lab.run([ModelTarget("asr-noisy", "m")], progress=progress, cancel=cancel)
    assert report.cancelled and len(report.cases) == 3
    with pytest.raises(LabConsentError):
        lab.run([ModelTarget("asr-cloud", "whisper-1")])
    assert len(lab.run([ModelTarget("asr-cloud", "whisper-1")], allow_cloud=True).cases) == 8

    from noelle.evaluation.labs.common import LabInputError

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x", "audio_path": "missing.wav", "text": "halo"}) + "\n", encoding="utf-8")
    with pytest.raises(LabInputError, match="not found"):
        _lab({}).load_manifest(bad)


def test_in_memory_samples_and_provider_errors() -> None:
    class Broken:
        id = name = "broken"
        is_local = True

        def execute(self, request: Any) -> NodeResponse:
            return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=1.0), provider_id="broken",
                                model_id=request.model, is_error=True, error_message="model not loaded")

    lab = stt_lab.STTRobustnessLab([stt_lab.CLEAN], provider_lookup={"broken": Broken()}.get, power_monitor=None)
    lab.add_sample("mem", "halo dunia", samples=_tone(0.3), sample_rate=16000)
    report = lab.run([ModelTarget("broken", "m")])
    assert report.cases[0].error == "model not loaded"
    assert report.rows()[0]["errors"] == 1 and report.rows()[0]["wer"] is None
