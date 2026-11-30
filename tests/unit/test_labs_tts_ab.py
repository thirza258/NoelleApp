"""TTS A/B Lab: blind order, preference capture, win rate and JSON persistence under NOELLE_HOME."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from noelle.evaluation.generators.tts_generator import generate_tts_suite
from noelle.evaluation.labs.audio_ab_lab import ABSession, AudioABLab, audio_extension, list_sessions
from noelle.evaluation.labs.common import LabConsentError, ModelTarget, write_report
from noelle.providers.base import NodeResponse, TelemetryRecord


class FakeTTS:
    def __init__(self, provider_id: str, marker: bytes, *, local: bool = True, fail: bool = False) -> None:
        self.id = provider_id
        self.name = provider_id
        self.is_local = local
        self.marker = marker
        self.fail = fail
        self.texts: list[str] = []

    def execute(self, request: Any) -> NodeResponse:
        self.texts.append(request.prompt)
        if self.fail:
            return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=1.0), provider_id=self.id,
                                model_id=request.model, is_error=True, error_message="voice not installed")
        audio = b"RIFF\x00\x00\x00\x00WAVE" + self.marker
        return NodeResponse(output=audio, telemetry=TelemetryRecord(latency_ms=300.0, audio_duration_s=1.5,
                                                                    cost_usd=0.0 if self.is_local else 0.001),
                            provider_id=self.id, model_id=request.model)


def test_blind_session_records_preferences_and_persists(isolated_noelle_home: Path, tmp_path: Path) -> None:
    providers = {"tts-x": FakeTTS("tts-x", b"X"), "tts-y": FakeTTS("tts-y", b"Y")}
    lab = AudioABLab(provider_lookup=providers.get)
    sentences = [case.text for case in generate_tts_suite(count=4)]
    events: list[dict[str, Any]] = []
    session = lab.create_session(sentences, ModelTarget("tts-x", "speecht5", "SpeechT5"),
                                 ModelTarget("tts-y", "kokoro", "Kokoro"), seed=1, progress=events.append)
    assert [t.text for t in session.trials] == sentences and events[-1]["done"] == 4
    assert len({t.x_is_a for t in session.trials}) == 2  # both presentation orders occur for this seed
    for trial in session.trials:
        assert (trial.presented("A") is trial.candidate_x) == trial.x_is_a
        assert trial.presented("A").audio_bytes.endswith(b"X" if trial.x_is_a else b"Y")
    # the listener prefers system X three times (whatever slot it was in) and calls one a tie
    for index, trial in enumerate(session.trials[:3]):
        assert session.record(index, "A" if trial.x_is_a else "B") == "x"
    assert session.record(3, "same") == "tie"
    summary = session.aggregate()
    assert summary["x"]["wins"] == 3 and summary["y"]["wins"] == 0 and summary["ties"] == 1
    assert summary["x"]["win_rate"] == 1.0 and summary["y"]["win_rate"] == 0.0
    assert summary["x"]["preference_score"] == pytest.approx(3.5 / 4)
    assert summary["x"]["rtf_mean"] == pytest.approx(0.2)

    path = session.save()
    assert path == isolated_noelle_home / "projects" / "labs" / "tts_ab" / session.session_id / "session.json"
    assert (path.parent / session.trials[0].audio_files["x"]).read_bytes().endswith(b"X")
    assert list_sessions() == [path]
    loaded = ABSession.load(path)
    assert [t.winner for t in loaded.trials] == ["x", "x", "x", "tie"]
    assert loaded.trials[0].candidate_y.audio_bytes.endswith(b"Y")
    assert loaded.aggregate()["x"]["wins"] == 3

    markdown = write_report(tmp_path / "ab.md", session).read_text(encoding="utf-8")
    assert "Win rate" in markdown and "SpeechT5" in markdown and "100.0%" in markdown
    with pytest.raises(ValueError):
        session.record(0, "C")


def test_consent_errors_and_extension_sniffing() -> None:
    providers = {"local": FakeTTS("local", b"L"), "cloud": FakeTTS("cloud", b"C", local=False),
                 "broken": FakeTTS("broken", b"", fail=True)}
    lab = AudioABLab(provider_lookup=providers.get)
    with pytest.raises(LabConsentError):
        lab.create_session(["halo"], ModelTarget("local", "a"), ModelTarget("cloud", "tts-1"))
    assert providers["cloud"].texts == []
    a, b = lab.synthesize_pair("halo", "local", "a", "broken", "b")
    assert a.audio_bytes and b.audio_bytes == b"" and b.error == "voice not installed"
    session = lab.create_session(["satu", "dua"], ModelTarget("local", "a"), ModelTarget("cloud", "tts-1"),
                                 allow_cloud=True)
    assert session.aggregate()["y"]["cost_usd"] == pytest.approx(0.002)
    assert audio_extension(b"RIFF....WAVE") == ".wav"
    assert audio_extension(b"ID3\x03") == ".mp3"
    assert audio_extension(b"OggS") == ".ogg"
