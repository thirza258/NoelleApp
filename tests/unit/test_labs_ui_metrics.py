"""Pure helpers added for the Labs page: precision-recall points, similarity histogram, spectral features,
listener scores and the STT folder loader."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from noelle.evaluation.labs.audio_ab_lab import (
    ABSession,
    AudioABLab,
    acoustic_metrics,
    spectral_features,
)
from noelle.evaluation.labs.common import LabInputError, ModelTarget, write_report
from noelle.evaluation.labs.corpus import HashingEmbeddingProvider, synthetic_corpus
from noelle.evaluation.labs.embedding_lab import (
    EmbeddingEvaluationLab,
    precision_recall_points,
    retrieval_metrics,
    similarity_histogram,
)
from noelle.evaluation.labs.stt_lab import STTRobustnessLab, read_audio
from noelle.providers.base import NodeResponse, TelemetryRecord


def _wav(samples: np.ndarray, rate: int) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


# ------------------------------------------------------------------ embedding lab
def test_precision_recall_points_by_hand() -> None:
    ranks = [[1], [3], [2, 4]]
    points = precision_recall_points(ranks, [3, 1, 4])
    assert [p["k"] for p in points] == [1, 3, 4]  # sorted by cut-off
    metrics = retrieval_metrics(ranks, [1, 3, 4])
    for point in points:
        assert point["recall"] == pytest.approx(metrics["recall"][point["k"]], abs=1e-4)
        assert point["precision"] == pytest.approx(metrics["precision"][point["k"]], abs=1e-4)
    assert points[0] == {"k": 1, "recall": pytest.approx(1 / 3, abs=1e-4), "precision": pytest.approx(1 / 3, abs=1e-4)}
    assert points[-1]["recall"] == pytest.approx(1.0)  # every relevant document is within rank 4
    assert [p["recall"] for p in points] == sorted(p["recall"] for p in points)
    assert precision_recall_points([], [1, 5]) == [{"k": 1, "recall": 0.0, "precision": 0.0},
                                                    {"k": 5, "recall": 0.0, "precision": 0.0}]


def test_similarity_histogram_bins_counts_and_means() -> None:
    hist = similarity_histogram([0.95, 0.9, 1.0, 1.7], [0.1, -0.2, float("nan"), -3.0], bins=4)
    assert hist["edges"] == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert hist["relevant"] == [0, 0, 0, 4]  # 1.0 and the out-of-range 1.7 land in the last bin
    assert hist["non_relevant"] == [1, 1, 1, 0]  # -3.0 clamps into the first bin, NaN is ignored
    assert hist["relevant_count"] == 4 and hist["non_relevant_count"] == 3
    assert hist["relevant_mean"] == pytest.approx((0.95 + 0.9 + 1.0 + 1.7) / 4)
    assert hist["non_relevant_mean"] == pytest.approx((0.1 - 0.2 - 3.0) / 3)
    empty = similarity_histogram([], [])
    assert len(empty["edges"]) == 41 and sum(empty["relevant"]) == 0 and empty["relevant_mean"] is None
    with pytest.raises(ValueError):
        similarity_histogram([0.1], [0.2], low=1.0, high=1.0)


def test_benchmark_reports_pr_curve_and_top1_similarity(tmp_path: Path) -> None:
    corpus = synthetic_corpus(300, 30, seed=2)
    provider = HashingEmbeddingProvider(dimension=1024)
    lab = EmbeddingEvaluationLab(batch_size=100, provider_lookup=lambda _pid: provider, power_monitor=None)
    lab.set_corpus(corpus)
    report = lab.compare([ModelTarget("hashing", "hashing-1024", "Hashing")], (1, 10))
    (result,) = report.results
    assert [p["k"] for p in result.pr_curve] == sorted(result.recall_curve)
    for point in result.pr_curve:
        assert point["recall"] == pytest.approx(result.recall_curve[point["k"]], abs=1e-4)
    by_k = {p["k"]: p for p in result.pr_curve}
    assert by_k[1]["precision"] == pytest.approx(result.precision_at_k[1], abs=1e-4)
    sim = result.similarity
    assert sim["relevant_count"] + sim["non_relevant_count"] == 30
    assert sum(sim["relevant"]) == sim["relevant_count"] and sum(sim["non_relevant"]) == sim["non_relevant_count"]
    assert sim["relevant_count"] / 30 == pytest.approx(result.hit_rate_at_k[1], abs=1e-4)  # top-1 relevant = hit@1

    data = json.loads(write_report(tmp_path / "e.json", report).read_text(encoding="utf-8"))
    assert data["results"][0]["pr_curve"][0]["k"] == 1 and "similarity" in data["results"][0]
    markdown = write_report(tmp_path / "e.md", report).read_text(encoding="utf-8")
    assert "Precision–recall by cut-off K" in markdown and "Top-1 cosine similarity" in markdown


# ------------------------------------------------------------------ TTS A/B lab
def test_spectral_features_of_a_sine_and_white_noise() -> None:
    rate = 16000
    t = np.arange(rate) / rate
    sine = spectral_features(0.5 * np.sin(2 * np.pi * 1000.0 * t), rate)
    assert sine["centroid_hz"] == pytest.approx(1000.0, rel=0.05)
    assert sine["bandwidth_hz"] is not None and sine["bandwidth_hz"] < 200.0
    noise = spectral_features(np.random.default_rng(0).standard_normal(rate * 2) * 0.1, rate)
    assert noise["centroid_hz"] == pytest.approx(rate / 4, rel=0.05)  # flat spectrum over [0, rate / 2]
    assert noise["bandwidth_hz"] == pytest.approx((rate / 2) / np.sqrt(12), rel=0.1)  # std of a uniform band
    # leading silence does not drag the means down
    padded = spectral_features(np.concatenate([np.zeros(rate), 0.5 * np.sin(2 * np.pi * 1000.0 * t)]), rate)
    assert padded["centroid_hz"] == pytest.approx(1000.0, rel=0.05)
    assert spectral_features(np.zeros(4000), rate) == {"centroid_hz": None, "bandwidth_hz": None}
    assert spectral_features([], rate) == {"centroid_hz": None, "bandwidth_hz": None}


def test_acoustic_metrics_decode_wav_and_tolerate_other_bytes() -> None:
    rate = 22050
    t = np.arange(rate // 2) / rate
    metrics = acoustic_metrics(_wav(0.4 * np.sin(2 * np.pi * 440.0 * t), rate))
    assert metrics["sample_rate"] == rate and metrics["duration_s"] == pytest.approx(0.5, abs=0.01)
    assert metrics["centroid_hz"] == pytest.approx(440.0, rel=0.08) and metrics["bandwidth_hz"] > 0
    assert acoustic_metrics(b"") == {}
    assert acoustic_metrics(b"RIFF\x00\x00\x00\x00WAVEnot-audio") == {}
    samples, decoded_rate = read_audio(_wav(np.zeros(100), 8000))
    assert decoded_rate == 8000 and samples.shape == (100,)


class ToneTTS:
    def __init__(self, provider_id: str, freq: float) -> None:
        self.id = self.name = provider_id
        self.is_local = True
        self.freq = freq

    def execute(self, request: Any) -> NodeResponse:
        rate = 16000
        t = np.arange(rate // 4) / rate
        audio = _wav(0.3 * np.sin(2 * np.pi * self.freq * t), rate)
        return NodeResponse(output=audio, telemetry=TelemetryRecord(latency_ms=50.0), provider_id=self.id,
                            model_id=request.model)


def test_session_scores_acoustics_and_reload(isolated_noelle_home: Path, tmp_path: Path) -> None:
    providers = {"low": ToneTTS("low", 300.0), "high": ToneTTS("high", 3000.0)}
    lab = AudioABLab(provider_lookup=providers.get)
    session = lab.create_session(["one", "two"], ModelTarget("low", "m", "Low"), ModelTarget("high", "m", "High"),
                                 seed=4)
    first = session.trials[0]
    assert first.candidate_x.acoustics["sample_rate"] == 16000
    assert first.candidate_x.acoustics["centroid_hz"] < first.candidate_y.acoustics["centroid_hz"]
    # the provider reported no duration: the decoded length gives the real-time factor
    assert first.candidate_x.audio_duration_s == pytest.approx(0.25)
    assert first.candidate_x.real_time_factor == pytest.approx(0.05 / 0.25)

    slot_of_x = "A" if first.x_is_a else "B"
    other = "B" if slot_of_x == "A" else "A"
    assert session.record(0, slot_of_x, scores={slot_of_x: 5, other: 2}) == "x"
    assert first.scores == {"x": 5, "y": 2}
    session.record(1, "same", scores={"A": 3, "B": None})
    summary = session.aggregate()
    assert summary["x"]["scored"] + summary["y"]["scored"] == 3
    assert summary["x"]["mean_score"] == pytest.approx((5 + (3 if session.trials[1].x_is_a else 0))
                                                       / (2 if session.trials[1].x_is_a else 1))
    with pytest.raises(ValueError):
        session.record(0, "A", scores={"A": 9})
    assert first.scores == {"x": 5, "y": 2}  # a rejected vote changes nothing

    path = session.save()
    loaded = ABSession.load(path)
    assert loaded.trials[0].scores == {"x": 5, "y": 2}
    assert loaded.trials[0].candidate_y.acoustics == first.candidate_y.acoustics
    markdown = write_report(tmp_path / "ab.md", loaded).read_text(encoding="utf-8")
    assert "Listener scores (1-5)" in markdown and "Clip acoustics" in markdown and "16,000 Hz" in markdown


# ------------------------------------------------------------------ STT lab
def test_stt_folder_pairs_audio_with_transcripts(tmp_path: Path) -> None:
    folder = tmp_path / "clips"
    folder.mkdir()
    for stem, text in (("b-clip", "dua tiga"), ("a-clip", "satu")):
        (folder / f"{stem}.wav").write_bytes(_wav(np.zeros(1600), 16000))
        (folder / f"{stem}.txt").write_text(text + "\n", encoding="utf-8")
    (folder / "orphan.wav").write_bytes(_wav(np.zeros(1600), 16000))  # no transcript: skipped
    (folder / "notes.md").write_text("ignored", encoding="utf-8")
    lab = STTRobustnessLab()
    assert lab.load_folder(folder) == 2
    assert [(s.sample_id, s.reference) for s in lab.samples] == [("a-clip", "satu"), ("b-clip", "dua tiga")]
    with pytest.raises(LabInputError):
        STTRobustnessLab().load_folder(tmp_path)  # no pairs at all
    with pytest.raises(LabInputError):
        STTRobustnessLab().load_folder(tmp_path / "missing")
