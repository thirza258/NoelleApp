"""Speech Recognition (STT) Robustness Lab (PRD §5.2).

Every model transcribes the same clips under several acoustic conditions: the clean recording
and noise-augmented variants at configurable signal-to-noise ratios. Noise is generated with
numpy at the clip's own sample rate (no resampling):

* ``white``  Gaussian white noise;
* ``babble`` speech-shaped noise: several reversed / time-shifted copies of the clip itself summed,
  which mimics overlapping talkers without needing another recording.

The noise for (clip, condition) is seeded, so every model hears identical audio. WER and CER come
from :func:`noelle.evaluation.generators.stt_generator.calculate_wer`; the report gives per-clip
values, their means and the corpus-level rates (total edits / total reference words).

Models are evaluated one after another so a local runtime loads each model once.
"""

from __future__ import annotations

import csv
import io
import json
import re
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from noelle.app.i18n import tr
from noelle.evaluation import stats
from noelle.evaluation.generators.stt_generator import calculate_wer, character_edits
from noelle.evaluation.labs.common import (
    LabCancelled,
    LabInputError,
    ModelTarget,
    ProgressFn,
    check_cancel,
    default_power_monitor,
    emit,
    ensure_consent,
    md_table,
    require_numpy,
    resolve_provider,
    timed_call,
)
from noelle.providers.base import Modality, NodeRequest

NOISE_KINDS = ("white", "babble")
AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".mp3")  # WAV natively, the others through soundfile


@dataclass(frozen=True)
class NoiseCondition:
    kind: str  # clean | white | babble
    snr_db: float | None = None

    @property
    def name(self) -> str:
        return "clean" if self.kind == "clean" else f"{self.kind}@{self.snr_db:g}dB"


CLEAN = NoiseCondition("clean")


def condition_label(name: str) -> str:
    """A condition name (``clean``, ``white@10dB``) in the UI language; the name itself is data and never changes."""
    if name == "clean":
        return tr("stt_lab.condition_clean", "clean")
    match = re.fullmatch(r"(white|babble)@(.+)dB", name)
    if match is None:
        return name
    if match.group(1) == "white":
        return tr("stt_lab.condition_white", "white@{snr}dB", snr=match.group(2))
    return tr("stt_lab.condition_babble", "babble@{snr}dB", snr=match.group(2))


def default_conditions(snr_levels: Iterable[float] = (20.0, 10.0, 5.0),
                       kinds: Iterable[str] = NOISE_KINDS) -> list[NoiseCondition]:
    conditions = [CLEAN]
    for kind in kinds:
        if kind not in NOISE_KINDS:
            raise ValueError(f"unknown noise kind '{kind}' (use: {', '.join(NOISE_KINDS)})")
        conditions.extend(NoiseCondition(kind, float(snr)) for snr in snr_levels)
    return conditions


def parse_conditions(text: str) -> list[NoiseCondition]:
    """``"clean, white@10, babble@5dB"`` -> conditions."""
    conditions: list[NoiseCondition] = []
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        if part.lower() == "clean":
            conditions.append(CLEAN)
            continue
        match = re.fullmatch(r"(white|babble)@(-?\d+(?:\.\d+)?)(?:db)?", part.lower())
        if not match:
            raise ValueError(f"invalid noise condition '{part}'; use clean, white@10 or babble@5")
        conditions.append(NoiseCondition(match.group(1), float(match.group(2))))
    return conditions or [CLEAN]


# ============================================================================
# audio helpers (stdlib wave; soundfile only as a fallback for other formats)
# ============================================================================


def read_audio(path: str | Path | bytes) -> tuple[Any, int]:
    """Mono float32 samples in [-1, 1] and the sample rate of an audio file (a path, or the file's bytes)."""
    np = require_numpy("The STT Lab")
    in_memory = isinstance(path, (bytes, bytearray, memoryview))
    file = Path("audio") if in_memory else Path(path)  # type: ignore[arg-type]

    def source() -> Any:
        return io.BytesIO(bytes(path)) if in_memory else str(file)  # type: ignore[arg-type]

    try:
        with wave.open(source(), "rb") as handle:
            channels, width, rate = handle.getnchannels(), handle.getsampwidth(), handle.getframerate()
            frames = handle.readframes(handle.getnframes())
        if width == 1:
            data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 3:
            raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            ints = (raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8)
                    | (raw[:, 2].astype(np.int32) << 16))
            ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
            data = ints.astype(np.float32) / float(1 << 23)
        elif width == 4:
            data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / float(1 << 31)
        else:
            raise LabInputError(tr("stt_lab.unsupported_sample_width", "{file}: unsupported WAV sample width {width}",
                                   file=file.name, width=width))
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return data.astype(np.float32), int(rate)
    except (wave.Error, EOFError):
        pass  # not PCM WAV: try libsndfile below
    except OSError as exc:
        raise LabInputError(tr("labs_engine_common.cannot_read", "cannot read {path}: {error}", path=file,
                               error=exc)) from exc
    try:
        import soundfile as sf
    except ImportError as exc:
        raise LabInputError(tr("stt_lab.only_pcm_wav", "{file}: only PCM WAV is supported without the soundfile "
                               "package", file=file.name)) from exc
    try:
        data, rate = sf.read(source(), dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001 - libsndfile raises its own error types
        raise LabInputError(tr("stt_lab.cannot_decode", "cannot decode {file}: {error}", file=file.name,
                               error=exc)) from exc
    return data.mean(axis=1).astype(np.float32), int(rate)


def wav_bytes(samples: Any, sample_rate: int) -> bytes:
    """16-bit PCM mono WAV bytes (clipped to [-1, 1])."""
    np = require_numpy("The STT Lab")
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def babble_noise(signal: Any, rng: Any, talkers: int = 6) -> Any:
    """Speech-shaped noise from shifted (and sometimes reversed) copies of ``signal``."""
    np = require_numpy("The STT Lab")
    n = signal.shape[0]
    noise = np.zeros(n, dtype=np.float64)
    if n == 0:
        return noise
    for _ in range(max(1, int(talkers))):
        voice = signal[::-1] if rng.random() < 0.5 else signal
        noise += np.roll(voice, int(rng.integers(0, n)))
    return noise


def add_noise(signal: Any, condition: NoiseCondition, rng: Any) -> Any:
    """``signal`` mixed with ``condition`` noise at its SNR (peak-normalized if it would clip)."""
    np = require_numpy("The STT Lab")
    clean = np.asarray(signal, dtype=np.float64)
    if condition.kind == "clean" or clean.size == 0:
        return clean.astype(np.float32)
    power = float(np.mean(clean ** 2))
    if power <= 0.0:
        return clean.astype(np.float32)
    if condition.kind == "white":
        noise = rng.standard_normal(clean.shape[0])
    elif condition.kind == "babble":
        noise = babble_noise(clean, rng)
    else:
        raise ValueError(f"unknown noise kind '{condition.kind}'")
    noise_power = float(np.mean(noise ** 2))
    if noise_power <= 0.0:
        return clean.astype(np.float32)
    target = power / (10.0 ** (float(condition.snr_db or 0.0) / 10.0))
    mixed = clean + noise * np.sqrt(target / noise_power)
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed /= peak  # scaling both parts keeps the SNR
    return mixed.astype(np.float32)


def measured_snr_db(clean: Any, mixed: Any) -> float:
    """SNR of ``mixed`` against ``clean`` (assumes noise uncorrelated with the signal, e.g. speech)."""
    np = require_numpy("The STT Lab")
    clean = np.asarray(clean, dtype=np.float64)
    mixed = np.asarray(mixed, dtype=np.float64)
    scale = float(np.dot(mixed, clean) / np.dot(clean, clean))  # undo peak normalization
    noise = mixed - scale * clean
    return 10.0 * float(np.log10(np.mean((scale * clean) ** 2) / np.mean(noise ** 2)))


# ============================================================================
# lab
# ============================================================================


@dataclass
class STTSample:
    sample_id: str
    reference: str
    audio_path: str | None = None
    samples: Any = None  # in-memory audio (numpy array) instead of a file
    sample_rate: int = 16000

    def load(self) -> tuple[Any, int]:
        if self.samples is not None:
            np = require_numpy("The STT Lab")
            return np.asarray(self.samples, dtype=np.float32), int(self.sample_rate)
        if not self.audio_path:
            raise LabInputError(tr("stt_lab.sample_has_no_audio", "sample {sample} has no audio",
                                   sample=self.sample_id))
        return read_audio(self.audio_path)


@dataclass
class STTCaseResult:
    model: str
    provider_id: str
    model_id: str
    condition: str
    sample_id: str
    hypothesis: str = ""
    wer: float | None = None
    cer: float | None = None
    word_edits: int = 0
    words: int = 0
    char_edits: int = 0
    chars: int = 0
    latency_ms: float = 0.0
    audio_duration_s: float = 0.0
    rtf: float | None = None
    cost_usd: float = 0.0
    cost_known: bool = True
    energy_wh: float = 0.0
    power_source: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class STTLabReport:
    targets: list[dict[str, str]]
    conditions: list[str]
    samples: int
    cases: list[STTCaseResult]
    seed: int = 0
    language: str = "id"
    cancelled: bool = False
    created_at: float = field(default_factory=time.time)

    def rows(self) -> list[dict[str, Any]]:
        """One aggregate per (model, condition) in target/condition order."""
        from noelle.runtime.power import combine_sources

        rows = []
        for target in self.targets:
            for condition in self.conditions:
                group = [c for c in self.cases if c.model == target["label"] and c.condition == condition]
                if not group:
                    continue
                good = [c for c in group if c.error is None]
                words = sum(c.words for c in good)
                chars = sum(c.chars for c in good)
                rows.append({
                    "model": target["label"], "condition": condition, "clips": len(group),
                    "errors": len(group) - len(good),
                    "wer": stats.mean(c.wer for c in good), "cer": stats.mean(c.cer for c in good),
                    "corpus_wer": (sum(c.word_edits for c in good) / words) if words else None,
                    "corpus_cer": (sum(c.char_edits for c in good) / chars) if chars else None,
                    "latency_ms_p50": stats.percentile([c.latency_ms for c in good], 50),
                    "latency_ms_p95": stats.percentile([c.latency_ms for c in good], 95),
                    "rtf": stats.mean(c.rtf for c in good if c.rtf is not None),
                    "cost_usd": sum(c.cost_usd for c in group),
                    "cost_known": all(c.cost_known for c in group),
                    "energy_wh": sum(c.energy_wh for c in group),
                    "power_source": combine_sources(c.power_source for c in group),
                })
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {"lab": "stt_robustness", "created_at": self.created_at, "targets": self.targets,
                "conditions": self.conditions, "samples": self.samples, "seed": self.seed,
                "language": self.language, "cancelled": self.cancelled, "summary": self.rows(),
                "cases": [c.to_dict() for c in self.cases]}

    def to_markdown(self) -> str:
        lines = ["# STT Robustness Lab", "",
                 f"{self.samples} clip(s) · conditions: {', '.join(self.conditions)} · seed {self.seed}"
                 + (" · **cancelled**" if self.cancelled else ""), ""]
        table = []
        for row in self.rows():
            energy = f"{row['energy_wh']:.6f} Wh ({row['power_source']})" if row["power_source"] else "—"
            table.append([row["model"], row["condition"], stats.fmt_pct(row["wer"]), stats.fmt_pct(row["cer"]),
                          stats.fmt_pct(row["corpus_wer"]), stats.fmt_ms(row["latency_ms_p50"]),
                          "—" if row["rtf"] is None else f"{row['rtf']:.3f}",
                          stats.fmt_cost(row["cost_usd"], row["cost_known"]),
                          energy, row["errors"]])
        lines.append(md_table(["Model", "Condition", "WER", "CER", "Corpus WER", "Latency p50", "RTF", "Cost",
                               "Energy", "Errors"], table))
        models = [t["label"] for t in self.targets]
        pivot = {(r["model"], r["condition"]): r for r in self.rows()}
        lines += ["", "## WER by condition", "",
                  md_table(["Condition"] + models,
                           [[cond] + [stats.fmt_pct((pivot.get((m, cond)) or {}).get("wer")) for m in models]
                            for cond in self.conditions])]
        return "\n".join(lines) + "\n"


class STTRobustnessLab:
    def __init__(self, conditions: Sequence[NoiseCondition] | None = None, *, seed: int = 0, language: str = "id",
                 provider_lookup: Callable[[str], Any] | None = None, power_monitor: Any | None = None) -> None:
        self.conditions = list(conditions or default_conditions())
        self.seed = int(seed)
        self.language = language
        self.samples: list[STTSample] = []
        self._lookup = provider_lookup
        self._monitor = power_monitor
        self._monitor_resolved = power_monitor is not None

    def add_sample(self, sample_id: str, reference: str, *, audio_path: str | None = None, samples: Any = None,
                   sample_rate: int = 16000) -> None:
        self.samples.append(STTSample(str(sample_id), str(reference), audio_path, samples, int(sample_rate)))

    def load_manifest(self, path: str | Path) -> int:
        """Rows with ``audio_path`` (or ``audio``) and ``text`` (or ``reference``/``transcript``); JSONL or CSV."""
        manifest = Path(path).expanduser()
        try:
            text = manifest.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise LabInputError(tr("labs_engine_common.cannot_read", "cannot read {path}: {error}", path=manifest,
                                   error=exc)) from exc
        if manifest.suffix.lower() == ".csv":
            records = [{k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
                       for row in csv.DictReader(io.StringIO(text))]
        else:
            records = []
            for number, line in enumerate(text.splitlines(), start=1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                try:
                    record = json.loads(line)
                except ValueError as exc:
                    raise LabInputError(tr("labs_engine_common.line_invalid_json", "{file} line {line}: invalid JSON "
                                           "({error})", file=manifest.name, line=number, error=exc.msg)) from exc
                if not isinstance(record, dict):
                    raise LabInputError(tr("labs_engine_common.line_expected_object", "{file} line {line}: expected "
                                           "a JSON object", file=manifest.name, line=number))
                records.append(record)
        added = 0
        for number, record in enumerate(records, start=1):
            audio = record.get("audio_path") or record.get("audio") or record.get("path")
            reference = record.get("reference") or record.get("text") or record.get("transcript")
            if not audio or not reference:
                raise LabInputError(tr("stt_lab.row_needs_audio_and_text", "{file} row {row}: needs 'audio_path' "
                                       "and 'text'", file=manifest.name, row=number))
            audio_path = Path(str(audio)).expanduser()
            if not audio_path.is_absolute():
                audio_path = manifest.parent / audio_path
            if not audio_path.is_file():
                raise LabInputError(tr("stt_lab.row_audio_not_found", "{file} row {row}: {name} not found",
                                       file=manifest.name, row=number, name=audio_path.name))
            self.add_sample(str(record.get("id") or f"clip-{number:03d}"), str(reference), audio_path=str(audio_path))
            added += 1
        return added

    def load_folder(self, path: str | Path) -> int:
        """Audio files (``AUDIO_SUFFIXES``) each with a ``<stem>.txt`` reference transcript next to it.

        Audio without a transcript is skipped; a folder without any pair is an error.
        """
        folder = Path(path).expanduser()
        if not folder.is_dir():
            raise LabInputError(tr("stt_lab.not_a_folder", "{path} is not a folder", path=folder))
        added = 0
        for audio in sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES):
            transcript = audio.with_suffix(".txt")
            if not transcript.is_file():
                continue
            try:
                reference = transcript.read_text(encoding="utf-8-sig").strip()
            except OSError as exc:
                raise LabInputError(tr("labs_engine_common.cannot_read", "cannot read {path}: {error}",
                                       path=transcript.name, error=exc)) from exc
            if not reference:
                raise LabInputError(tr("stt_lab.transcript_is_empty", "{file} is empty", file=transcript.name))
            self.add_sample(audio.stem, reference, audio_path=str(audio))
            added += 1
        if not added:
            raise LabInputError(tr("stt_lab.no_audio_with_transcript", "no audio file with a matching .txt "
                                   "transcript in {folder}", folder=folder.name))
        return added

    def _power_monitor(self) -> Any | None:
        if not self._monitor_resolved:
            self._monitor = default_power_monitor()
            self._monitor_resolved = True
        return self._monitor

    def run(self, targets: Sequence[ModelTarget], *, progress: ProgressFn | None = None,
            cancel: threading.Event | None = None, allow_cloud: bool = False) -> STTLabReport:
        if not self.samples:
            raise LabInputError(tr("stt_lab.add_audio_clips_first", "add audio clips first (load_manifest or "
                                   "add_sample)"))
        if not targets:
            raise LabInputError(tr("stt_lab.choose_a_model", "choose at least one speech recognition model"))
        np = require_numpy("The STT Lab")
        providers = [resolve_provider(t.provider_id, self._lookup) for t in targets]
        for provider in providers:
            ensure_consent(provider, allow_cloud)
        report = STTLabReport(targets=[t.to_dict() for t in targets], conditions=[c.name for c in self.conditions],
                              samples=len(self.samples), cases=[], seed=self.seed, language=self.language)
        total = len(targets) * len(self.samples) * len(self.conditions)
        done = 0
        monitor = self._power_monitor()
        try:
            for target, provider in zip(targets, providers):
                for sample_index, sample in enumerate(self.samples):
                    check_cancel(cancel)
                    audio, rate = sample.load()
                    duration = audio.shape[0] / float(rate) if rate else 0.0
                    for condition_index, condition in enumerate(self.conditions):
                        check_cancel(cancel)
                        rng = np.random.default_rng([self.seed, sample_index, condition_index])
                        data = wav_bytes(add_noise(audio, condition, rng), rate)
                        request = NodeRequest(modality=Modality.STT, audio_bytes=data, model=target.model_id,
                                              language=self.language,
                                              extra={"condition": condition.name, "sample_id": sample.sample_id})
                        case = STTCaseResult(model=target.name, provider_id=target.provider_id,
                                             model_id=target.model_id, condition=condition.name,
                                             sample_id=sample.sample_id, audio_duration_s=duration)
                        t0 = time.perf_counter()
                        try:
                            response, energy = timed_call(provider, request, monitor)
                        except Exception as exc:  # noqa: BLE001 - a provider bug fails the clip, not the lab
                            response, energy = None, None
                            case.error = f"{type(exc).__name__}: {exc}"
                        wall_ms = (time.perf_counter() - t0) * 1000.0
                        if response is not None:
                            self._score(case, response, sample.reference, wall_ms)
                        if energy is not None:
                            case.energy_wh, case.power_source = energy.energy_wh, energy.source
                        report.cases.append(case)
                        done += 1
                        emit(progress, stage="transcribe", done=done, total=total, model=target.name,
                             condition=condition.name, sample=sample.sample_id)
        except LabCancelled:
            report.cancelled = True
        return report

    @staticmethod
    def _score(case: STTCaseResult, response: Any, reference: str, wall_ms: float) -> None:
        telemetry = response.telemetry
        case.latency_ms = float(telemetry.latency_ms) if telemetry.latency_ms > 0 else wall_ms
        case.cost_usd = float(telemetry.cost_usd or 0.0)
        case.cost_known = getattr(telemetry, "cost_known", True) is not False
        if case.audio_duration_s > 0:
            case.rtf = (case.latency_ms / 1000.0) / case.audio_duration_s
        if response.is_error:
            case.error = response.error_message or "transcription failed"
            return
        hypothesis = str(response.output or "")
        metrics = calculate_wer(reference, hypothesis)
        char_distance, char_total = character_edits(reference, hypothesis)
        case.hypothesis = hypothesis
        case.wer, case.cer = metrics.wer, metrics.cer
        case.word_edits = metrics.substitutions + metrics.deletions + metrics.insertions
        case.words = metrics.word_count
        case.char_edits, case.chars = char_distance, char_total
