"""Multi-modal workflow nodes for the Noelle Hybrid Lab.

Encapsulates computation, parameterization, and provider dispatch across
LLM, Embedding, STT, TTS, Vision, RAG, and Comparison nodes.

Node parameters (PRD §4) live in ``node.parameters`` (so they round-trip through manifests);
:data:`NODE_PARAMETER_SPECS` describes them for the inspector. Parameters a provider cannot
honour are reported in the node's ``notes`` output instead of failing the run.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import sys
import time
import wave
from array import array
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Protocol

from noelle.app.i18n import tr
from noelle.providers.base import Modality, NodeRequest, NodeResponse, TelemetryRecord
from noelle.providers.registry import get_provider

log = logging.getLogger("noelle.workflow.nodes")

LOCAL_PROVIDER_ID = "local"
_BYTES_KEY = "$bytes"

#: Node parameters owned by the privacy/consent system. Dataset rows may override ordinary
#: node parameters, but never these: a row must not be able to pre-approve cloud dispatch
#: or clear a node's Local-only flag.
RESERVED_PARAMETERS = frozenset({"cloud_approved", "cloud_approved_provider", "local_only"})


def without_reserved_parameters(params: dict[str, Any]) -> dict[str, Any]:
    """``params`` minus the consent/privacy keys (key matching is case-insensitive)."""
    return {key: value for key, value in params.items()
            if str(key).strip().lower() not in RESERVED_PARAMETERS}


def provider_is_cloud(provider_id: str) -> bool:
    """Every provider that does not process data on this device is treated as cloud egress.

    The local engine is on-device; an Ollama server is on-device only while its address is a
    loopback address (a LAN server is another machine). Anything unknown fails closed (cloud).
    """
    if provider_id == LOCAL_PROVIDER_ID:
        return False
    if provider_id != "ollama":
        return True
    try:
        from noelle.providers.discovery import provider_on_device

        return not provider_on_device(provider_id)
    except Exception:  # noqa: BLE001 - a privacy check fails closed
        return True


def _encode_value(value: Any) -> Any:
    """Make parameter values JSON/YAML-safe: bytes become ``{"$bytes": "<base64>"}``."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {_BYTES_KEY: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, dict):
        return {str(k): _encode_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_value(v) for v in value]
    return value


def _decode_value(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {_BYTES_KEY} and isinstance(value[_BYTES_KEY], str):
            try:
                return base64.b64decode(value[_BYTES_KEY].encode("ascii"), validate=True)
            except (ValueError, TypeError):
                return value
        return {k: _decode_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_value(v) for v in value]
    return value


def _position(value: Any) -> tuple[float, float]:
    try:
        x, y = value
        return float(x), float(y)
    except (TypeError, ValueError):
        return 0.0, 0.0


#: Modality each provider-backed node type dispatches (input and RAG nodes call no provider).
NODE_MODALITIES: dict[str, str] = {"llm": "llm", "embedding": "embedding", "stt": "stt", "tts": "tts",
                                   "vision": "vision"}
POOLING_CHOICES = ("mean", "cls", "last_token")
SAMPLE_RATES = (16_000, 24_000, 48_000)
VISION_TASKS = ("vqa", "ocr", "localize")


@dataclass(frozen=True)
class ParamSpec:
    """One node parameter shown in the inspector (stored in ``node.parameters[key]``)."""

    key: str
    label: str
    kind: str  # int | float | bool | choice | text
    default: Any = None
    choices: tuple[tuple[str, Any], ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    tooltip: str = ""
    suffix: str = ""

    # The fields above stay English (they are data); these give the inspector's text in the UI language.
    def display_label(self) -> str:
        return _display_text(self.label)

    def display_tooltip(self) -> str:
        return _display_text(self.tooltip)

    def display_suffix(self) -> str:
        word = self.suffix.lstrip()
        return self.suffix[:len(self.suffix) - len(word)] + _display_text(word)

    def display_choices(self) -> tuple[tuple[str, Any], ...]:
        """``choices`` with translated display text; the values are unchanged."""
        return tuple((_display_text(text), value) for text, value in self.choices)


#: Inspector controls per node type (PRD §4). Prompt/text content is edited separately.
NODE_PARAMETER_SPECS: dict[str, tuple[ParamSpec, ...]] = {
    "llm": (
        ParamSpec("temperature", "Temperature", "float", 0.7, minimum=0.0, maximum=2.0, step=0.1),
        ParamSpec("top_p", "Top-p", "float", 1.0, minimum=0.0, maximum=1.0, step=0.05,
                  tooltip="Nucleus sampling. 1.0 turns it off."),
        ParamSpec("max_tokens", "Token limit", "int", 1024, minimum=1, maximum=200_000, step=64,
                  tooltip="Most tokens the model may write."),
        ParamSpec("context_limit", "Context limit", "int", 0, minimum=0, maximum=2_000_000, step=1024,
                  tooltip="Input plus answer must fit in this many tokens; longer input is shortened. "
                          "0 uses the model's own limit.", suffix=" tokens"),
        ParamSpec("truncation", "When shortening, keep", "choice", "keep_end",
                  choices=(("The end (most recent text)", "keep_end"), ("The beginning", "keep_start"))),
        ParamSpec("stream", "Stream the answer", "bool", False,
                  tooltip="Receive the answer piece by piece (records time to first token)."),
    ),
    "embedding": (
        ParamSpec("pooling", "Pooling", "choice", "",
                  choices=(("Model default", ""), ("Mean", "mean"), ("CLS token", "cls"),
                           ("Last token", "last_token")),
                  tooltip="Honoured only by engines that let Noelle choose the pooling."),
        ParamSpec("dimensions", "Dimensions", "int", 0, minimum=0, maximum=65_536, step=64,
                  tooltip="Expected vector size. 0 accepts any size."),
        ParamSpec("dimension_mismatch", "If the size differs", "choice", "truncate",
                  choices=(("Truncate longer vectors", "truncate"), ("Stop with an error", "error"))),
        ParamSpec("normalize", "Normalise vectors", "bool", True),
    ),
    "stt": (
        ParamSpec("language", "Language", "text", "id", tooltip="Language code such as id, en or auto."),
        ParamSpec("timestamps", "Timestamps", "bool", False, tooltip="Return segments with start and end times."),
        ParamSpec("temperature_fallback", "Temperature fallback", "text", "0.0",
                  tooltip="Temperatures tried in order until a transcript comes back, e.g. 0.0, 0.2, 0.4."),
    ),
    "tts": (
        ParamSpec("voice", "Voice", "text", "alloy"),
        ParamSpec("rate", "Speaking rate", "float", 1.0, minimum=0.25, maximum=4.0, step=0.05, suffix="×"),
        ParamSpec("pitch", "Pitch", "float", 0.0, minimum=-12.0, maximum=12.0, step=0.5, suffix=" semitones"),
        ParamSpec("sample_rate", "Sample rate", "choice", 0,
                  choices=(("Engine default", 0), ("16 kHz", 16_000), ("24 kHz", 24_000), ("48 kHz", 48_000)),
                  tooltip="WAV output is resampled to this rate."),
    ),
    "vision": (
        ParamSpec("task", "Task", "choice", "vqa",
                  choices=(("Visual question answering", "vqa"), ("Text extraction (OCR)", "ocr"),
                           ("Object localization (boxes)", "localize"))),
    ),
    "rag": (
        ParamSpec("top_k", "Passages", "int", 3, minimum=1, maximum=50),
        ParamSpec("token_budget", "Token budget", "int", 0, minimum=0, maximum=200_000, step=256,
                  tooltip="Prune the retrieved context to fit this many tokens. 0 keeps everything."),
    ),
}

#: UI-language text for the English texts of NODE_PARAMETER_SPECS (labels, tooltips, choice
#: texts, suffix words). Translated on use, never at import: the CLI and the worker import this module.
_PARAM_TEXT: dict[str, Callable[[], str]] = {
    # labels
    "Temperature": lambda: tr("nodes.param_temperature", "Temperature"),
    "Top-p": lambda: tr("nodes.param_top_p", "Top-p"),
    "Token limit": lambda: tr("nodes.param_max_tokens", "Token limit"),
    "Context limit": lambda: tr("nodes.param_context_limit", "Context limit"),
    "When shortening, keep": lambda: tr("nodes.param_truncation", "When shortening, keep"),
    "Stream the answer": lambda: tr("nodes.param_stream", "Stream the answer"),
    "Pooling": lambda: tr("nodes.param_pooling", "Pooling"),
    "Dimensions": lambda: tr("nodes.param_dimensions", "Dimensions"),
    "If the size differs": lambda: tr("nodes.param_dimension_mismatch", "If the size differs"),
    "Normalise vectors": lambda: tr("nodes.param_normalize", "Normalise vectors"),
    "Language": lambda: tr("nodes.param_language", "Language"),
    "Timestamps": lambda: tr("nodes.param_timestamps", "Timestamps"),
    "Temperature fallback": lambda: tr("nodes.param_temperature_fallback", "Temperature fallback"),
    "Voice": lambda: tr("nodes.param_voice", "Voice"),
    "Speaking rate": lambda: tr("nodes.param_rate", "Speaking rate"),
    "Pitch": lambda: tr("nodes.param_pitch", "Pitch"),
    "Sample rate": lambda: tr("nodes.param_sample_rate", "Sample rate"),
    "Task": lambda: tr("nodes.param_task", "Task"),
    "Passages": lambda: tr("nodes.param_top_k", "Passages"),
    "Token budget": lambda: tr("nodes.param_token_budget", "Token budget"),
    # tooltips
    "Nucleus sampling. 1.0 turns it off.": lambda: tr("nodes.tip_top_p", "Nucleus sampling. 1.0 turns it off."),
    "Most tokens the model may write.": lambda: tr("nodes.tip_max_tokens", "Most tokens the model may write."),
    "Input plus answer must fit in this many tokens; longer input is shortened. 0 uses the model's own limit.":
        lambda: tr("nodes.tip_context_limit", "Input plus answer must fit in this many tokens; longer input is "
                                              "shortened. 0 uses the model's own limit."),
    "Receive the answer piece by piece (records time to first token).":
        lambda: tr("nodes.tip_stream", "Receive the answer piece by piece (records time to first token)."),
    "Honoured only by engines that let Noelle choose the pooling.":
        lambda: tr("nodes.tip_pooling", "Honoured only by engines that let Noelle choose the pooling."),
    "Expected vector size. 0 accepts any size.":
        lambda: tr("nodes.tip_dimensions", "Expected vector size. 0 accepts any size."),
    "Language code such as id, en or auto.":
        lambda: tr("nodes.tip_language", "Language code such as id, en or auto."),
    "Return segments with start and end times.":
        lambda: tr("nodes.tip_timestamps", "Return segments with start and end times."),
    "Temperatures tried in order until a transcript comes back, e.g. 0.0, 0.2, 0.4.":
        lambda: tr("nodes.tip_temperature_fallback",
                   "Temperatures tried in order until a transcript comes back, e.g. 0.0, 0.2, 0.4."),
    "WAV output is resampled to this rate.":
        lambda: tr("nodes.tip_sample_rate", "WAV output is resampled to this rate."),
    "Prune the retrieved context to fit this many tokens. 0 keeps everything.":
        lambda: tr("nodes.tip_token_budget", "Prune the retrieved context to fit this many tokens. 0 keeps everything."),
    # choice texts (the choice values are never translated)
    "The end (most recent text)": lambda: tr("nodes.choice_keep_end", "The end (most recent text)"),
    "The beginning": lambda: tr("nodes.choice_keep_start", "The beginning"),
    "Model default": lambda: tr("nodes.choice_pooling_default", "Model default"),
    "Mean": lambda: tr("nodes.choice_pooling_mean", "Mean"),
    "CLS token": lambda: tr("nodes.choice_pooling_cls", "CLS token"),
    "Last token": lambda: tr("nodes.choice_pooling_last_token", "Last token"),
    "Truncate longer vectors": lambda: tr("nodes.choice_mismatch_truncate", "Truncate longer vectors"),
    "Stop with an error": lambda: tr("nodes.choice_mismatch_error", "Stop with an error"),
    "Engine default": lambda: tr("nodes.choice_sample_rate_default", "Engine default"),
    "Visual question answering": lambda: tr("nodes.choice_task_vqa", "Visual question answering"),
    "Text extraction (OCR)": lambda: tr("nodes.choice_task_ocr", "Text extraction (OCR)"),
    "Object localization (boxes)": lambda: tr("nodes.choice_task_localize", "Object localization (boxes)"),
    # suffix words (ParamSpec.display_suffix keeps the suffix's leading space)
    "tokens": lambda: tr("nodes.suffix_tokens", "tokens"),
    "semitones": lambda: tr("nodes.suffix_semitones", "semitones"),
}


def _display_text(text: str) -> str:
    """``text`` (an English spec text) in the UI language; unknown texts are returned unchanged."""
    translate = _PARAM_TEXT.get(text)
    return translate() if translate is not None else text


#: Parameters only some providers can honour (the rest are applied by the node itself).
PROVIDER_DEPENDENT_PARAMETERS: dict[str, tuple[str, ...]] = {
    "llm": ("top_p", "stream"),
    "embedding": ("pooling",),
    "stt": ("timestamps", "temperature_fallback"),
    "tts": ("rate", "pitch"),
}


def parameter_spec(node_type: str, key: str) -> ParamSpec | None:
    return next((spec for spec in NODE_PARAMETER_SPECS.get(node_type, ()) if spec.key == key), None)


def _int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _is_default(spec: ParamSpec | None, value: Any) -> bool:
    if spec is None:
        return value in (None, "", 0, False)
    if spec.key == "temperature_fallback":
        return len(parse_float_list(value)) <= 1
    if spec.kind == "float":
        return _float(value, _float(spec.default, 0.0)) == _float(spec.default, 0.0)
    if spec.kind == "int":
        return _int(value, _int(spec.default, 0)) == _int(spec.default, 0)
    if spec.kind == "bool":
        return _bool(value, bool(spec.default)) == bool(spec.default)
    return value in (None, spec.default)


def provider_honours(provider: Any, node_type: str, key: str) -> bool:
    """Whether ``provider`` declares support for ``key`` on ``node_type`` (unknown: assume yes)."""
    if key == "stream" and node_type == "llm":
        return bool(getattr(provider, "execute_streams", False) or callable(getattr(provider, "stream_chat", None)))
    support = getattr(provider, "node_parameter_support", None)
    if not isinstance(support, dict):
        return True
    return key in support.get(node_type, frozenset())


def parameter_notes(node: BaseNode, provider: Any) -> list[str]:
    """Plain-English notes for parameters set on ``node`` that ``provider`` cannot honour."""
    notes = []
    name = str(getattr(provider, "name", "") or node.provider_id)
    for key in PROVIDER_DEPENDENT_PARAMETERS.get(node.node_type, ()):
        spec = parameter_spec(node.node_type, key)
        value = node.parameters.get(key)
        if value is None or _is_default(spec, value) or provider_honours(provider, node.node_type, key):
            continue
        label = spec.display_label() if spec is not None else key
        if key == "stream":
            notes.append(tr("nodes.note_cannot_stream", "{name} cannot stream here; the answer arrived in one piece.",
                            name=name))
        elif key == "temperature_fallback":
            notes.append(tr("nodes.note_no_temperature",
                            "{name} does not take a temperature, so only the first fallback value was used.",
                            name=name))
        else:
            notes.append(tr("nodes.note_parameter_ignored", "{label} is not supported by {name} and was ignored.",
                            label=label, name=name))
    return notes


# ------------------------------------------------------------------ text helpers
def estimate_tokens(text: str) -> int:
    """Rough token count (about four characters per token) used for budgets and truncation."""
    return math.ceil(len(text) / 4) if text else 0


def truncate_to_tokens(text: str, tokens: int, *, keep: str = "end") -> str:
    """``text`` cut to about ``tokens`` tokens, keeping its end (``keep="end"``) or beginning."""
    if estimate_tokens(text) <= tokens:
        return text
    if tokens <= 0:
        return ""
    chars = max(tokens * 4 - 1, 0)
    return "…" + text[len(text) - chars:] if keep == "end" else text[:chars] + "…"


def prune_passages(passages: list[str], budget: int) -> list[str]:
    """Keep ranked passages while they fit ``budget`` tokens; the last one may be cut short."""
    kept: list[str] = []
    used = 0
    separator = estimate_tokens("\n---\n")
    for passage in passages:
        cost = estimate_tokens(passage) + (separator if kept else 0)
        if used + cost <= budget:
            kept.append(passage)
            used += cost
            continue
        room = budget - used - (separator if kept else 0)
        if room > 8:
            kept.append(truncate_to_tokens(passage, room, keep="start"))
        break
    return kept


# ------------------------------------------------------------------ vector helpers
def as_vectors(value: Any) -> list[list[float]] | None:
    """A list of float vectors from a single vector or a batch; ``None`` for anything else."""
    def is_number(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    if isinstance(value, (list, tuple)) and value:
        if all(is_number(x) for x in value):
            return [[float(x) for x in value]]
        if all(isinstance(v, (list, tuple)) and v and all(is_number(x) for x in v) for v in value):
            return [[float(x) for x in v] for v in value]
    return None


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm > 0 else list(vector)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("vectors must have the same, non-zero length")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def match_dimensions(vectors: list[list[float]], dims: int, *, mode: str = "truncate"
                     ) -> tuple[list[list[float]], str]:
    """Vectors of exactly ``dims`` values. Longer vectors are truncated and re-normalised
    (``mode="truncate"``, Matryoshka style); shorter vectors, or any mismatch in ``"error"``
    mode, raise ``ValueError``. Returns ``(vectors, note)``."""
    size = len(vectors[0]) if vectors else 0
    if size == dims:
        return vectors, ""
    if mode == "error" or size < dims:
        raise ValueError(f"the model returned {size}-dimensional vectors but {dims} were expected.")
    return [l2_normalize(v[:dims]) for v in vectors], f"Vectors truncated from {size} to {dims} dimensions."


def parse_float_list(value: Any) -> list[float]:
    """``"0.0, 0.2, 0.4"`` or ``[0, 0.2]`` as floats (invalid entries are skipped)."""
    if value is None or value == "":
        return []
    items = value if isinstance(value, (list, tuple)) else str(value).replace(";", ",").split(",")
    out = []
    for item in items:
        number = _float(item if not isinstance(item, str) else item.strip() or None, float("nan"))
        if math.isfinite(number):
            out.append(number)
    return out


def transcript_segments(raw: Any) -> list[dict[str, Any]]:
    """Timestamped segments from a provider payload (``chunks`` or ``segments``)."""
    if not isinstance(raw, dict):
        return []
    items = raw.get("segments") or raw.get("chunks") or []
    out = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        start, end = item.get("start"), item.get("end")
        if start is None and isinstance(item.get("timestamp"), (list, tuple)) and len(item["timestamp"]) == 2:
            start, end = item["timestamp"]
        out.append({"start": start, "end": end, "text": str(item.get("text") or "").strip()})
    return out


# ------------------------------------------------------------------ audio helpers
def wav_info(data: bytes) -> dict[str, Any]:
    """Sample rate, channels, sample width and duration of PCM WAV bytes (``ValueError`` otherwise)."""
    try:
        with wave.open(io.BytesIO(data), "rb") as reader:
            rate, channels, width = reader.getframerate(), reader.getnchannels(), reader.getsampwidth()
            # Count the frames actually present: streamed WAVs may carry a placeholder data size.
            frames = len(reader.readframes(reader.getnframes())) // max(channels * width, 1)
            return {"sample_rate": rate, "channels": channels, "sample_width": width,
                    "frames": frames, "duration_s": frames / rate if rate else 0.0}
    except (wave.Error, EOFError) as exc:
        raise ValueError("the audio is not PCM WAV") from exc


def resample_wav(data: bytes, target_rate: int) -> bytes:
    """Resample PCM WAV bytes to ``target_rate`` Hz (same channels and sample width).

    Uses SciPy's polyphase filter when available, else NumPy linear interpolation, else a pure
    Python linear interpolation. The output has ``round(frames * target / source)`` frames.
    """
    with wave.open(io.BytesIO(data), "rb") as reader:
        channels, width, rate = reader.getnchannels(), reader.getsampwidth(), reader.getframerate()
        raw = reader.readframes(reader.getnframes())
    if width not in (1, 2, 4):
        raise ValueError(f"{width * 8}-bit WAV cannot be resampled")
    if rate <= 0 or target_rate <= 0:
        raise ValueError("invalid sample rate")
    frames = len(raw) // (width * channels)
    out_frames = int(round(frames * target_rate / rate))
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy ships with the runtime extra
        payload = _resample_pure(raw, channels, width, frames, out_frames)
    else:
        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
        samples = np.frombuffer(raw[:frames * width * channels], dtype=dtype).astype(np.float64)
        if width == 1:
            samples -= 128.0
        samples = samples.reshape(-1, channels) if frames else np.zeros((0, channels))
        result = _resample_array(np, samples, rate, target_rate, out_frames)
        if width == 1:
            result = result + 128.0
        info = np.iinfo(dtype)
        payload = np.clip(np.rint(result), info.min, info.max).astype(dtype).tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(target_rate)
        writer.writeframes(payload)
    return buffer.getvalue()


def _resample_array(np: Any, samples: Any, rate: int, target: int, out_frames: int) -> Any:
    frames = samples.shape[0]
    if frames == 0 or out_frames == 0:
        return np.zeros((out_frames, samples.shape[1]))
    try:
        from scipy.signal import resample_poly

        divisor = math.gcd(int(rate), int(target))
        result = resample_poly(samples, target // divisor, rate // divisor, axis=0)
    except Exception:  # noqa: BLE001 - SciPy is optional: fall back to linear interpolation
        positions = np.arange(out_frames) * (rate / target)
        source = np.arange(frames)
        result = np.stack([np.interp(positions, source, samples[:, c]) for c in range(samples.shape[1])], axis=1)
    if result.shape[0] < out_frames:
        result = np.vstack([result, np.repeat(result[-1:], out_frames - result.shape[0], axis=0)])
    return result[:out_frames]


def _resample_pure(raw: bytes, channels: int, width: int, frames: int, out_frames: int) -> bytes:
    fmt = {1: "B", 2: "h", 4: "i"}[width]
    values = array(fmt, raw[:frames * width * channels])
    if sys.byteorder == "big" and width > 1:
        values.byteswap()
    offset = 128 if width == 1 else 0
    low, high = (0, 255) if width == 1 else (-(1 << (8 * width - 1)), (1 << (8 * width - 1)) - 1)
    out = array(fmt)
    step = frames / out_frames if out_frames else 0.0
    for i in range(out_frames):
        pos = i * step
        left = min(int(pos), frames - 1)
        right = min(left + 1, frames - 1)
        frac = pos - left
        for c in range(channels):
            a = values[left * channels + c] - offset
            b = values[right * channels + c] - offset
            out.append(max(low, min(high, int(round(a + (b - a) * frac)) + offset)))
    if sys.byteorder == "big" and width > 1:
        out.byteswap()
    return out.tobytes()


# ------------------------------------------------------------------ vision helpers
def vision_prompt(task: str, prompt: str) -> str:
    """The text sent with the image for each vision task."""
    user = prompt.strip()
    if task == "ocr":
        text = "Extract all text in this image exactly as written, keeping line breaks. Return only the text."
        return f"{text}\nFocus on: {user}" if user and user != "Analyze this image." else text
    if task == "localize":
        target = user if user and user != "Analyze this image." else "every distinct object"
        return (f"Locate {target} in this image. Answer with JSON only: a list of objects like "
                '{"label": "name", "box": [x_min, y_min, x_max, y_max]} in pixel coordinates.')
    return user or "Describe this image."


def normalize_boxes(items: Any) -> list[dict[str, Any]]:
    if isinstance(items, dict):
        items = items.get("objects") or items.get("boxes") or items.get("detections") or [items]
    out = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        box = item.get("box") or item.get("bbox") or item.get("bounding_box") or item.get("box_2d")
        if isinstance(box, dict):
            box = [box.get(k) for k in ("x_min", "y_min", "x_max", "y_max")]
        if not (isinstance(box, (list, tuple)) and len(box) == 4):
            continue
        try:
            coords = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        entry: dict[str, Any] = {"label": str(item.get("label") or item.get("name") or item.get("class") or "object"),
                                 "box": coords}
        score = item.get("score") or item.get("confidence")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            entry["score"] = float(score)
        out.append(entry)
    return out


def parse_boxes(text: str) -> list[dict[str, Any]]:
    """Bounding boxes from a model answer that contains JSON (code fences allowed)."""
    cleaned = text.strip()
    if "```" in cleaned:
        inner = cleaned.split("```", 2)
        if len(inner) >= 2:
            cleaned = inner[1]
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
    for opener, closer in (("[", "]"), ("{", "}")):
        start, end = cleaned.find(opener), cleaned.rfind(closer)
        if start == -1 or end <= start:
            continue
        try:
            data = json.loads(cleaned[start:end + 1])
        except ValueError:
            continue
        boxes = normalize_boxes(data)
        if boxes:
            return boxes
    return []


class ExecutionContext(Protocol):
    """Execution context passed through workflow execution."""
    privacy_mode: str
    node_outputs: dict[str, dict[str, Any]]
    telemetry_records: dict[str, TelemetryRecord]


@dataclass
class BaseNode:
    """Base class for all executable workflow nodes."""
    id: str
    title: str
    node_type: str
    provider_id: str = "local"
    model_id: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    ui_pos: tuple[float, float] = (0.0, 0.0)

    @property
    def is_cloud(self) -> bool:
        return provider_is_cloud(self.provider_id)

    @property
    def modality(self) -> str | None:
        """The provider modality this node dispatches (``None`` for nodes that call no provider)."""
        return NODE_MODALITIES.get(self.node_type)

    @property
    def local_only(self) -> bool:
        """Sensitive node: its data must never be dispatched to a cloud provider.

        Any truthy value counts (fails closed); only explicit "off" strings read as false.
        """
        value = self.parameters.get("local_only", False)
        if isinstance(value, str):
            return value.strip().lower() not in ("", "0", "false", "no", "off")
        return bool(value)

    def set_local_only(self, enabled: bool) -> None:
        if enabled:
            self.parameters["local_only"] = True
        else:
            self.parameters.pop("local_only", None)

    @property
    def cloud_approved(self) -> bool:
        """Standing approval to send this node's payload to its *current* provider without asking.

        Only a literal ``True`` counts, and an approval recorded for another provider does not
        carry over when the node is retargeted.
        """
        if self.parameters.get("cloud_approved") is not True:
            return False
        bound = self.parameters.get("cloud_approved_provider")
        return not bound or bound == self.provider_id

    def set_cloud_approval(self, approved: bool) -> None:
        if approved:
            self.parameters["cloud_approved"] = True
            self.parameters["cloud_approved_provider"] = self.provider_id
        else:
            self.parameters.pop("cloud_approved", None)
            self.parameters.pop("cloud_approved_provider", None)

    def input_ports(self) -> list[str]:
        return ["input"]

    def output_ports(self) -> list[str]:
        return ["output"]

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest | None:
        """The provider request this node sends for ``inputs`` (``None`` if it sends none).

        ``execute`` dispatches exactly this request, so the runner can show it to the user
        before a cloud node runs.
        """
        return None

    def _provider(self) -> Any:
        provider = get_provider(self.provider_id)
        if provider is None:
            raise RuntimeError(f"Unknown provider: {self.provider_id}")
        return provider

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        """Execute node with resolved input port values."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "node_type": self.node_type,
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "parameters": _encode_value(self.parameters),
            "ui_pos": list(_position(self.ui_pos)),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaseNode:
        return cls(
            id=data["id"],
            title=data.get("title", data["id"]),
            node_type=data.get("node_type", "base"),
            provider_id=data.get("provider_id", "local"),
            model_id=data.get("model_id", ""),
            parameters=_decode_value(dict(data.get("parameters") or {})),
            ui_pos=_position(data.get("ui_pos", [0.0, 0.0])),
        )


@dataclass
class InputNode(BaseNode):
    """Ingests raw text, audio, image, or structured data."""
    node_type: str = "input"

    def input_ports(self) -> list[str]:
        return []

    def output_ports(self) -> list[str]:
        return ["output", "text", "audio", "image"]

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        val = inputs["value"] if "value" in inputs else self.parameters.get("value", "")
        return {
            "output": val,
            "text": str(val),
            "audio": self.parameters.get("audio_bytes"),
            "image": self.parameters.get("image_bytes"),
        }


@dataclass
class LLMNode(BaseNode):
    """Causal language model node for chat, reasoning, and JSON emission.

    Parameters (PRD §4.1): ``temperature``, ``top_p``, ``max_tokens``, ``context_limit`` (the
    context truncation boundary in tokens, 0 = model default), ``truncation`` (which end of the
    input to keep) and ``stream``. On-device providers are also clamped to
    ``vram_context_limit`` (the Decision Advisor's VRAM-based context, set by the inspector).
    """
    node_type: str = "llm"

    def input_ports(self) -> list[str]:
        return ["prompt", "context", "system"]

    def output_ports(self) -> list[str]:
        return ["text", "response"]

    def context_budget(self) -> tuple[int, str]:
        """``(token limit, source)``: the user's boundary, or the VRAM limit when it is lower."""
        limit = max(_int(self.parameters.get("context_limit"), 0), 0)
        vram = max(_int(self.parameters.get("vram_context_limit"), 0), 0) if not self.is_cloud else 0
        if vram and (not limit or vram < limit):
            return vram, "vram"
        return limit, "user" if limit else ""

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        prompt = str(inputs.get("prompt") or inputs.get("input") or self.parameters.get("prompt", ""))
        context = str(inputs.get("context") or "")
        system = str(inputs.get("system") or self.parameters.get("system_prompt", ""))
        max_tokens = max(_int(self.parameters.get("max_tokens"), 1024), 1)
        extra: dict[str, Any] = {}

        limit, source = self.context_budget()
        if limit:
            reserve = min(max_tokens, max(limit * 3 // 4, 1))
            max_tokens = reserve
            budget = max(limit - reserve, 1)
            keep = "start" if self.parameters.get("truncation") == "keep_start" else "end"
            used = estimate_tokens(system) + estimate_tokens(context) + estimate_tokens(prompt)
            if used > budget:
                excess = used - budget
                for part in ("context", "prompt", "system"):
                    if excess <= 0:
                        break
                    text = {"context": context, "prompt": prompt, "system": system}[part]
                    size = estimate_tokens(text)
                    if not size:
                        continue
                    target = max(size - excess, 0)
                    shortened = truncate_to_tokens(text, target, keep=keep)
                    excess -= size - estimate_tokens(shortened)
                    if part == "context":
                        context = shortened
                    elif part == "prompt":
                        prompt = shortened
                    else:
                        system = shortened
                extra["truncated_tokens"] = used - budget
            extra["context_limit"] = limit
            extra["context_limit_source"] = source

        if context:
            prompt = f"Context:\n{context}\n\nQuery:\n{prompt}"
        top_p = _float(self.parameters.get("top_p"), 1.0)
        if top_p < 1.0:
            extra["top_p"] = top_p

        return NodeRequest(
            modality=Modality.LLM,
            prompt=prompt,
            system_prompt=system,
            model=self.model_id or self.parameters.get("model", ""),
            temperature=_float(self.parameters.get("temperature"), 0.7),
            max_tokens=max_tokens,
            stream=_bool(self.parameters.get("stream"), False),
            extra=extra,
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)
        notes = parameter_notes(self, provider)
        if req.extra.get("truncated_tokens"):
            why = "the VRAM limit" if req.extra.get("context_limit_source") == "vram" else "the context limit"
            notes.append(f"The input was shortened by about {req.extra['truncated_tokens']} tokens to fit "
                         f"{why} of {req.extra['context_limit']} tokens.")

        if req.stream and not getattr(provider, "execute_streams", False) \
                and callable(getattr(provider, "stream_chat", None)):
            resp = _stream_execute(provider, req, self.provider_id)
        else:
            resp = provider.execute(req)
        if resp.is_error:
            raise RuntimeError(f"Node '{self.id}' failed: {resp.error_message}")

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        outputs: dict[str, Any] = {"text": resp.output, "response": resp}
        if resp.raw_payload.get("ttft_ms") is not None:
            outputs["ttft_ms"] = resp.raw_payload["ttft_ms"]
        if notes:
            outputs["notes"] = notes
        return outputs


def _stream_execute(provider: Any, req: NodeRequest, provider_id: str) -> NodeResponse:
    """Run an LLM request through ``provider.stream_chat`` (cloud SSE) and build a NodeResponse.

    Token counts and cost come from the provider's ``last_metrics`` when it reports them;
    otherwise they are estimated and the cost is marked unknown.
    """
    messages: list[dict[str, Any]] = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    messages.append({"role": "user", "content": req.prompt})
    params: dict[str, Any] = {"temperature": req.temperature, "max_tokens": req.max_tokens}
    if "top_p" in req.extra:
        params["top_p"] = req.extra["top_p"]
    if hasattr(provider, "last_metrics"):
        try:
            provider.last_metrics = {}
        except Exception:  # noqa: BLE001 - read-only attribute on a third-party provider
            pass
    start = time.perf_counter()
    ttft: float | None = None
    pieces: list[str] = []
    try:
        for piece in provider.stream_chat(messages, model=req.model or None, **params):
            if not isinstance(piece, str):
                continue
            if ttft is None:
                ttft = (time.perf_counter() - start) * 1000.0
            pieces.append(piece)
    except Exception as exc:  # noqa: BLE001 - reported like an execute() failure
        message = getattr(getattr(exc, "info", None), "message", None) or str(exc)
        return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=(time.perf_counter() - start) * 1000.0),
                            provider_id=provider_id, model_id=req.model, is_error=True, error_message=message)
    latency_ms = (time.perf_counter() - start) * 1000.0
    text = "".join(pieces)
    metrics = getattr(provider, "last_metrics", None)
    metrics = metrics if isinstance(metrics, dict) else {}
    input_tokens = _int(metrics.get("input_tokens"), 0) or estimate_tokens(req.system_prompt + req.prompt)
    output_tokens = _int(metrics.get("output_tokens"), 0) or estimate_tokens(text)
    cost = metrics.get("cost_usd")
    cost_known = isinstance(cost, (int, float)) and bool(metrics.get("output_tokens"))
    if not cost_known:
        from noelle.providers.pricing import known_cost

        cost = known_cost(req.model or "", input_tokens=input_tokens, output_tokens=output_tokens) \
            if provider_is_cloud(provider_id) else 0.0
        cost_known = not provider_is_cloud(provider_id)
    gen_s = max((latency_ms - (ttft or 0.0)) / 1000.0, 1e-6)
    telemetry = TelemetryRecord(latency_ms=latency_ms, cost_usd=float(cost or 0.0), input_tokens=input_tokens,
                                output_tokens=output_tokens, tokens_per_second=output_tokens / gen_s,
                                cost_known=cost_known)
    return NodeResponse(output=text, telemetry=telemetry, provider_id=provider_id,
                        model_id=str(metrics.get("model") or req.model or ""),
                        raw_payload={"streamed": True, "ttft_ms": round(ttft, 2) if ttft is not None else None})


@dataclass
class EmbeddingNode(BaseNode):
    """Converts texts into dense semantic vectors.

    Parameters (PRD §4.2): ``pooling`` (mean / CLS / last token, passed to engines that allow
    it), ``dimensions`` with ``dimension_mismatch`` (truncate longer vectors and re-normalise, or
    stop with an error) and ``normalize``. Outputs cosine ``scores``: against the ``reference``
    input when connected, otherwise the first text against each of the others.
    """
    node_type: str = "embedding"

    def input_ports(self) -> list[str]:
        return ["text", "texts", "reference"]

    def output_ports(self) -> list[str]:
        return ["embedding", "embeddings", "scores"]

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        texts_input = inputs.get("texts")
        single_text = (inputs.get("text") or inputs.get("input") or self.parameters.get("text")
                       or self.parameters.get("prompt", ""))

        texts = texts_input if isinstance(texts_input, list) else [str(single_text)]
        extra: dict[str, Any] = {}
        pooling = str(self.parameters.get("pooling") or "")
        if pooling in POOLING_CHOICES:
            extra["pooling"] = pooling
        dims = max(_int(self.parameters.get("dimensions"), 0), 0)
        if dims:
            extra["dimensions"] = dims
        return NodeRequest(
            modality=Modality.EMBEDDING,
            texts=texts,
            prompt=texts[0] if texts else "",
            model=self.model_id or self.parameters.get("model", ""),
            extra=extra,
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)
        notes = parameter_notes(self, provider)
        resp = provider.execute(req)
        if resp.is_error:
            raise RuntimeError(f"Embedding node '{self.id}' failed: {resp.error_message}")

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        vectors = as_vectors(resp.output)
        if vectors is None:  # an engine that answered with something other than vectors
            return {
                "embedding": resp.output,
                "embeddings": [resp.output],
                "scores": [],
                **({"notes": notes} if notes else {}),
            }
        dims = max(_int(self.parameters.get("dimensions"), 0), 0)
        if dims:
            mode = "error" if self.parameters.get("dimension_mismatch") == "error" else "truncate"
            try:
                vectors, note = match_dimensions(vectors, dims, mode=mode)
            except ValueError as exc:
                raise RuntimeError(f"Embedding node '{self.id}': {exc}") from exc
            if note:
                notes.append(note)
        if _bool(self.parameters.get("normalize"), True):
            vectors = [l2_normalize(v) for v in vectors]

        reference = as_vectors(inputs.get("reference"))
        scores: list[float] = []
        if reference:
            ref = reference[0]
            if all(len(v) == len(ref) for v in vectors):
                scores = [round(cosine_similarity(ref, v), 6) for v in vectors]
            else:
                notes.append(f"Scores were skipped: the reference has {len(ref)} dimensions and these vectors "
                             f"have {len(vectors[0])}.")
        elif len(vectors) > 1:
            scores = [round(cosine_similarity(vectors[0], v), 6) for v in vectors[1:]]
        outputs: dict[str, Any] = {"embedding": vectors[0], "embeddings": vectors, "scores": scores,
                                   "dimension": len(vectors[0])}
        if notes:
            outputs["notes"] = notes
        return outputs


@dataclass
class STTNode(BaseNode):
    """Speech-to-text recognition node (Whisper local vs cloud).

    Parameters (PRD §4.3): ``language``, ``timestamps`` and ``temperature_fallback`` (a list
    such as ``0.0, 0.2, 0.4`` tried in order until a transcript comes back).
    """
    node_type: str = "stt"

    def input_ports(self) -> list[str]:
        return ["audio", "audio_path"]

    def output_ports(self) -> list[str]:
        return ["transcript", "text", "segments"]

    def temperatures(self) -> list[float]:
        return parse_float_list(self.parameters.get("temperature_fallback"))

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        audio_bytes = inputs.get("audio") or self.parameters.get("audio_bytes")
        audio_path = inputs.get("audio_path") or self.parameters.get("audio_path", "")
        extra: dict[str, Any] = {"timestamps": _bool(self.parameters.get("timestamps"), False)}
        temperatures = self.temperatures()
        if temperatures:
            extra["temperature"] = temperatures[0]

        return NodeRequest(
            modality=Modality.STT,
            audio_bytes=audio_bytes,
            audio_path=str(audio_path),
            model=self.model_id or self.parameters.get("model", "whisper-1"),
            language=self.parameters.get("language", "id"),
            temperature=temperatures[0] if temperatures else 0.0,
            extra=extra,
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)
        notes = parameter_notes(self, provider)
        temperatures = self.temperatures() or [req.temperature]
        if len(temperatures) > 1 and not provider_honours(provider, "stt", "temperature_fallback"):
            temperatures = temperatures[:1]
        resp: NodeResponse | None = None
        used = temperatures[0]
        for index, temperature in enumerate(temperatures):
            attempt = replace(req, temperature=temperature, extra={**req.extra, "temperature": temperature})
            resp = provider.execute(attempt)
            used = temperature
            if not resp.is_error and str(resp.output or "").strip():
                break
            if index + 1 < len(temperatures):
                log.info("STT node %s: retrying with temperature %.2f", self.id, temperatures[index + 1])
        assert resp is not None
        if resp.is_error:
            raise RuntimeError(f"STT node '{self.id}' failed: {resp.error_message}")
        if len(temperatures) > 1 and used != temperatures[0]:
            notes.append(f"Transcribed with the fallback temperature {used:g}.")

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        transcript = str(resp.output)
        segments = transcript_segments(resp.raw_payload) if req.extra.get("timestamps") else []
        outputs: dict[str, Any] = {"transcript": transcript, "text": transcript, "segments": segments,
                                   "temperature": used}
        if notes:
            outputs["notes"] = notes
        return outputs


@dataclass
class TTSNode(BaseNode):
    """Text-to-speech acoustic synthesis node.

    Parameters (PRD §4.4): ``voice``, ``pitch`` (semitones), ``rate`` and ``sample_rate``
    (16/24/48 kHz; WAV output is resampled, 0 keeps the engine's rate). Outputs the audio plus
    ``generation_s``, ``rtf`` (real-time factor) and ``audio_length_s``.
    """
    node_type: str = "tts"

    def input_ports(self) -> list[str]:
        return ["text"]

    def output_ports(self) -> list[str]:
        return ["audio", "audio_bytes", "generation_s", "rtf", "audio_length_s"]

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        text = (inputs.get("text") or inputs.get("input") or self.parameters.get("text")
                or self.parameters.get("prompt", ""))
        extra: dict[str, Any] = {}
        rate = _float(self.parameters.get("rate"), 1.0)
        if rate != 1.0:
            extra["rate"] = rate
        pitch = _float(self.parameters.get("pitch"), 0.0)
        if pitch:
            extra["pitch"] = pitch
        sample_rate = _int(self.parameters.get("sample_rate"), 0)
        if sample_rate in SAMPLE_RATES:
            extra["sample_rate"] = sample_rate
        return NodeRequest(
            modality=Modality.TTS,
            prompt=str(text),
            model=self.model_id or self.parameters.get("model", "tts-1"),
            voice=self.parameters.get("voice", "alloy"),
            extra=extra,
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)
        notes = parameter_notes(self, provider)
        resp = provider.execute(req)
        if resp.is_error:
            raise RuntimeError(f"TTS node '{self.id}' failed: {resp.error_message}")

        audio = resp.output
        target = req.extra.get("sample_rate")
        sample_rate: int | None = None
        length_s = float(resp.telemetry.audio_duration_s or 0.0)
        if isinstance(audio, (bytes, bytearray)) and bytes(audio[:4]) == b"RIFF":
            try:
                info = wav_info(bytes(audio))
                sample_rate, length_s = info["sample_rate"], info["duration_s"] or length_s
                if target and target != sample_rate:
                    audio = resample_wav(bytes(audio), target)
                    sample_rate = target
            except ValueError as exc:
                if target:
                    notes.append(f"The audio was not resampled: {exc}.")
        elif target and isinstance(audio, (bytes, bytearray)) and audio:
            notes.append("The audio was not resampled: the provider did not return WAV audio.")
        generation_s = float(resp.telemetry.latency_ms) / 1000.0
        rtf = generation_s / length_s if length_s > 0 else 0.0
        resp.telemetry.audio_duration_s = length_s
        resp.telemetry.real_time_factor = rtf

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        outputs: dict[str, Any] = {"audio": audio, "audio_bytes": audio, "generation_s": round(generation_s, 4),
                                   "rtf": round(rtf, 4), "audio_length_s": round(length_s, 4),
                                   "sample_rate": sample_rate}
        if notes:
            outputs["notes"] = notes
        return outputs


@dataclass
class VisionNode(BaseNode):
    """Computer vision and document extraction node.

    ``task`` (PRD §4.5): ``vqa`` (answer the prompt), ``ocr`` (extract the text) or ``localize``
    (objects with bounding boxes, parsed into the ``boxes`` output when the model returns them).
    """
    node_type: str = "vision"

    def input_ports(self) -> list[str]:
        return ["image", "image_path", "prompt"]

    def output_ports(self) -> list[str]:
        return ["text", "analysis", "boxes"]

    def task(self) -> str:
        task = str(self.parameters.get("task") or "vqa")
        return task if task in VISION_TASKS else "vqa"

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        image_bytes = inputs.get("image") or self.parameters.get("image_bytes")
        image_path = inputs.get("image_path") or self.parameters.get("image_path", "")
        prompt = str(inputs.get("prompt") or self.parameters.get("prompt", "Analyze this image."))
        task = self.task()

        return NodeRequest(
            modality=Modality.VISION,
            prompt=vision_prompt(task, prompt),
            image_bytes=image_bytes,
            image_path=str(image_path),
            model=self.model_id or self.parameters.get("model", "gpt-4o"),
            extra={"task": task},
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)
        resp = provider.execute(req)
        if resp.is_error:
            raise RuntimeError(f"Vision node '{self.id}' failed: {resp.error_message}")

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        boxes: list[dict[str, Any]] = []
        notes: list[str] = []
        if req.extra.get("task") == "localize":
            native = resp.raw_payload.get("boxes") if isinstance(resp.raw_payload, dict) else None
            boxes = normalize_boxes(native) if native else parse_boxes(str(resp.output or ""))
            if not boxes:
                notes.append("The model did not return bounding boxes in a format Noelle could read.")
        outputs: dict[str, Any] = {"text": resp.output, "analysis": resp.output, "boxes": boxes}
        if notes:
            outputs["notes"] = notes
        return outputs


@dataclass
class RAGNode(BaseNode):
    """Retrieval-Augmented Generation composite node (chunk -> embed -> query).

    ``token_budget`` (PRD §4.6) prunes the ranked passages so the assembled context fits.
    """
    node_type: str = "rag"

    def input_ports(self) -> list[str]:
        return ["query", "documents"]

    def output_ports(self) -> list[str]:
        return ["context", "passages"]

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        query = str(inputs.get("query") or inputs.get("input") or self.parameters.get("query")
                or self.parameters.get("prompt") or "")
        docs = inputs.get("documents") or self.parameters.get("documents", [])
        top_k = max(_int(self.parameters.get("top_k"), 3), 1)
        budget = max(_int(self.parameters.get("token_budget"), 0), 0)

        start_time = time.perf_counter()
        passages: list[str] = []
        if isinstance(docs, list):
            # Simple keyword / token overlap ranking over documents
            query_words = set(query.lower().split())
            scored: list[tuple[float, str]] = []
            for doc in docs:
                text = str(doc)
                score = sum(1.0 for w in query_words if w in text.lower())
                scored.append((score, text))
            scored.sort(key=lambda x: x[0], reverse=True)
            passages = [text for _, text in scored[:top_k]]
        elif isinstance(docs, str) and docs.strip():
            passages = [docs.strip()]

        notes: list[str] = []
        if budget:
            pruned = prune_passages(passages, budget)
            if pruned != passages:
                notes.append(f"Context pruned to the {budget}-token budget ({len(pruned)} of {len(passages)} "
                             "passages kept).")
            passages = pruned

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        context_str = "\n---\n".join(passages)

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, TelemetryRecord(latency_ms=latency_ms, cost_usd=0.0))

        outputs: dict[str, Any] = {"context": context_str, "passages": passages,
                                   "context_tokens": estimate_tokens(context_str)}
        if notes:
            outputs["notes"] = notes
        return outputs



NODE_REGISTRY: dict[str, type[BaseNode]] = {
    "input": InputNode,
    "llm": LLMNode,
    "embedding": EmbeddingNode,
    "stt": STTNode,
    "tts": TTSNode,
    "vision": VisionNode,
    "rag": RAGNode,
}


NODE_TYPE_LABELS: dict[str, str] = {
    "input": "Input",
    "llm": "LLM",
    "embedding": "Embedding",
    "stt": "Speech to text",
    "tts": "Text to speech",
    "vision": "Vision",
    "rag": "RAG",
}

#: UI-language names for NODE_TYPE_LABELS (which stays English), translated on use.
_NODE_TYPE_TEXT: dict[str, Callable[[], str]] = {
    "input": lambda: tr("nodes.type_input", "Input"),
    "llm": lambda: tr("nodes.type_llm", "LLM"),
    "embedding": lambda: tr("nodes.type_embedding", "Embedding"),
    "stt": lambda: tr("nodes.type_stt", "Speech to text"),
    "tts": lambda: tr("nodes.type_tts", "Text to speech"),
    "vision": lambda: tr("nodes.type_vision", "Vision"),
    "rag": lambda: tr("nodes.type_rag", "RAG"),
}

#: UI-language names of port ids for the canvas. The ids themselves (edges, manifests, outputs)
#: never change; technical ids such as ``audio_path`` or ``rtf`` are shown as they are.
_PORT_TEXT: dict[str, Callable[[], str]] = {
    "input": lambda: tr("nodes.port_input", "input"),
    "output": lambda: tr("nodes.port_output", "output"),
    "text": lambda: tr("nodes.port_text", "text"),
    "texts": lambda: tr("nodes.port_texts", "texts"),
    "audio": lambda: tr("nodes.port_audio", "audio"),
    "image": lambda: tr("nodes.port_image", "image"),
    "prompt": lambda: tr("nodes.port_prompt", "prompt"),
    "context": lambda: tr("nodes.port_context", "context"),
    "system": lambda: tr("nodes.port_system", "system"),
    "response": lambda: tr("nodes.port_response", "response"),
    "reference": lambda: tr("nodes.port_reference", "reference"),
    "embedding": lambda: tr("nodes.port_embedding", "embedding"),
    "embeddings": lambda: tr("nodes.port_embeddings", "embeddings"),
    "scores": lambda: tr("nodes.port_scores", "scores"),
    "transcript": lambda: tr("nodes.port_transcript", "transcript"),
    "segments": lambda: tr("nodes.port_segments", "segments"),
    "analysis": lambda: tr("nodes.port_analysis", "analysis"),
    "boxes": lambda: tr("nodes.port_boxes", "boxes"),
    "query": lambda: tr("nodes.port_query", "query"),
    "documents": lambda: tr("nodes.port_documents", "documents"),
    "passages": lambda: tr("nodes.port_passages", "passages"),
}


def node_type_label(node_type: str) -> str:
    """Display name of a node type in the UI language (falls back to the English label, then the id)."""
    translate = _NODE_TYPE_TEXT.get(node_type)
    return translate() if translate is not None else NODE_TYPE_LABELS.get(node_type, node_type)


def port_label(port: str) -> str:
    """Display name of a port id in the UI language (unknown and technical ids are returned as they are)."""
    translate = _PORT_TEXT.get(port)
    return translate() if translate is not None else port


def create_node(node_type: str, node_id: str, **kwargs: Any) -> BaseNode:
    """Instantiate a node by its type identifier."""
    cls = NODE_REGISTRY.get(node_type, BaseNode)
    return cls(id=node_id, title=kwargs.pop("title", node_id), **kwargs)
