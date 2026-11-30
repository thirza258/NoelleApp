"""Stable Audio 3 text-to-audio (sound effects) through Stability AI's ``stable-audio-3`` library.

The library pins torch==2.7.1 and is only published on GitHub, so it is installed into a
``stable-audio`` runtime environment (see :mod:`noelle.runtime.environment_manager`), never into
Noelle's own Python. Imported lazily: without the package, :meth:`StableAudioEngine.load` raises
:class:`DependencyMissing` with the environment to build.

``StableAudioModel.from_pretrained`` only accepts short model names ("small-sfx") and resolves them
through the Hugging Face cache. Noelle already has the snapshot on disk, so the engine first builds
the model from the snapshot's ``model_config.json`` + ``model.safetensors`` exactly the way
``from_pretrained`` does, and falls back to the short name when the library's loader is not available.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

from noelle import paths
from noelle.runtime import audio_dsp
from noelle.runtime.errors import BadRequest, DependencyMissing, LoadFailed

log = logging.getLogger("noelle.models.stable-audio")

DEFAULT_DURATION_S = 7.0
MIN_DURATION_S = 1.0
MAX_DURATION_S = 120.0  # the small models' limit (stable-audio-3 README)
DEFAULT_SAMPLE_RATE = 44_100
_OPTION_KEYS = ("duration", "steps", "cfg_scale", "seed", "negative_prompt")


def clamp_duration(value: Any, default: float = DEFAULT_DURATION_S) -> float:
    """Seconds of audio to generate, clamped to what the small Stable Audio 3 models support."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = default
    if seconds != seconds:  # NaN
        seconds = default
    return max(MIN_DURATION_S, min(MAX_DURATION_S, seconds))


def short_model_name(model_id: str | None, source: str | None = None) -> str | None:
    """``stabilityai/stable-audio-3-small-sfx`` (or its HF cache folder) -> ``small-sfx``."""
    for text in (model_id or "", source or ""):
        match = re.search(r"stable-audio-3-([A-Za-z0-9][A-Za-z0-9._-]*?)(?:/|\\|$)", text.replace("--", "/"))
        if match:
            return match.group(1)
    return None


def _resolve_device(device: str | None) -> str:
    if device in ("cuda", "mps", "cpu") or (device or "").startswith("cuda:"):
        return str(device)
    import torch  # only for "auto"

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _to_frames(audio: Any) -> Any:
    """Library output -> float32 ndarray shaped (frames, channels)."""
    import numpy as np

    if isinstance(audio, Mapping):
        audio = audio.get("audio", audio.get("waveform"))
    if isinstance(audio, (list, tuple)) and audio and not isinstance(audio[0], (int, float)):
        audio = audio[0]
    if hasattr(audio, "detach"):
        audio = audio.detach()
        if hasattr(audio, "float"):
            audio = audio.float()
        audio = audio.cpu().numpy()
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 3:  # (batch, channels, frames)
        data = data[0]
    if data.ndim == 1:
        return data.reshape(-1, 1)
    if data.ndim != 2:
        raise LoadFailed(f"Stable Audio returned audio with an unexpected shape {tuple(data.shape)}.")
    # (channels, frames) -> (frames, channels); channel counts are tiny compared to frame counts
    return data.T if data.shape[0] <= 8 and data.shape[1] > data.shape[0] else data


class StableAudioEngine:
    engine = "stable-audio"
    model_type = "stable-audio-3"

    def __init__(self, model: Any, sampling_rate: int, device: str) -> None:
        self.model = model
        self.sampling_rate = int(sampling_rate)
        self.device = device
        self._request_extras: dict[str, Any] = {}

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, source: str, *, device: str = "auto", precision: str = "auto", model_id: str | None = None,
             **kwargs: Any) -> StableAudioEngine:
        try:
            from stable_audio_3 import StableAudioModel
        except ImportError as exc:
            raise DependencyMissing(
                "Stable Audio 3 needs Stability AI's 'stable-audio-3' package, which is not installed in the "
                "runtime.",
                hint="Use 'Fix runtime environment…' on the model page to build a 'stable-audio' runtime "
                     "environment (or run: noelle env create stable-audio --profile stable-audio), then load "
                     "the model again.",
                component="stable-audio") from exc
        target = _resolve_device(device)
        half = target.startswith("cuda") and precision not in ("fp32", "float32")
        model = cls._load_snapshot(StableAudioModel, source, target, half)
        if model is None:
            name = short_model_name(model_id, source)
            if not name:
                raise LoadFailed("Could not tell which Stable Audio 3 model this is.",
                                 hint="Download the model from its Hugging Face page "
                                      "(stabilityai/stable-audio-3-…) and load it again.")
            model = StableAudioModel.from_pretrained(name, device=target, model_half=half)
        return cls(model, cls._sample_rate(model, source), target)

    @staticmethod
    def _load_snapshot(model_class: Any, source: str, device: str, half: bool) -> Any:
        """Build the model from the local snapshot like ``from_pretrained`` does (None if not possible)."""
        root = Path(source)
        config_path, weights = root / "model_config.json", root / "model.safetensors"
        if not (config_path.is_file() and weights.is_file()):
            return None
        try:
            from stable_audio_3.loading_utils import load_diffusion_cond
        except ImportError:
            log.info("stable_audio_3.loading_utils is unavailable; loading by model name instead")
            return None
        model_config = json.loads(config_path.read_text(encoding="utf-8"))
        inner = load_diffusion_cond(model_config, str(weights), device=device, model_half=half)
        inner.use_lora = False
        inner.lora_names = []
        return model_class(inner, model_config, device, half)

    @staticmethod
    def _sample_rate(model: Any, source: str) -> int:
        inner = getattr(model, "model", None)
        config = getattr(model, "model_config", None)
        candidates = (getattr(inner, "sample_rate", None), getattr(model, "sample_rate", None),
                      config.get("sample_rate") if isinstance(config, Mapping) else None)
        for value in candidates:
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                return int(value)
        try:
            config = json.loads((Path(source) / "model_config.json").read_text(encoding="utf-8"))
            if int(config.get("sample_rate") or 0) > 0:
                return int(config["sample_rate"])
        except (OSError, ValueError, TypeError):
            pass
        return DEFAULT_SAMPLE_RATE

    # ------------------------------------------------------------- generate
    def set_request_extras(self, extras: Mapping[str, Any] | None) -> None:
        """Per-request options from the payload's ``extras`` (delivered by the model manager)."""
        self._request_extras = dict(extras or {})

    def synthesize(self, text: str, *, voice: int | str = 0, speed: float = 1.0, pitch: float = 0.0,
                   extras: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        """Generate a sound effect for the prompt ``text``. ``voice``/``speed``/``pitch`` do not apply."""
        import numpy as np
        import soundfile as sf

        if self.model is None:
            raise LoadFailed("The Stable Audio model was released; load it again.")
        prompt = str(text or "").strip()
        if not prompt:
            raise BadRequest("Describe the sound to generate: the prompt is empty.")
        options = {**self._request_extras, **dict(extras or {}),
                   **{key: value for key, value in kwargs.items() if key in _OPTION_KEYS}}
        duration = clamp_duration(options.get("duration"))
        call: dict[str, Any] = {"prompt": prompt,
                                "duration": int(duration) if float(duration).is_integer() else duration}
        if options.get("steps") not in (None, ""):
            call["steps"] = max(1, min(250, int(options["steps"])))
        if options.get("cfg_scale") not in (None, ""):
            call["cfg_scale"] = float(options["cfg_scale"])
        if options.get("seed") not in (None, ""):
            call["seed"] = int(options["seed"])
        if str(options.get("negative_prompt") or "").strip():
            call["negative_prompt"] = str(options["negative_prompt"]).strip()

        t0 = time.perf_counter()
        frames = _to_frames(self.model.generate(**call))
        elapsed = time.perf_counter() - t0
        frames = audio_dsp.peak_normalize(frames)
        path = paths.outputs_dir() / f"stable-audio-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), frames, self.sampling_rate, subtype="PCM_16")
        seconds = len(frames) / self.sampling_rate if self.sampling_rate else 0.0
        mono = np.asarray(frames, dtype=np.float32).mean(axis=1)
        return {"audio_path": str(path), "sampling_rate": self.sampling_rate, "duration_s": seconds,
                "channels": int(frames.shape[1]),
                "metrics": {"total_ms": elapsed * 1000.0, "real_time_factor": elapsed / seconds if seconds else None,
                            "engine": self.engine, "requested_duration_s": duration},
                "envelope": audio_dsp.waveform_envelope(mono, 600)}

    def release(self) -> None:
        self.model = None
