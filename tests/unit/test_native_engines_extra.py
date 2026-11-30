"""OmniVoice (out-of-process bridge) and Stable Audio 3 engines: protocol, dispatch, UI wiring.

No real model, no network, no pip: the bridge tests run small fake bridges (or the real bridge
script against fake ``omnivoice``/``torch`` packages) with the test interpreter.
"""

from __future__ import annotations

import importlib.machinery
import inspect
import json
import logging
import math
import os
import struct
import sys
import time
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from noelle.runtime import runnability  # noqa: E402
from noelle.runtime.errors import BadRequest, DependencyMissing, LoadFailed  # noqa: E402
from noelle.runtime.native import omnivoice_engine as ov  # noqa: E402
from noelle.runtime.native import stable_audio_engine as sa  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "checkpoints"

# A stand-in for the real bridge: same JSON-lines protocol, no OmniVoice, stdlib only.
FAKE_BRIDGE = r'''
import json, math, os, struct, sys, time, wave

MARKER = "NOELLE_BRIDGE "


def send(message):
    sys.stdout.write(MARKER + json.dumps(message) + "\n")
    sys.stdout.flush()


print("library noise on stdout before the handshake", flush=True)
sys.stderr.write("fake bridge: warming up\n")
sys.stderr.flush()
send({"id": 0, "ok": True, "result": {"event": "ready", "pid": os.getpid()}})
for line in sys.stdin:
    request = json.loads(line)
    op, rid = request.get("op"), request.get("id")
    if op == "shutdown":
        send({"id": rid, "ok": True, "result": {}})
        break
    if op == "load":
        if os.environ.get("FAKE_HANG_LOAD"):
            time.sleep(60)
        send({"id": rid, "ok": True, "result": {"device": request.get("device"), "dtype": request.get("dtype"),
                                                "sampling_rate": 24000, "load_s": 0.01, "torch": "fake"}})
        continue
    text = request.get("text", "")
    if "hang" in text:
        time.sleep(60)
    if "crash" in text:
        sys.stderr.write("echoing the request: " + text + "\n")
        sys.stderr.flush()
        os._exit(3)
    frames = int(24000 * float(request.get("duration") or 0.5))
    with wave.open(request["output"], "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 10.0))) for i in range(frames)))
    with open(os.environ["FAKE_BRIDGE_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps(request) + "\n")
    send({"id": rid, "ok": True, "result": {"path": request["output"], "sampling_rate": 24000, "samples": frames}})
'''

FAKE_TORCH = '''
__version__ = "0.0-fake"
float16, float32, bfloat16 = "float16", "float32", "bfloat16"


class _Probe:
    @staticmethod
    def is_available():
        return False


cuda = _Probe()


class backends:
    mps = _Probe()
'''

FAKE_OMNIVOICE = '''
import json
import os

import numpy as np


class OmniVoice:
    sampling_rate = 24000

    def __init__(self, path, device_map, dtype):
        self.path, self.device_map, self.dtype = path, device_map, dtype

    @classmethod
    def from_pretrained(cls, path, device_map=None, dtype=None):
        if not os.path.isdir(path):
            raise FileNotFoundError("no model folder at " + path)
        print("omnivoice: loading weights (stdout noise)")
        return cls(path, device_map, dtype)

    def generate(self, text, **kwargs):
        if "explode" in text:
            raise ValueError("cannot say: " + text)
        with open(os.environ["FAKE_OMNIVOICE_LOG"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"device_map": self.device_map, "dtype": str(self.dtype), **kwargs}) + "\\n")
        frames = int(24000 * float(kwargs.get("duration") or 0.25))
        t = np.arange(frames, dtype=np.float32) / 24000.0
        return [(0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)]
'''


def _reference_wav(path: Path, seconds: float = 0.2) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"".join(struct.pack("<h", int(4000 * math.sin(i / 5.0)))
                                    for i in range(int(16000 * seconds))))
    return path


def _logged(caplog: pytest.LogCaptureFixture, text: str, timeout: float = 5.0) -> str:
    """All captured log text once ``text`` appears (bridge stderr is read on a background thread)."""
    deadline = time.monotonic() + timeout
    while True:
        logged = "\n".join(record.getMessage() for record in caplog.records)
        if text in logged or time.monotonic() > deadline:
            return logged
        time.sleep(0.05)


def _read_log(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture
def fake_bridge(tmp_path: Path) -> dict[str, Any]:
    script = tmp_path / "fake_bridge.py"
    script.write_text(FAKE_BRIDGE, encoding="utf-8")
    log = tmp_path / "bridge-requests.jsonl"
    env = {**os.environ, "FAKE_BRIDGE_LOG": str(log), "PYTHONIOENCODING": "utf-8"}
    env.pop("FAKE_HANG_LOAD", None)
    model = tmp_path / "OmniVoice"
    model.mkdir()
    return {"script": script, "log": log, "env": env, "model": model}


def _load(fake: dict[str, Any], **kwargs: Any) -> ov.OmniVoiceEngine:
    options = {"device": "cpu", "python": sys.executable, "script": fake["script"], "env": fake["env"],
               "model_id": "k2-fsa/OmniVoice", "start_timeout": 30.0, "load_timeout": 30.0, "request_timeout": 30.0}
    options.update(kwargs)
    return ov.OmniVoiceEngine.load(str(fake["model"]), **options)


# ---------------------------------------------------------------------------
# OmniVoice bridge protocol (fake bridge)
# ---------------------------------------------------------------------------


def test_bridge_spawns_and_synthesizes_a_wav(fake_bridge: dict[str, Any], tmp_path: Path) -> None:
    engine = _load(fake_bridge)
    try:
        assert engine.bridge is not None and engine.bridge.alive
        assert engine.load_info["device"] == "cpu" and engine.load_info["dtype"] == "float32"
        reference = _reference_wav(tmp_path / "ref.wav")
        result = engine.synthesize("Hello from the bridge", speed=1.25, extras={
            "ref_audio": str(reference), "ref_text": "Reference words", "instruct": "calm"})
        assert Path(result["audio_path"]).is_file()
        assert result["sampling_rate"] == 24000 and abs(result["duration_s"] - 0.5) < 0.01
        assert result["metrics"]["engine"] == "omnivoice" and result["metrics"]["mode"] == "clone"
        assert result["envelope"] and max(result["envelope"]) > 0.5  # peak-normalised output
        request = _read_log(fake_bridge["log"])[-1]
        assert request["op"] == "synthesize" and request["text"] == "Hello from the bridge"
        assert request["ref_audio"] == str(reference.resolve()) and request["ref_text"] == "Reference words"
        assert request["instruct"] == "calm" and request["speed"] == 1.25
        # user text travels on stdin only, never on the command line
        assert not any("Hello" in part for part in engine.bridge.command)
        assert "--parent-pid" in engine.bridge.command
    finally:
        engine.release()


def test_auto_and_design_modes_and_duration(fake_bridge: dict[str, Any]) -> None:
    engine = _load(fake_bridge)
    try:
        auto = engine.synthesize("No reference at all")
        assert auto["metrics"]["mode"] == "auto"
        design = engine.synthesize("Designed voice", extras={"instruct": "female, low pitch", "duration": 0.75})
        assert design["metrics"]["mode"] == "design" and abs(design["duration_s"] - 0.75) < 0.01
        auto_request, design_request = _read_log(fake_bridge["log"])[-2:]
        assert "ref_audio" not in auto_request and "instruct" not in auto_request and "speed" not in auto_request
        assert design_request["instruct"] == "female, low pitch" and design_request["duration"] == 0.75
        # options delivered by the model manager (payload "extras") are used too
        engine.set_request_extras({"instruct": "whisper"})
        engine.synthesize("Spec extras")
        assert _read_log(fake_bridge["log"])[-1]["instruct"] == "whisper"
    finally:
        engine.release()


def test_release_terminates_the_child(fake_bridge: dict[str, Any]) -> None:
    engine = _load(fake_bridge)
    bridge = engine.bridge
    assert bridge is not None and bridge.proc is not None and bridge.proc.poll() is None
    engine.release()
    assert bridge.proc.poll() is not None
    assert engine.bridge is None
    engine.release()  # idempotent
    with pytest.raises(LoadFailed, match="unloaded"):
        engine.synthesize("after release")


def test_request_timeout_kills_the_child_and_next_request_respawns(fake_bridge: dict[str, Any]) -> None:
    engine = _load(fake_bridge, request_timeout=1.5)
    try:
        first = engine.bridge
        assert first is not None
        started = time.monotonic()
        with pytest.raises(ov.BridgeTimeout) as timeout:
            engine.synthesize("please hang forever")
        assert time.monotonic() - started < 15
        assert timeout.value.code == "TIMEOUT"
        assert first.proc is not None and first.proc.poll() is not None  # stopped, not leaked
        result = engine.synthesize("works again")
        assert Path(result["audio_path"]).is_file()
        assert engine.bridge is not None and engine.bridge is not first and engine.bridge.alive
    finally:
        engine.release()


def test_load_timeout_kills_the_child(fake_bridge: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[ov.BridgeProcess] = []
    original = ov.BridgeProcess.start

    def record(self: ov.BridgeProcess, timeout: float = ov.START_TIMEOUT_S) -> dict[str, Any]:
        started.append(self)
        return original(self, timeout)

    monkeypatch.setattr(ov.BridgeProcess, "start", record)
    fake_bridge["env"]["FAKE_HANG_LOAD"] = "1"
    with pytest.raises(ov.BridgeTimeout):
        _load(fake_bridge, load_timeout=1.0)
    assert len(started) == 1 and started[0].proc is not None and started[0].proc.poll() is not None


def test_crash_reports_exit_and_keeps_user_text_out_of_the_log(fake_bridge: dict[str, Any],
                                                               caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="noelle.models")
    engine = _load(fake_bridge)
    try:
        with pytest.raises(ov.BridgeError, match="exited") as crashed:
            engine.synthesize("my private sentence, crash now")
        assert "exit code 3" in crashed.value.message
        logged = _logged(caplog, "echoing the request: [redacted]")
        assert "fake bridge: warming up" in logged  # stderr reaches models.log
        assert "echoing the request: [redacted]" in logged
        assert "my private sentence" not in logged and "my private sentence" not in crashed.value.message
    finally:
        engine.release()


def test_input_validation_happens_before_the_bridge(fake_bridge: dict[str, Any], tmp_path: Path) -> None:
    engine = _load(fake_bridge)
    try:
        with pytest.raises(BadRequest, match="empty"):
            engine.synthesize("   ")
        with pytest.raises(BadRequest, match="transcript"):
            engine.synthesize("clone me", extras={"ref_audio": str(_reference_wav(tmp_path / "r.wav"))})
        with pytest.raises(BadRequest, match="reference audio"):
            engine.synthesize("clone me", extras={"ref_text": "words"})
        with pytest.raises(BadRequest, match="not found"):
            engine.synthesize("clone me", extras={"ref_audio": str(tmp_path / "missing.wav"), "ref_text": "x"})
        assert not any(row.get("op") == "synthesize" for row in _read_log(fake_bridge["log"]))
    finally:
        engine.release()


def test_load_without_the_environment_needs_the_component(tmp_path: Path) -> None:
    with pytest.raises(DependencyMissing) as missing:
        ov.OmniVoiceEngine.load(str(tmp_path))
    assert missing.value.extra.get("component") == "omnivoice"
    assert "omnivoice" in (missing.value.hint or "")


def test_device_and_dtype_mapping() -> None:
    assert ov.device_map("cuda") == "cuda:0" and ov.device_map("cuda:1") == "cuda:1"
    assert ov.device_map("mps") == "mps" and ov.device_map("cpu") == "cpu" and ov.device_map("auto") == "auto"
    assert ov.dtype_name("cuda:0") == "float16" and ov.dtype_name("cuda:0", "bf16") == "bfloat16"
    assert ov.dtype_name("cuda:0", "fp32") == "float32"
    assert ov.dtype_name("mps") == "float32" and ov.dtype_name("cpu") == "float32"
    assert ov.dtype_name("auto") is None


def test_bridge_env_keeps_noelle_out_of_the_child(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "/somewhere/noelle")
    monkeypatch.setenv("NOELLE_WORKER_TOKEN", "secret-token")
    monkeypatch.setenv("HF_TOKEN", "hf_abcdefghijklmnopqrstuvwxyz")
    env = ov.bridge_env()
    assert "PYTHONPATH" not in env and "NOELLE_WORKER_TOKEN" not in env and "HF_TOKEN" not in env
    assert env["HF_HUB_OFFLINE"] == "1" and env["PYTHONNOUSERSITE"] == "1"


def test_bridge_script_is_written_once_under_runtime(tmp_path: Path) -> None:
    from noelle import paths

    path = ov.bridge_script_path()
    assert path.parent == paths.runtime_dir() / "bridges"
    assert path.read_text(encoding="utf-8") == ov.BRIDGE_SCRIPT
    mtime = path.stat().st_mtime_ns
    assert ov.bridge_script_path() == path and path.stat().st_mtime_ns == mtime
    compile(ov.BRIDGE_SCRIPT, "omnivoice_bridge.py", "exec")


# ---------------------------------------------------------------------------
# The real bridge script against fake omnivoice/torch packages
# ---------------------------------------------------------------------------


@pytest.fixture
def real_bridge(tmp_path: Path) -> dict[str, Any]:
    fakes = tmp_path / "fakes"
    (fakes / "omnivoice").mkdir(parents=True)
    (fakes / "torch").mkdir()
    (fakes / "omnivoice" / "__init__.py").write_text(FAKE_OMNIVOICE, encoding="utf-8")
    (fakes / "torch" / "__init__.py").write_text(FAKE_TORCH, encoding="utf-8")
    log = tmp_path / "omnivoice-calls.jsonl"
    env = ov.bridge_env()
    env.update(PYTHONPATH=str(fakes), FAKE_OMNIVOICE_LOG=str(log))
    model = tmp_path / "snapshot"
    model.mkdir()
    return {"env": env, "log": log, "model": model}


def test_real_bridge_script_drives_omnivoice(real_bridge: dict[str, Any], tmp_path: Path,
                                             caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="noelle.models")
    engine = ov.OmniVoiceEngine.load(str(real_bridge["model"]), device="auto", python=sys.executable,
                                     env=real_bridge["env"], model_id="k2-fsa/OmniVoice", start_timeout=60.0,
                                     load_timeout=60.0, request_timeout=60.0)
    try:
        assert engine.load_info["device"] == "cpu" and engine.load_info["dtype"] == "float32"
        assert engine.load_info["torch"] == "0.0-fake"
        auto = engine.synthesize("Plain sentence")
        assert Path(auto["audio_path"]).is_file() and auto["sampling_rate"] == 24000
        assert abs(auto["duration_s"] - 0.25) < 0.01
        reference = _reference_wav(tmp_path / "voice.wav")
        clone = engine.synthesize("Cloned sentence", speed=1.5, extras={
            "ref_audio": str(reference), "ref_text": "the reference words", "duration": 0.5, "num_step": 16})
        assert abs(clone["duration_s"] - 0.5) < 0.01 and clone["metrics"]["mode"] == "clone"
        calls = _read_log(real_bridge["log"])
        assert calls[0] == {"device_map": "cpu", "dtype": "float32"}
        assert calls[1]["ref_audio"] == str(reference.resolve()) and calls[1]["ref_text"] == "the reference words"
        assert calls[1]["speed"] == 1.5 and calls[1]["duration"] == 0.5 and calls[1]["num_step"] == 16

        with pytest.raises(ov.BridgeError, match="ValueError") as failed:
            engine.synthesize("please explode politely")
        assert "please explode politely" not in failed.value.message
        assert engine.bridge is not None and engine.bridge.alive  # a library error does not kill the bridge
        logged = _logged(caplog, "stdout noise")
        assert "stdout noise" in logged  # library prints were moved to stderr, not into the protocol
        assert "please explode politely" not in logged
    finally:
        engine.release()


def test_real_bridge_reports_a_missing_snapshot(real_bridge: dict[str, Any], tmp_path: Path) -> None:
    missing = tmp_path / "models--k2-fsa--OmniVoice" / "snapshots" / "abc123"
    with pytest.raises(LoadFailed, match="OmniVoice could not load k2-fsa/OmniVoice") as failed:
        ov.OmniVoiceEngine.load(str(missing), device="cpu", python=sys.executable, env=real_bridge["env"],
                                model_id="k2-fsa/OmniVoice", start_timeout=60.0, load_timeout=60.0)
    assert str(missing) not in failed.value.message  # the cache path is replaced by the model id


# ---------------------------------------------------------------------------
# Stable Audio 3
# ---------------------------------------------------------------------------


class _TensorLike:
    """Mimics torch.Tensor's detach().float().cpu().numpy() chain."""

    def __init__(self, data: np.ndarray) -> None:
        self.data = data

    def detach(self) -> _TensorLike:
        return self

    def float(self) -> _TensorLike:
        return self

    def cpu(self) -> _TensorLike:
        return self

    def numpy(self) -> np.ndarray:
        return self.data


def _fake_stable_audio(monkeypatch: pytest.MonkeyPatch, *, with_loader: bool) -> SimpleNamespace:
    calls = SimpleNamespace(from_pretrained=[], generate=[], loader=[])

    class Inner:
        sample_rate = 44100

    class StableAudioModel:
        def __init__(self, model: Any, model_config: dict[str, Any], device: str, model_half: bool) -> None:
            self.model, self.model_config, self.device, self.model_half = model, model_config, device, model_half

        @staticmethod
        def from_pretrained(model_name: str, device: str | None = None, model_half: bool = True) -> Any:
            calls.from_pretrained.append((model_name, device, model_half))
            return StableAudioModel(Inner(), {"sample_rate": 44100}, device or "cpu", model_half)

        def generate(self, prompt: str | None = None, duration: float = 120, **kwargs: Any) -> Any:
            calls.generate.append({"prompt": prompt, "duration": duration, **kwargs})
            frames = int(duration * self.model.sample_rate)
            t = np.arange(frames, dtype=np.float32) / self.model.sample_rate
            stereo = np.stack([np.sin(2 * np.pi * 330 * t), np.sin(2 * np.pi * 440 * t)]) * 0.2
            return _TensorLike(stereo[None, :, :].astype(np.float32))  # (batch, channels, frames)

    package = types.ModuleType("stable_audio_3")
    package.__spec__ = importlib.machinery.ModuleSpec("stable_audio_3", None, is_package=True)
    package.__path__ = []  # type: ignore[attr-defined]
    package.StableAudioModel = StableAudioModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stable_audio_3", package)
    if with_loader:
        loading = types.ModuleType("stable_audio_3.loading_utils")

        def load_diffusion_cond(model_config: dict[str, Any], ckpt_path: str, device: str = "cuda",
                                model_half: bool = False) -> Any:
            calls.loader.append((model_config, ckpt_path, device, model_half))
            return Inner()

        loading.load_diffusion_cond = load_diffusion_cond  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "stable_audio_3.loading_utils", loading)
    else:
        monkeypatch.setitem(sys.modules, "stable_audio_3.loading_utils", None)
    return calls


def test_stable_audio_dependency_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "stable_audio_3", None)
    with pytest.raises(DependencyMissing) as missing:
        sa.StableAudioEngine.load(str(FIXTURES / "tts" / "stable-audio-3"), device="cpu")
    assert missing.value.extra.get("component") == "stable-audio"
    assert "stable-audio" in (missing.value.hint or "")


def test_stable_audio_loads_the_local_snapshot_and_honours_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_stable_audio(monkeypatch, with_loader=True)
    snapshot = FIXTURES / "tts" / "stable-audio-3"
    engine = sa.StableAudioEngine.load(str(snapshot), device="cpu", model_id="stabilityai/stable-audio-3-small-sfx")
    assert calls.from_pretrained == []  # built from the snapshot files, no Hub name lookup
    config, ckpt, device, half = calls.loader[0]
    assert ckpt == str(snapshot / "model.safetensors") and device == "cpu" and half is False
    assert config["sample_rate"] == 44100 and engine.sampling_rate == 44100

    result = engine.synthesize("door slam in a hallway", extras={"duration": 2.5})
    assert calls.generate[-1]["duration"] == 2.5 and calls.generate[-1]["prompt"] == "door slam in a hallway"
    import soundfile as sf

    info = sf.info(result["audio_path"])
    assert info.samplerate == 44100 and info.channels == 2 and info.frames == int(2.5 * 44100)
    assert abs(result["duration_s"] - 2.5) < 1e-6 and result["channels"] == 2
    assert result["metrics"]["engine"] == "stable-audio" and result["metrics"]["requested_duration_s"] == 2.5
    assert result["envelope"]

    engine.synthesize("rain on a tin roof")  # default: 7 seconds
    assert calls.generate[-1]["duration"] == 7
    engine.synthesize("thunder", extras={"duration": 500, "steps": 12, "seed": 3, "cfg_scale": 7})
    assert calls.generate[-1]["duration"] == 120 and calls.generate[-1]["steps"] == 12
    assert calls.generate[-1]["seed"] == 3 and calls.generate[-1]["cfg_scale"] == 7.0
    engine.set_request_extras({"duration": 3})  # model-manager delivered payload extras
    engine.synthesize("glass breaking")
    assert calls.generate[-1]["duration"] == 3
    with pytest.raises(BadRequest):
        engine.synthesize("  ")
    engine.release()
    with pytest.raises(LoadFailed):
        engine.synthesize("after release")


def test_stable_audio_falls_back_to_the_model_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _fake_stable_audio(monkeypatch, with_loader=False)
    engine = sa.StableAudioEngine.load(str(FIXTURES / "tts" / "stable-audio-3"), device="cpu",
                                       model_id="stabilityai/stable-audio-3-small-sfx")
    assert calls.from_pretrained == [("small-sfx", "cpu", False)]
    assert engine.sampling_rate == 44100
    with pytest.raises(LoadFailed, match="Could not tell"):
        sa.StableAudioEngine.load(str(tmp_path), device="cpu", model_id="someone/odd-audio-model")


def test_stable_audio_helpers() -> None:
    assert sa.short_model_name("stabilityai/stable-audio-3-small-sfx") == "small-sfx"
    assert sa.short_model_name(None, "/c/models--stabilityai--stable-audio-3-small-music/snapshots/a1") == "small-music"
    assert sa.short_model_name(None, "C:\\hf\\models--stabilityai--stable-audio-3-medium\\snapshots\\b2") == "medium"
    assert sa.short_model_name("org/other") is None
    assert sa.clamp_duration(None) == 7.0 and sa.clamp_duration("abc") == 7.0
    assert sa.clamp_duration(0.1) == 1.0 and sa.clamp_duration(1000) == 120.0 and sa.clamp_duration(12.5) == 12.5


# ---------------------------------------------------------------------------
# Registry, adapters and model-manager dispatch
# ---------------------------------------------------------------------------


def _fake_environment(name: str, profiles: list[str]) -> Path:
    from noelle import paths
    from noelle.runtime import environment_manager

    root = paths.environments_dir() / name
    python = environment_manager.python_path(root)
    python.parent.mkdir(parents=True)
    python.write_text("")
    (root / "pyvenv.cfg").write_text("home = /usr/bin\n")
    environment_manager.write_manifest(root, {"name": name, "profiles": profiles, "created_at": 1.0})
    return python


def test_registry_lists_the_new_engines() -> None:
    from noelle.runtime.native.registry import detect_native_engines, native_backends

    statuses = {status.engine_id: status for status in detect_native_engines()}
    omnivoice, stable = statuses["omnivoice"], statuses["stable-audio"]
    assert omnivoice.environment == "omnivoice" and omnivoice.installed is False
    assert "own Python" in (omnivoice.reason or "") and omnivoice.to_dict()["environment"] == "omnivoice"
    assert stable.module == "stable_audio_3" and stable.component == "stable-audio" and stable.environment is None
    _fake_environment("ov", ["base", "omnivoice"])
    assert native_backends()["omnivoice"] is True


def test_adapter_factory_resolves_the_new_engines() -> None:
    from noelle.runtime.adapters.factory import get_adapter_spec

    omni = get_adapter_spec(family="tts", library="omnivoice")
    assert omni.engine == "omnivoice" and omni.class_name == "OmniVoiceEngine"
    assert omni.adapter_class() is ov.OmniVoiceEngine
    assert get_adapter_spec(family="tts", library=None, model_type="omnivoice").engine == "omnivoice"
    stable = get_adapter_spec(family="tts", library="stable-audio-3")
    assert stable.engine == "stable-audio" and stable.adapter_class() is sa.StableAudioEngine
    assert get_adapter_spec(family="tts", library="transformers").engine == "transformers"
    assert get_adapter_spec(family="tts", library="kokoro").class_name == "TtsEngine"  # unchanged


def test_model_manager_dispatches_omnivoice(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.runtime.model_manager import ModelManager, ModelSpec

    _fake_environment("auto-omnivoice", ["base", "omnivoice"])
    seen: dict[str, Any] = {}

    def fake_load(source: str, **kwargs: Any) -> Any:
        seen.update(source=source, **kwargs)
        return SimpleNamespace(engine="omnivoice")

    monkeypatch.setattr(ov.OmniVoiceEngine, "load", staticmethod(fake_load))
    manager = object.__new__(ModelManager)
    source = str(FIXTURES / "tts" / "omnivoice")
    # no library_name: recognised by config model_type, like a snapshot imported from disk
    engine, name = manager._load_engine(ModelSpec(model_id="k2-fsa/OmniVoice", task="text-to-speech"), source, "mps")
    assert name == "omnivoice" and seen["source"] == source and seen["device"] == "mps"
    assert seen["model_id"] == "k2-fsa/OmniVoice"


def test_model_manager_dispatches_stable_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.runtime.model_manager import ModelManager, ModelSpec

    facts = runnability.RuntimeFacts(backends={"stable-audio": True})
    monkeypatch.setattr(runnability, "collect_runtime_facts", lambda: facts)
    seen: dict[str, Any] = {}

    def fake_load(source: str, **kwargs: Any) -> Any:
        seen.update(source=source, **kwargs)
        return SimpleNamespace(engine="stable-audio")

    monkeypatch.setattr(sa.StableAudioEngine, "load", staticmethod(fake_load))
    manager = object.__new__(ModelManager)
    spec = ModelSpec(model_id="stabilityai/stable-audio-3-small-sfx", task="text-to-audio",
                     library_name="stable-audio-3")
    engine, name = manager._load_engine(spec, str(FIXTURES / "tts" / "stable-audio-3"), "cpu")
    assert name == "stable-audio" and seen["model_id"] == spec.model_id

    missing = runnability.RuntimeFacts(backends={"stable-audio": False})
    monkeypatch.setattr(runnability, "collect_runtime_facts", lambda: missing)
    with pytest.raises(DependencyMissing) as error:
        manager._load_engine(spec, str(FIXTURES / "tts" / "stable-audio-3"), "cpu")
    assert error.value.extra.get("component") == "stable-audio"


def test_payload_extras_reach_engines_through_the_spec() -> None:
    from noelle.runtime.model_manager import ModelSpec, _deliver_request_extras

    spec = ModelSpec.from_payload({"model_id": "org/m", "task": "text-to-audio", "extras": {"duration": 4}})
    assert spec.extras == {"duration": 4}
    assert spec.key("cpu") == ModelSpec.from_payload({"model_id": "org/m", "task": "text-to-audio"}).key("cpu")
    assert ModelSpec.from_payload({"model_id": "org/m", "extras": "junk"}).extras == {}

    class Engine:
        received: dict[str, Any] | None = None

        def set_request_extras(self, extras: dict[str, Any]) -> None:
            self.received = extras

    engine = Engine()
    _deliver_request_extras(engine, spec)
    assert engine.received == {"duration": 4}
    _deliver_request_extras(object(), spec)  # engines without the hook are left alone


def test_transformers_tts_accepts_extras() -> None:
    from noelle.runtime.pipelines import TtsEngine

    params = inspect.signature(TtsEngine.synthesize).parameters
    assert "extras" in params and any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


# ---------------------------------------------------------------------------
# UI: audio playground controls and the model-page licence notice
# ---------------------------------------------------------------------------


class _Runtime:
    def __init__(self) -> None:
        self.requests: list[tuple[Any, dict[str, Any]]] = []

    def request(self, cmd: Any, payload: dict[str, Any]) -> Any:
        from PySide6.QtCore import QObject, Signal

        class Handle(QObject):
            status = Signal(dict)
            finished = Signal(dict)
            failed = Signal(dict)

            def cancel(self) -> None:
                pass

        self.requests.append((cmd, payload))
        self.handle = Handle()
        return self.handle


def test_tts_engine_for_payloads() -> None:
    from noelle.app.ui.widgets.playgrounds.audio_playground import tts_engine_for

    assert tts_engine_for({}) == "speech" and tts_engine_for(None) == "speech"
    assert tts_engine_for({"library_name": "stable-audio-3"}) == "stable-audio"
    assert tts_engine_for({"model_id": "stabilityai/stable-audio-3-small-sfx"}) == "stable-audio"
    assert tts_engine_for({"library_name": "omnivoice"}) == "omnivoice"
    assert tts_engine_for({"model_id": "k2-fsa/OmniVoice"}) == "omnivoice"
    assert tts_engine_for({"library_name": "transformers", "model_id": "x/omnivoice-ft"}) == "speech"


def test_stable_audio_playground_sends_duration(qtbot: Any) -> None:
    from noelle.app.ui.widgets.playgrounds.audio_playground import SFX_PROMPT, AudioPlayground
    from noelle.runtime import tasks
    from noelle.runtime.protocol import Command

    runtime = _Runtime()
    payload = {"model_id": "stabilityai/stable-audio-3-small-sfx", "task": "text-to-audio",
               "library_name": "stable-audio-3"}
    page = AudioPlayground(SimpleNamespace(toast=lambda *_a, **_k: None, runtime=runtime), lambda: dict(payload),
                           tasks.TTS)
    qtbot.addWidget(page)
    assert page.tts_kind == "stable-audio"
    assert not page.duration.isHidden() and page.voice.isHidden() and page.reference_row.isHidden()
    assert page.duration.value() == 7.0 and page.text.toPlainText() == SFX_PROMPT
    page.duration.setValue(12.5)
    page._synthesize()
    cmd, sent = runtime.requests[-1]
    assert cmd == Command.SYNTHESIZE_SPEECH and sent["extras"] == {"duration": 12.5}
    assert sent["model_id"] == payload["model_id"] and sent["text"] == SFX_PROMPT


def test_omnivoice_playground_sends_reference_extras(qtbot: Any, tmp_path: Path) -> None:
    from noelle.app.ui.widgets.playgrounds.audio_playground import AudioPlayground
    from noelle.runtime import tasks

    runtime = _Runtime()
    page = AudioPlayground(SimpleNamespace(toast=lambda *_a, **_k: None, runtime=runtime),
                           lambda: {"model_id": "k2-fsa/OmniVoice", "library_name": "omnivoice"}, tasks.TTS)
    qtbot.addWidget(page)
    assert page.tts_kind == "omnivoice"
    assert not page.reference_row.isHidden() and page.duration.isHidden() and page.voice.isHidden()
    reference = str(_reference_wav(tmp_path / "me.wav"))
    page.set_reference_audio(reference)
    page._synthesize()  # transcript missing: shown inline, nothing sent
    assert runtime.requests == [] and "transcript" in page.error.message()
    page.reference_text.setText("These are my words.")
    page.instruct.setText("warm and slow")
    page._synthesize()
    extras = runtime.requests[-1][1]["extras"]
    assert extras == {"ref_audio": reference, "ref_text": "These are my words.", "instruct": "warm and slow"}


def test_plain_tts_playground_is_unchanged(qtbot: Any) -> None:
    from noelle.app.ui.widgets.playgrounds.audio_playground import SPEECH_TEXT, AudioPlayground
    from noelle.runtime import tasks

    runtime = _Runtime()
    page = AudioPlayground(SimpleNamespace(toast=lambda *_a, **_k: None, runtime=runtime), lambda: {}, tasks.TTS)
    qtbot.addWidget(page)
    assert page.tts_kind == "speech" and page.duration.isHidden() and not page.voice.isHidden()
    page._synthesize()
    sent = runtime.requests[-1][1]
    assert "extras" not in sent and sent["text"] == SPEECH_TEXT


@pytest.fixture()
def detail_page(qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    from noelle.app import main as appmain
    from noelle.app.services.hf_client import HFClient
    from noelle.app.ui.pages.model_detail_page import ModelDetailPage

    monkeypatch.setattr(HFClient, "model_info", lambda self, repo: None)
    monkeypatch.setattr(HFClient, "fetch_config", lambda self, repo: {})
    monkeypatch.setattr(HFClient, "fetch_file_text", lambda self, repo, name, max_bytes=0: "")
    monkeypatch.setattr(HFClient, "fetch_readme", lambda self, repo: "")
    ctx = appmain.build_context()
    page = ModelDetailPage(ctx)
    qtbot.addWidget(page)
    page.resize(1200, 800)
    page.show()
    yield page
    page.shutdown()


def test_model_page_shows_the_license_notice(detail_page: Any) -> None:
    from noelle.app.services.hf_client import ModelSummary

    omnivoice = ModelSummary(id="k2-fsa/OmniVoice", author="k2-fsa", pipeline_tag="text-to-speech",
                             library_name="omnivoice")
    detail_page.set_model(omnivoice)
    assert not detail_page.license_notice.isHidden()
    text = detail_page.license_notice.text.text()
    assert "CC-BY-NC" in text and "non-commercial" in text

    stable = ModelSummary(id="stabilityai/stable-audio-3-small-sfx", author="stabilityai",
                          pipeline_tag="text-to-audio", library_name="stable-audio-3", gated="auto")
    detail_page.set_model(stable)
    assert not detail_page.license_notice.isHidden()
    assert "Stability AI Community License" in detail_page.license_notice.text.text()

    plain = ModelSummary(id="org/plain-tts", author="org", pipeline_tag="text-to-speech", library_name="transformers")
    detail_page.set_model(plain)
    assert detail_page.license_notice.isHidden()
