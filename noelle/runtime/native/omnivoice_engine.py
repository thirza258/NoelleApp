"""OmniVoice text-to-speech (``k2-fsa/OmniVoice``), run out of process.

OmniVoice's model card pins ``torch==2.8.0`` / ``torchaudio==2.8.0``, so it must never be installed
into Noelle's own Python. It lives in a dedicated ``omnivoice`` environment (see
:mod:`noelle.runtime.environment_manager`) and this engine runs a small bridge script with that
environment's interpreter:

* one long-lived child per loaded model, stopped on release/unload; it also exits by itself when the
  worker goes away (stdin EOF or parent exit);
* JSON lines: requests on the child's stdin, replies on its stdout prefixed with ``NOELLE_BRIDGE``
  (the bridge sends stray library output to stderr);
* user text travels only on stdin, never in argv; the child's stderr is copied to ``models.log`` with
  the current request's text replaced by ``[redacted]``;
* start/load/synthesize timeouts stop the child; the next request starts a fresh one.

Modes, chosen by the payload's ``extras``: voice cloning (``ref_audio`` + ``ref_text``), voice design
(``instruct``) and auto voice (no reference at all). Output is mono 24 kHz audio.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

from noelle import paths
from noelle.runtime import audio_dsp
from noelle.runtime.errors import BadRequest, DependencyMissing, LoadFailed, NoelleRuntimeError
from noelle.runtime.protocol import AUTH_ENV, ErrorCode

log = logging.getLogger("noelle.models.omnivoice")

PROFILE = "omnivoice"
SAMPLE_RATE = 24_000
MARKER = "NOELLE_BRIDGE "
START_TIMEOUT_S = 120.0
LOAD_TIMEOUT_S = 900.0
REQUEST_TIMEOUT_S = 600.0
MAX_DURATION_S = 120.0
_MAX_LOG_LINES = 400
_OPTION_KEYS = ("ref_audio", "ref_text", "instruct", "duration", "num_step")
_EOF = object()

# The bridge runs inside the omnivoice environment: standard library + OmniVoice's own dependencies only
# (it never imports Noelle). It is written to <NOELLE_HOME>/runtime/bridges/ and run as a file, which
# avoids command-line length/quoting limits on Windows and works from frozen builds.
BRIDGE_SCRIPT = r'''# Noelle OmniVoice bridge (generated file; runs inside the dedicated "omnivoice" environment).
# Protocol: one JSON request per line on stdin; one reply per line on the original stdout, prefixed
# with "NOELLE_BRIDGE ". Everything else (library prints, progress bars, tracebacks) goes to stderr.
# The bridge never prints request text. It exits on stdin EOF, on "shutdown", or when its parent exits.
import json
import os
import sys
import threading
import time
import traceback

MARKER = "NOELLE_BRIDGE "


def _protocol_stream():
    fd = os.dup(1)
    os.dup2(2, 1)  # stray prints from libraries land on stderr, never in the protocol stream
    sys.stdout = sys.stderr
    return os.fdopen(fd, "w", encoding="utf-8", newline="\n")


def _watch_parent(pid):
    if not pid:
        return
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            handle = kernel32.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE
            if not handle:
                return
            kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        except Exception:
            return
        os._exit(0)
    while True:
        time.sleep(1.0)
        if os.getppid() != pid:
            os._exit(0)


def _write_wav(path, samples, rate):
    try:
        import soundfile
    except ImportError:
        soundfile = None
    if soundfile is not None:
        soundfile.write(path, samples, int(rate))
        return
    import wave

    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(rate))
        handle.writeframes(pcm.tobytes())


class Bridge:
    def __init__(self):
        self.model = None
        self.rate = 24000

    def load(self, request):
        import torch
        from omnivoice import OmniVoice

        device = request.get("device") or "auto"
        if device == "auto":
            mps = getattr(torch.backends, "mps", None)
            if torch.cuda.is_available():
                device = "cuda:0"
            elif mps is not None and mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        dtype_name = request.get("dtype") or ("float16" if str(device).startswith("cuda") else "float32")
        started = time.time()
        self.model = OmniVoice.from_pretrained(request["source"], device_map=device,
                                               dtype=getattr(torch, dtype_name))
        rate = getattr(self.model, "sampling_rate", None) or getattr(self.model, "sample_rate", None) or 24000
        self.rate = int(rate)
        return {"device": device, "dtype": dtype_name, "sampling_rate": self.rate,
                "load_s": round(time.time() - started, 3), "torch": getattr(torch, "__version__", None)}

    def synthesize(self, request):
        if self.model is None:
            raise RuntimeError("OmniVoice is not loaded in this bridge.")
        import numpy as np

        call = {"text": request["text"]}
        for key in ("ref_audio", "ref_text", "instruct", "speed", "duration", "num_step"):
            value = request.get(key)
            if value is not None and value != "":
                call[key] = value
        started = time.time()
        audio = self.model.generate(**call)
        if isinstance(audio, (list, tuple)):
            audio = audio[0]
        if hasattr(audio, "detach"):
            audio = audio.detach().float().cpu().numpy()
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        _write_wav(request["output"], samples, self.rate)
        return {"path": request["output"], "sampling_rate": self.rate, "samples": int(samples.size),
                "generate_s": round(time.time() - started, 3)}


def main():
    proto = _protocol_stream()
    lock = threading.Lock()

    def send(message):
        with lock:
            proto.write(MARKER + json.dumps(message, ensure_ascii=True) + "\n")
            proto.flush()

    parent = 0
    if "--parent-pid" in sys.argv:
        try:
            parent = int(sys.argv[sys.argv.index("--parent-pid") + 1])
        except (IndexError, ValueError):
            parent = 0
    threading.Thread(target=_watch_parent, args=(parent,), daemon=True).start()
    try:
        sys.stdin.reconfigure(encoding="utf-8")
    except Exception:
        pass
    bridge = Bridge()
    send({"id": 0, "ok": True, "result": {"event": "ready", "python": sys.version.split()[0], "pid": os.getpid()}})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            send({"id": None, "ok": False, "error": {"type": "ValueError", "message": "Malformed bridge request."}})
            continue
        rid = request.get("id")
        op = request.get("op")
        try:
            if op == "shutdown":
                send({"id": rid, "ok": True, "result": {}})
                break
            if op == "ping":
                result = {"loaded": bridge.model is not None}
            elif op == "load":
                result = bridge.load(request)
            elif op == "synthesize":
                result = bridge.synthesize(request)
            else:
                raise ValueError("Unknown bridge operation: %r" % (op,))
            send({"id": rid, "ok": True, "result": result})
        except Exception as exc:
            sys.stderr.write("bridge: %s failed with %s\n" % (op, type(exc).__name__))
            traceback.print_exc()
            send({"id": rid, "ok": False, "error": {"type": type(exc).__name__, "message": str(exc)[:4000]}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


class BridgeTimeout(NoelleRuntimeError):
    """The bridge did not answer in time; its process was stopped."""

    code = ErrorCode.TIMEOUT


class BridgeError(NoelleRuntimeError):
    """The bridge process exited, or OmniVoice raised while handling a request."""


# ---------------------------------------------------------------------------
# environment, script and process helpers
# ---------------------------------------------------------------------------

def environment_python() -> Path:
    """Interpreter of the dedicated ``omnivoice`` environment (raises DependencyMissing without one)."""
    from noelle.runtime import environment_manager

    python = environment_manager.sidecar_python(PROFILE)
    if python is None:
        raise DependencyMissing(
            "OmniVoice runs in its own runtime environment, which has not been created yet.",
            hint="Use 'Fix runtime environment…' on the model page to build the isolated 'omnivoice' environment "
                 "(or run: noelle env create omnivoice --profile omnivoice). Noelle's own Python stays untouched.",
            component=PROFILE)
    return python


def bridge_script_path() -> Path:
    """Write :data:`BRIDGE_SCRIPT` under the runtime folder when it changed, and return its path."""
    target = paths.runtime_dir() / "bridges" / "omnivoice_bridge.py"
    try:
        if target.read_text(encoding="utf-8") == BRIDGE_SCRIPT:
            return target
    except OSError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(BRIDGE_SCRIPT, encoding="utf-8")
    os.replace(tmp, target)
    return target


def bridge_env() -> dict[str, str]:
    """The worker's offline inference environment, minus anything that would leak Noelle's Python into it."""
    from noelle.runtime.client import build_worker_env

    env = build_worker_env(None, offline=True)
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__", AUTH_ENV):
        env.pop(key, None)
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1")
    return env


def device_map(device: str | None) -> str:
    """Worker device -> OmniVoice ``device_map`` (``cuda:0``/``mps``/``cpu``, or ``auto``)."""
    value = str(device or "auto").strip().lower()
    if value == "cuda":
        return "cuda:0"
    if value.startswith("cuda:") or value in ("mps", "cpu"):
        return value
    return "auto"


def dtype_name(device: str, precision: str = "auto") -> str | None:
    """float16 on CUDA (the card's setting), float32 elsewhere; None lets the bridge decide for ``auto``."""
    if precision in ("fp32", "float32"):
        return "float32"
    if device.startswith("cuda"):
        return "bfloat16" if precision in ("bf16", "bfloat16") else "float16"
    if device == "auto":
        return None
    return "float32"


def _sensitive_fragments(values: Sequence[Any]) -> tuple[str, ...]:
    """User text to keep out of logs: whole strings, their lines, and 40-character prefixes (echo truncation)."""
    fragments: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if len(text) < 3:
            continue
        fragments.add(text)
        for line in text.splitlines():
            line = line.strip()
            if len(line) >= 3:
                fragments.add(line)
                if len(line) > 40:
                    fragments.add(line[:40])
    return tuple(sorted(fragments, key=len, reverse=True))


class BridgeProcess:
    """One bridge child: spawn, JSON-lines request/reply with timeouts, and teardown."""

    def __init__(self, command: Sequence[str], *, env: Mapping[str, str] | None = None,
                 cwd: str | os.PathLike[str] | None = None, label: str = "OmniVoice") -> None:
        self.command = [str(part) for part in command]
        self.env = dict(env) if env is not None else None
        self.cwd = str(cwd) if cwd else None
        self.label = label
        self.proc: subprocess.Popen[str] | None = None
        self.ready: dict[str, Any] = {}
        self._replies: queue.Queue[Any] = queue.Queue()
        self._tail: deque[str] = deque(maxlen=40)
        self._sensitive: tuple[str, ...] = ()
        self._logged = 0
        self._next_id = 0
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    # -- lifecycle ---------------------------------------------------------
    def start(self, timeout: float = START_TIMEOUT_S) -> dict[str, Any]:
        extra: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
        if sys.platform == "win32":
            extra["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        try:
            self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                         bufsize=1, env=self.env, cwd=self.cwd, **extra)
        except OSError as exc:
            raise LoadFailed(f"Could not start the {self.label} environment's Python: {exc}",
                             hint="Rebuild the environment from the model page (Fix runtime environment…).") from exc
        from noelle.runtime import children

        children.register(self.proc, kind=f"{self.label.lower()}-bridge")  # stopped even if the worker is killed
        for name, target, stream in (("out", self._read_stdout, self.proc.stdout),
                                     ("err", self._read_stderr, self.proc.stderr)):
            thread = threading.Thread(target=target, args=(stream,), name=f"noelle-bridge-{name}", daemon=True)
            thread.start()
            self._threads.append(thread)
        with self._lock:
            self.ready = self._await(0, timeout, "start")
        return self.ready

    def call(self, op: str, payload: Mapping[str, Any] | None = None, *, timeout: float,
             sensitive: Sequence[Any] = ()) -> dict[str, Any]:
        """Send one request and wait for its reply; a timeout stops the process."""
        with self._lock:
            if not self.alive:
                raise self._exited_error(op)
            self._next_id += 1
            request_id = self._next_id
            fragments = _sensitive_fragments(sensitive)
            if fragments:  # kept until the next request: late stderr lines are scrubbed too
                self._sensitive = fragments
            line = json.dumps({**dict(payload or {}), "op": op, "id": request_id}, ensure_ascii=True)
            try:
                assert self.proc is not None and self.proc.stdin is not None
                self.proc.stdin.write(line + "\n")
                self.proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise self._exited_error(op) from exc
            return self._await(request_id, timeout, op)

    def shutdown(self, timeout: float = 5.0) -> None:
        """Ask the bridge to exit, then make sure it is gone. Never blocks behind a running request."""
        if self.alive and self._lock.acquire(timeout=0.2):
            try:
                assert self.proc is not None and self.proc.stdin is not None
                self.proc.stdin.write(json.dumps({"op": "shutdown", "id": -1}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=timeout)
            except (OSError, ValueError, AssertionError, subprocess.TimeoutExpired):
                pass
            finally:
                self._lock.release()
        self.kill()

    def kill(self) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            from noelle.runtime.environment_manager import _terminate

            _terminate(proc, grace=3.0)
        from noelle.runtime import children

        children.unregister(proc)
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=3.0)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except (OSError, ValueError):
                pass

    # -- replies -------------------------------------------------------------
    def _await(self, request_id: int, timeout: float, what: str) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.kill()
                raise BridgeTimeout(
                    f"{self.label} did not finish '{what}' within {timeout:.0f} s, so its process was stopped.",
                    hint="Try a shorter text. The next request starts it again.")
            try:
                message = self._replies.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                continue
            if message is _EOF:
                raise self._exited_error(what)
            if message.get("id") != request_id:
                continue  # a late reply to a request that already timed out
            if message.get("ok"):
                result = message.get("result")
                return dict(result) if isinstance(result, Mapping) else {}
            error = message.get("error") if isinstance(message.get("error"), Mapping) else {}
            kind = str(error.get("type") or "Error")
            text = self._scrub(str(error.get("message") or f"{self.label} failed."))
            raise BridgeError(f"{self.label} failed during '{what}' ({kind}): {text}", kind=kind)

    def _exited_error(self, what: str) -> BridgeError:
        code: int | None = None
        if self.proc is not None:
            try:
                code = self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                code = None
        if code is not None:  # the pipes are closing: let the readers log the last lines first
            for thread in self._threads:
                if thread is not threading.current_thread():
                    thread.join(timeout=2.0)
        tail = " | ".join(line for line in list(self._tail)[-4:] if line.strip())
        message = f"The {self.label} process exited during '{what}' (exit code {code})."
        if tail:
            message += f" Last output: {tail}"
        return BridgeError(message, hint="Details are in models.log. If the environment is broken, remove it in "
                                         "Settings › Environments and build it again.")

    # -- reader threads ------------------------------------------------------
    def _read_stdout(self, stream: Any) -> None:
        try:
            for raw in stream:
                line = raw.rstrip("\r\n")
                if line.startswith(MARKER):
                    try:
                        message = json.loads(line[len(MARKER):])
                    except ValueError:
                        self._log_line("malformed bridge reply")
                        continue
                    if isinstance(message, dict):
                        self._replies.put(message)
                elif line.strip():
                    self._log_line(line)
        except (OSError, ValueError):
            pass
        finally:
            self._replies.put(_EOF)

    def _read_stderr(self, stream: Any) -> None:
        try:
            for raw in stream:
                line = raw.rstrip("\r\n")
                if line.strip():
                    self._log_line(line)
        except (OSError, ValueError):
            pass

    def _log_line(self, line: str) -> None:
        text = self._scrub(line)[:500]
        self._tail.append(text)
        if self._logged < _MAX_LOG_LINES:
            self._logged += 1
            log.info("%s bridge: %s", self.label, text)
            if self._logged == _MAX_LOG_LINES:
                log.info("%s bridge: further output is not logged", self.label)

    def _scrub(self, text: str) -> str:
        for fragment in self._sensitive:
            if fragment in text:
                text = text.replace(fragment, "[redacted]")
        return text


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------

class OmniVoiceEngine:
    engine = "omnivoice"
    model_type = "omnivoice"

    def __init__(self, source: str, *, python: str, script: str | None = None, device: str = "auto",
                 dtype: str | None = None, model_id: str | None = None, env: Mapping[str, str] | None = None,
                 start_timeout: float = START_TIMEOUT_S, load_timeout: float = LOAD_TIMEOUT_S,
                 request_timeout: float = REQUEST_TIMEOUT_S) -> None:
        self.source = source
        self.python = python
        self.script = script
        self.device = device
        self.dtype = dtype
        self.model_id = model_id or Path(source).name
        self.env = dict(env) if env is not None else None
        self.start_timeout = start_timeout
        self.load_timeout = load_timeout
        self.request_timeout = request_timeout
        self.sampling_rate = SAMPLE_RATE
        self.bridge: BridgeProcess | None = None
        self.load_info: dict[str, Any] = {}
        self._request_extras: dict[str, Any] = {}
        self._released = False
        self._lock = threading.Lock()

    @classmethod
    def load(cls, source: str, *, device: str = "auto", precision: str = "auto",
             python: str | os.PathLike[str] | None = None, script: str | os.PathLike[str] | None = None,
             model_id: str | None = None, env: Mapping[str, str] | None = None,
             start_timeout: float = START_TIMEOUT_S, load_timeout: float = LOAD_TIMEOUT_S,
             request_timeout: float = REQUEST_TIMEOUT_S, **kwargs: Any) -> OmniVoiceEngine:
        interpreter = Path(python) if python else environment_python()
        target = device_map(device)
        engine = cls(str(source), python=str(interpreter), script=str(script) if script else None, device=target,
                     dtype=dtype_name(target, precision), model_id=model_id, env=env,
                     start_timeout=start_timeout, load_timeout=load_timeout, request_timeout=request_timeout)
        engine._start()
        return engine

    # -- bridge management ----------------------------------------------------
    def _command(self) -> list[str]:
        script = self.script or str(bridge_script_path())
        return [self.python, "-u", "-s", script, "--parent-pid", str(os.getpid())]

    def _start(self) -> None:
        command = self._command()
        bridge = BridgeProcess(command, env=self.env if self.env is not None else bridge_env(),
                               cwd=Path(command[3]).parent)
        try:
            bridge.start(self.start_timeout)
            info = bridge.call("load", {"source": self.source, "device": self.device, "dtype": self.dtype},
                               timeout=self.load_timeout)
        except BridgeError as exc:
            bridge.kill()
            message = exc.message.replace(self.source, self.model_id)
            raise LoadFailed(f"OmniVoice could not load {self.model_id}: {message}",
                             hint="Make sure the download finished, and rebuild the 'omnivoice' environment if it "
                                  "is broken.") from exc
        except BaseException:
            bridge.kill()
            raise
        self.bridge = bridge
        self.load_info = info
        self.sampling_rate = int(info.get("sampling_rate") or SAMPLE_RATE)
        log.info("OmniVoice bridge ready for %s: pid %s, device %s, dtype %s, torch %s, load %.1f s",
                 self.model_id, bridge.pid, info.get("device"), info.get("dtype"), info.get("torch"),
                 float(info.get("load_s") or 0.0))

    def _ensure_bridge(self) -> BridgeProcess:
        if self._released:
            raise LoadFailed("OmniVoice was unloaded; load the model again.")
        if self.bridge is not None and self.bridge.alive:
            return self.bridge
        if self.bridge is not None:
            log.warning("OmniVoice bridge for %s is not running (exit code %s); starting it again",
                        self.model_id, self.bridge.proc.poll() if self.bridge.proc else None)
            self.bridge.kill()
            self.bridge = None
        self._start()
        assert self.bridge is not None
        return self.bridge

    # -- synthesis -------------------------------------------------------------
    def set_request_extras(self, extras: Mapping[str, Any] | None) -> None:
        """Per-request options from the payload's ``extras`` (delivered by the model manager)."""
        self._request_extras = dict(extras or {})

    @staticmethod
    def _request(text: str, speed: float, options: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
        ref_audio = str(options.get("ref_audio") or "").strip()
        ref_text = str(options.get("ref_text") or "").strip()
        instruct = str(options.get("instruct") or "").strip()
        request: dict[str, Any] = {"text": text}
        if ref_audio:
            if not Path(ref_audio).expanduser().is_file():
                raise BadRequest("The reference audio file was not found.", hint="Choose the reference recording again.")
            if not ref_text:
                raise BadRequest("Add the transcript of the reference audio.",
                                 hint="OmniVoice would otherwise download Whisper to transcribe it, and Noelle's "
                                      "runtime works offline.")
            request.update(ref_audio=str(Path(ref_audio).expanduser().resolve()), ref_text=ref_text)
            mode = "clone"
        elif ref_text:
            raise BadRequest("Choose the reference audio for this transcript, or clear the transcript.")
        else:
            mode = "design" if instruct else "auto"
        if instruct:
            request["instruct"] = instruct
        if speed and abs(float(speed) - 1.0) > 1e-3:
            request["speed"] = max(0.25, min(4.0, float(speed)))
        if options.get("duration") not in (None, "", 0):
            try:
                request["duration"] = max(0.5, min(MAX_DURATION_S, float(options["duration"])))
            except (TypeError, ValueError):
                raise BadRequest("The duration must be a number of seconds.") from None
        if options.get("num_step") not in (None, ""):
            try:
                request["num_step"] = max(4, min(64, int(options["num_step"])))
            except (TypeError, ValueError):
                raise BadRequest("The number of steps must be a whole number.") from None
        return request, mode

    def synthesize(self, text: str, *, voice: int | str = 0, speed: float = 1.0, pitch: float = 0.0,
                   extras: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        content = str(text or "").strip()
        if not content:
            raise BadRequest("Nothing to synthesize: the text is empty.")
        options = {**self._request_extras, **dict(extras or {}),
                   **{key: value for key, value in kwargs.items() if key in _OPTION_KEYS}}
        request, mode = self._request(content, speed, options)
        output = paths.outputs_dir() / f"omnivoice-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.wav"
        output.parent.mkdir(parents=True, exist_ok=True)
        request["output"] = str(output)
        t0 = time.perf_counter()
        with self._lock:
            bridge = self._ensure_bridge()
            reply = bridge.call("synthesize", request, timeout=self.request_timeout,
                                sensitive=(content, request.get("ref_text"), request.get("instruct")))
        elapsed = time.perf_counter() - t0
        path = Path(str(reply.get("path") or output))
        if not path.is_file():
            raise BridgeError("OmniVoice reported success but wrote no audio file.")
        samples, rate = audio_dsp.load_audio(path)
        if pitch and abs(float(pitch)) > 1e-3:
            samples = audio_dsp.pitch_shift(samples, rate, float(pitch))
        samples = audio_dsp.peak_normalize(samples)
        import soundfile as sf

        sf.write(str(path), samples, rate)
        duration = len(samples) / rate if rate else 0.0
        return {"audio_path": str(path), "sampling_rate": rate, "duration_s": duration,
                "metrics": {"total_ms": elapsed * 1000.0, "real_time_factor": elapsed / duration if duration else None,
                            "engine": self.engine, "mode": mode},
                "envelope": audio_dsp.waveform_envelope(samples, 600)}

    def release(self) -> None:
        self._released = True
        bridge, self.bridge = self.bridge, None
        if bridge is not None:
            bridge.shutdown()
            log.info("OmniVoice bridge for %s stopped", self.model_id)
