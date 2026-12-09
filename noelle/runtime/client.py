"""Qt-free worker clients and process helpers.

Used by the API server, the download child, tests and scripts. The desktop
shell has its own Qt client in :mod:`noelle.app.ipc.runtime_client` but reuses
:func:`worker_command` and :func:`build_worker_env` from here.

Liveness: every request socket watches the worker while it waits. When the
worker's pid is known (passed in, or learned from the ``ACK``/heartbeat) and the
process is gone, the request fails within about half a second with
``WORKER_CRASHED``. A worker that sends job heartbeats (``ACK`` carries
``"heartbeats": true``) and then goes silent for ``heartbeat_timeout`` seconds
fails the request with ``WORKER_UNRESPONSIVE``. The ``timeout`` argument keeps
its meaning: the longest gap between two events *of this request*.

Safe to import from the UI: no torch, no Qt.
"""

from __future__ import annotations

import logging
import os
import queue
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, AsyncIterator, Iterator

import zmq

from noelle import paths
from noelle.runtime.protocol import (
    AUTH_ENV,
    READY_PREFIX,
    TERMINAL_EVENTS,
    Command,
    ErrorCode,
    Event,
    decode,
    error_payload,
    make_request,
    parse_ready_port,
)

PACKAGE_PARENT = str(Path(__file__).resolve().parents[2])
log = logging.getLogger("noelle.ipc")
DEFAULT_HEARTBEAT_TIMEOUT_S = 20.0  # matches the desktop's runtime.heartbeat_timeout_s default
LIVENESS_POLL_S = 0.5


class WorkerError(RuntimeError):
    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(payload.get("message", "worker error"))
        self.payload = payload
        self.code = payload.get("code")
        self.hint = payload.get("hint")


def _valid_pid(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


class _Liveness:
    """Watches one request's worker: process exit (by pid) and heartbeat silence."""

    def __init__(self, pid: int | None, heartbeat_timeout: float | None) -> None:
        self.pid = _valid_pid(pid)
        self.heartbeat_timeout = heartbeat_timeout if heartbeat_timeout and heartbeat_timeout > 0 else None
        self.last_frame = time.monotonic()
        self.heartbeats = False  # proven once the worker announces or sends job heartbeats
        self._proc: Any = None
        self._next_check = 0.0

    def saw(self, message: dict[str, Any]) -> None:
        self.last_frame = time.monotonic()
        payload = message.get("payload")
        if not isinstance(payload, dict):
            return
        event = message.get("event")
        if event == Event.ACK and message.get("id") is not None:
            if payload.get("heartbeats"):
                self.heartbeats = True
            self._learn(payload.get("pid"))
        elif event == Event.HEARTBEAT and message.get("id") is None:
            self.heartbeats = True
            self._learn(payload.get("pid"))

    def _learn(self, pid: Any) -> None:
        if self.pid is None and _valid_pid(pid) is not None:
            self.pid = pid

    def _alive(self) -> bool:
        import psutil

        try:
            if not psutil.pid_exists(self.pid):  # Windows: also False for an exited process whose handle is open
                return False
            if self._proc is None:
                self._proc = psutil.Process(self.pid)  # remembers create_time: a reused pid is "not running"
            if not self._proc.is_running():
                return False
            return self._proc.status() != psutil.STATUS_ZOMBIE  # killed but not yet reaped by its parent
        except psutil.NoSuchProcess:
            return False
        except psutil.Error:  # access denied and the like: no evidence that it died
            return True

    def check(self) -> dict[str, Any] | None:
        """An error payload when the worker is dead or silent, else None. Cheap; rate-limited."""
        now = time.monotonic()
        if now < self._next_check:
            return None
        self._next_check = now + LIVENESS_POLL_S
        if self.pid is not None and not self._alive():
            return error_payload(ErrorCode.WORKER_CRASHED, "The model runtime stopped while handling the request.",
                                 hint="Restart the runtime and try again.", pid=self.pid)
        if self.heartbeats and self.heartbeat_timeout is not None and now - self.last_frame > self.heartbeat_timeout:
            return error_payload(ErrorCode.WORKER_UNRESPONSIVE,
                                 f"The model runtime sent nothing for {now - self.last_frame:.0f} s.",
                                 hint="Restart the runtime from the status bar.", pid=self.pid)
        return None


def _liveness_error(payload: dict[str, Any]) -> WorkerError:
    from noelle import error_codes

    log.warning("worker liveness check failed: %s", payload.get("code"))
    return WorkerError(error_codes.annotate(payload))


def worker_command(python: str | None = None) -> list[str]:
    """Command prefix that runs ``noelle <subcommand>`` in a child process."""
    if getattr(sys, "frozen", False):  # PyInstaller bundle: the executable is the dispatcher
        return [sys.executable]
    exe = python or sys.executable
    if sys.platform == "win32":
        path = Path(exe)
        if path.name.lower() == "python.exe":
            pythonw = path.with_name("pythonw.exe")
            if pythonw.is_file():
                exe = str(pythonw)
    return [exe, "-m", "noelle"]


def build_worker_env(token: str | None = None, *, hf_home: str | None = None, offline: bool = True,
                     extra: dict[str, str] | None = None, base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    if token:
        env[AUTH_ENV] = token
    if hf_home:
        env["HF_HOME"] = str(hf_home)
        env.pop("HF_HUB_CACHE", None)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"  # the inference plane never talks to the Hub
        # transformers 5 otherwise resolves kernels-community layers from the Hub at model
        # load; the offline worker must use the native PyTorch path.
        env["USE_HUB_KERNELS"] = "NO"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["DO_NOT_TRACK"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("HF_TOKEN", None)  # credentials never reach inference workers
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    if not getattr(sys, "frozen", False):
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = PACKAGE_PARENT + (os.pathsep + existing if existing else "")
    if extra:
        env.update(extra)
    return env


@dataclass
class WorkerProcess:
    process: subprocess.Popen[str]
    port: int
    token: str

    @property
    def endpoint(self) -> str:
        return f"tcp://127.0.0.1:{self.port}"

    def client(self) -> WorkerClient:
        return WorkerClient(self.endpoint, self.token, pid=self.process.pid)

    def stop(self, timeout: float = 10.0) -> int | None:
        log.info("stopping worker pid %s", self.process.pid)
        if self.process.poll() is None:
            try:
                self.client().call(Command.SHUTDOWN, timeout=3.0)
            except Exception:  # noqa: BLE001 - the worker may already be gone; fall back to signals
                pass
            try:
                code = self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                code = self.process.wait(timeout=5)
        else:
            code = self.process.returncode
        if self.process.stdout is not None:
            try:
                self.process.stdout.close()
            except (OSError, ValueError):
                pass
        return code


def spawn_worker(*, python: str | None = None, port: int = 0, device: str | None = None,
                 memory_budget_gb: float | None = None, parent_pid: int | None = None, hf_home: str | None = None,
                 offline: bool = True, extra_env: dict[str, str] | None = None, log_path: Path | None = None,
                 ready_timeout: float = 120.0, keep_loaded: bool = True,
                 publish_discovery: bool = False, max_loaded_models: int | None = None,
                 max_queue: int | None = None, slow_job_s: float | None = None) -> WorkerProcess:
    """Start a worker subprocess and block until it reports its port.

    Helper workers do not publish ``runtime/worker.json`` by default: the caller already has
    the endpoint, and overwriting the long-lived worker's discovery file would point a
    standalone API server at a transient process whose token it does not know.
    """
    token = secrets.token_hex(16)
    args = worker_command(python) + ["worker", "--port", str(port)]
    if device:
        args += ["--device", device]
    if memory_budget_gb:
        args += ["--memory-budget-gb", str(memory_budget_gb)]
    if parent_pid:
        args += ["--parent-pid", str(parent_pid)]
    if not keep_loaded:
        args.append("--no-keep-loaded")
    if not publish_discovery:
        args.append("--no-discovery")
    if max_loaded_models:
        args += ["--max-loaded-models", str(int(max_loaded_models))]
    if max_queue is not None:
        args += ["--max-queue", str(int(max_queue))]
    if slow_job_s is not None:
        args += ["--slow-job-s", str(float(slow_job_s))]
    env = build_worker_env(token, hf_home=hf_home, offline=offline, extra=extra_env)
    log_path = log_path or (paths.logs_dir() / "worker-stderr.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("spawning worker: %s (log: %s)", " ".join(args), log_path)
    stderr: IO[str] = open(log_path, "a", encoding="utf-8")  # noqa: SIM115 - owned by the child
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=stderr, env=env, text=True, bufsize=1, **kwargs)
    stderr.close()
    assert proc.stdout is not None
    stream = proc.stdout
    lines: queue.Queue[str | None] = queue.Queue()
    collecting = threading.Event()
    collecting.set()

    def read_lines() -> None:
        try:
            for line in stream:
                if collecting.is_set():
                    lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            lines.put(None)

    # A reader thread makes ready_timeout real: readline() alone can block forever.
    threading.Thread(target=read_lines, name="noelle-worker-stdout", daemon=True).start()
    deadline = time.monotonic() + ready_timeout
    port: int | None = None
    try:
        while port is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                log.error("worker did not report ready within %.0fs; see %s", ready_timeout, log_path)
                raise TimeoutError(f"worker did not report ready within {ready_timeout:.0f}s; see {log_path}")
            try:
                line = lines.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                continue
            if line is None:
                code = _wait_quietly(proc)
                log.error("worker exited during startup (code %s); see %s", code, log_path)
                raise RuntimeError(f"worker exited during startup (code {code}); see {log_path}")
            if line.startswith(READY_PREFIX):
                port = parse_ready_port(line)
                if port is None:
                    raise RuntimeError(f"worker sent an invalid ready line: {line.strip()[:200]}; see {log_path}")
        if proc.poll() is not None:
            raise RuntimeError(f"worker exited immediately after reporting ready (code {proc.returncode}); "
                               f"see {log_path}")
    except BaseException:
        log.error("worker startup failed; terminating the child")
        _terminate_process(proc, stream)
        raise
    collecting.clear()  # keep draining stdout, but do not grow an unbounded queue
    log.info("worker ready on port %s (pid %s)", port, proc.pid)
    return WorkerProcess(proc, port, token)


def _wait_quietly(proc: subprocess.Popen[str], timeout: float = 5.0) -> int | None:
    try:
        return proc.wait(timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _terminate_process(proc: subprocess.Popen[str], stream: IO[str]) -> None:
    """Kill and reap a child that failed to start, and close our end of its pipe."""
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5.0)
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        stream.close()
    except (OSError, ValueError):
        pass


def _wait_slice(timeout: float | None, last_event: float) -> float:
    """How long the next poll may block: short enough for liveness checks, never past the gap timeout."""
    if timeout is None:
        return LIVENESS_POLL_S
    return max(min(LIVENESS_POLL_S, timeout - (time.monotonic() - last_event)), 0.0)


class WorkerClient:
    """Blocking client. Each call opens its own DEALER socket, so it is thread-safe.

    ``pid`` (optional) is the worker's process id: with it a worker crash fails the request at once
    instead of after ``timeout``. ``heartbeat_timeout`` is how long a worker that sends job heartbeats
    may stay silent before the request fails with ``WORKER_UNRESPONSIVE`` (None disables it).
    """

    def __init__(self, endpoint: str, token: str | None = None, *, context: zmq.Context | None = None,
                 pid: int | None = None, heartbeat_timeout: float | None = DEFAULT_HEARTBEAT_TIMEOUT_S) -> None:
        self.endpoint = endpoint
        self.token = token
        self.ctx = context or zmq.Context.instance()
        self.pid = pid
        self.heartbeat_timeout = heartbeat_timeout

    def stream(self, cmd: Command | str, payload: dict[str, Any] | None = None, *,
               timeout: float | None = 600.0, request_id: str | None = None) -> Iterator[dict[str, Any]]:
        sock = self.ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.endpoint)
        rid, frame = make_request(cmd, payload, auth=self.token, request_id=request_id)
        live = _Liveness(self.pid, self.heartbeat_timeout)
        try:
            sock.send(frame)
            last_event = time.monotonic()  # the gap timeout counts events of this request only
            while True:
                if not sock.poll(int(_wait_slice(timeout, last_event) * 1000)):
                    failure = live.check()
                    if failure is not None:
                        raise _liveness_error(failure)
                    if timeout is not None and time.monotonic() - last_event >= timeout:
                        raise TimeoutError(f"no reply to {cmd} within {timeout}s")
                    continue
                message = decode(sock.recv())
                live.saw(message)
                if message.get("id") not in (rid, None):
                    continue
                if message.get("id") is None:
                    if message.get("event") == Event.ERROR:  # protocol-level rejection
                        yield message
                        return
                    continue  # heartbeats and broadcasts: liveness only
                last_event = time.monotonic()
                yield message
                if message.get("event") in TERMINAL_EVENTS:
                    return
        finally:
            sock.close(linger=0)

    def call(self, cmd: Command | str, payload: dict[str, Any] | None = None, *,
             timeout: float | None = 600.0, request_id: str | None = None) -> dict[str, Any]:
        last: dict[str, Any] | None = None
        for message in self.stream(cmd, payload, timeout=timeout, request_id=request_id):
            last = message
        if last is None:
            raise WorkerError({"code": "INTERNAL", "message": "no reply"})
        if last.get("event") == Event.ERROR:
            raise WorkerError(last.get("payload") or {})
        return last.get("payload") or {}

    def stop(self, target_id: str | None = None) -> dict[str, Any]:
        """Stop one request by id. Without an id only this socket's own requests stop, and a fresh
        socket owns none: cancelling every client's work needs :meth:`stop_all`."""
        return self.call(Command.STOP_GENERATION, {"target_id": target_id}, timeout=10)

    def stop_all(self) -> dict[str, Any]:
        """Stop every queued and running request of every client (explicit ``"*"`` with ``scope: all``)."""
        return self.call(Command.STOP_GENERATION, {"target_id": "*", "scope": "all"}, timeout=10)


class AsyncWorkerClient:
    """asyncio client for the FastAPI server (one socket per request); same liveness rules as :class:`WorkerClient`."""

    def __init__(self, endpoint: str, token: str | None = None, *, pid: int | None = None,
                 heartbeat_timeout: float | None = DEFAULT_HEARTBEAT_TIMEOUT_S) -> None:
        import zmq.asyncio

        self.endpoint = endpoint
        self.token = token
        self.ctx = zmq.asyncio.Context.instance()
        self.pid = pid
        self.heartbeat_timeout = heartbeat_timeout

    async def stream(self, cmd: Command | str, payload: dict[str, Any] | None = None, *,
                     timeout: float | None = 600.0, request_id: str | None = None) -> AsyncIterator[dict[str, Any]]:
        sock = self.ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.endpoint)
        rid, frame = make_request(cmd, payload, auth=self.token, request_id=request_id)
        live = _Liveness(self.pid, self.heartbeat_timeout)
        try:
            await sock.send(frame)
            last_event = time.monotonic()
            while True:
                if not await sock.poll(int(_wait_slice(timeout, last_event) * 1000)):
                    failure = live.check()
                    if failure is not None:
                        raise _liveness_error(failure)
                    if timeout is not None and time.monotonic() - last_event >= timeout:
                        raise TimeoutError(f"no reply to {cmd} within {timeout}s")
                    continue
                message = decode(await sock.recv())
                live.saw(message)
                if message.get("id") not in (rid, None):
                    continue
                if message.get("id") is None:
                    if message.get("event") == Event.ERROR:
                        yield message
                        return
                    continue
                last_event = time.monotonic()
                yield message
                if message.get("event") in TERMINAL_EVENTS:
                    return
        finally:
            sock.close(linger=0)

    async def call(self, cmd: Command | str, payload: dict[str, Any] | None = None, *,
                   timeout: float | None = 600.0, request_id: str | None = None) -> dict[str, Any]:
        last: dict[str, Any] | None = None
        async for message in self.stream(cmd, payload, timeout=timeout, request_id=request_id):
            last = message
        if last is None:
            raise WorkerError({"code": "INTERNAL", "message": "no reply"})
        if last.get("event") == Event.ERROR:
            raise WorkerError(last.get("payload") or {})
        return last.get("payload") or {}


def read_discovery_file() -> dict[str, Any] | None:
    """``runtime/worker.json`` as written, without checking that the worker still runs (see :func:`live_discovery`)."""
    import json

    try:
        data = json.loads((paths.runtime_dir() / "worker.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def looks_like_worker(pid: int, started: float | None = None) -> bool:
    """Whether ``pid`` is a running Noelle worker: argv has a ``worker`` subcommand and a ``noelle`` program/module.

    Arguments are compared as whole tokens (file names), never as a substring of the joined
    command line: the venv path of any process launched from the repository contains "noelle".
    ``started`` (the worker's own start time from ``worker.json``) rejects a pid reused later.
    """
    import psutil

    try:
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
        if isinstance(started, (int, float)) and proc.create_time() > float(started) + 2.0:
            return False  # created after the worker wrote the file: the pid was reused
        argv = proc.cmdline()
    except psutil.Error:
        return False
    names = [Path(arg).name.lower() for arg in argv if arg]
    if "worker" not in names:
        return False
    return any(name == "noelle" or name.startswith(("noelle.", "noelle-")) for name in names)


def live_discovery() -> dict[str, Any] | None:
    """``worker.json`` when its pid is alive and is a Noelle worker; None for a stale file (e.g. after kill -9)."""
    info = read_discovery_file()
    if not info:
        return None
    pid = _valid_pid(info.get("pid"))
    if pid is None or not looks_like_worker(pid, info.get("started")):
        log.info("ignoring a stale worker discovery file (pid %s is not a running Noelle worker)", info.get("pid"))
        return None
    return info
