"""Supervises the worker process and multiplexes requests over one DEALER socket.

States::

    stopped -> starting -> warming (process up, torch importing) -> ready
                     \\-> crashed (process died) -> restarting -> starting ...   (automatic, with backoff)
                                                \\-> failed (restart limit reached; manual restart only)
    ready -> unresponsive (no heartbeat) -> crashed (killed after ``runtime.unresponsive_kill_s``)
    ready -> reconnecting (IPC socket lost, process alive) -> warming | crashed

When the worker dies (CUDA/Metal OOM kill, segfault, ``kill -9``), every
pending request fails with ``WORKER_CRASHED``, :attr:`worker_crashed` fires with
a diagnosis, and the supervisor restarts the worker with exponential backoff
(``runtime.restart_backoff_s`` doubling up to ``runtime.restart_backoff_max_s``).
More than ``runtime.max_restarts`` crashes within ``runtime.restart_window_s``
open the circuit: the state becomes ``failed`` and only a manual restart (which
resets the circuit) starts the worker again. A failed request is never replayed.
No automatic restart happens after a user stop, during shutdown, or after a
configuration error (``init_error`` or a protocol mismatch), which would only loop.

Every request has an inactivity timeout (see :data:`REQUEST_TIMEOUTS_S`, overridable
with ``runtime.request_timeouts``): when no event arrives for that long while the
worker is connected and the job is not waiting in the worker's queue, the request
is stopped on the worker and fails with ``TIMEOUT``. Non-trivial requests are also
registered in the task registry (:mod:`noelle.tasks`) under their request id.

The desktop shell keeps running whatever the worker does.
"""

from __future__ import annotations

import logging
import os
import secrets
import signal
import time
from collections import deque
from typing import Any

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from noelle import error_codes
from noelle.config import Settings
from noelle.runtime.client import build_worker_env, worker_command
from noelle.runtime.protocol import (
    LIGHT_COMMANDS,
    PROTOCOL_VERSION,
    READY_PREFIX,
    TERMINAL_EVENTS,
    Command,
    ErrorCode,
    Event,
    error_payload,
    make_request,
    parse_ready_port,
)

from noelle.app.i18n import tr
from noelle.app.ipc.stream_listener import StreamListener

log = logging.getLogger("noelle.runtime-client")

# Inactivity timeouts (seconds without any event for the request while the worker is connected and the
# job is not waiting in the worker's queue). Generous on purpose: a request that loads a large model
# first can be silent for minutes. Override per command with ``runtime.request_timeouts``.
LIGHT_TIMEOUT_S = 30.0
REQUEST_TIMEOUTS_S: dict[str, float] = {
    # The worker answers HELLO once its runtime facts are computed (library imports on a cold start).
    Command.HELLO: 180.0,
    Command.LOAD_MODEL: 1200.0,
    Command.UNLOAD_MODEL: 120.0,
    Command.GENERATE_STREAM: 900.0,
    Command.VISION_GENERATE: 900.0,
    Command.VOICE_TURN: 900.0,
    Command.DETECT_OBJECTS: 600.0,
    Command.CLASSIFY_IMAGE: 600.0,
    Command.TRANSCRIBE: 900.0,
    Command.SYNTHESIZE_SPEECH: 900.0,
    Command.GENERATE_IMAGE: 1800.0,
    Command.EMBED: 600.0,
    Command.RAG_INGEST: 1800.0,
    Command.RAG_QUERY: 600.0,
    Command.RAG_DELETE_COLLECTION: 300.0,
    Command.RAG_DELETE_DOCUMENT: 300.0,
    Command.WEB_SEARCH: 180.0,
    Command.RUN_TOOL: 180.0,
    Command.QUANTIZE: 3600.0,
    Command.LORA_LOAD: 900.0,
    Command.LORA_SET_ADAPTER: 300.0,
    Command.LORA_LIST: 60.0,
    Command.RUN_BENCHMARK: 1800.0,
    Command.RUN_EVAL: 1800.0,
}

# Task-registry category per command (concurrency/reporting groups).
TASK_CATEGORIES: dict[str, str] = {
    Command.LOAD_MODEL: "inference", Command.UNLOAD_MODEL: "inference", Command.GENERATE_STREAM: "inference",
    Command.VISION_GENERATE: "vision", Command.DETECT_OBJECTS: "vision", Command.CLASSIFY_IMAGE: "vision",
    Command.TRANSCRIBE: "stt", Command.SYNTHESIZE_SPEECH: "tts", Command.VOICE_TURN: "inference",
    Command.GENERATE_IMAGE: "image", Command.EMBED: "embedding", Command.RAG_INGEST: "rag",
    Command.RAG_QUERY: "rag", Command.RAG_DELETE_COLLECTION: "rag", Command.RAG_DELETE_DOCUMENT: "rag",
    Command.WEB_SEARCH: "network", Command.RUN_TOOL: "network", Command.QUANTIZE: "quantization",
    Command.LORA_LOAD: "inference", Command.LORA_SET_ADAPTER: "inference", Command.LORA_LIST: "inference",
    Command.RUN_BENCHMARK: "evaluation", Command.RUN_EVAL: "evaluation",
}

_CONNECTED_STATES = ("warming", "ready")
_TASK_UPDATE_INTERVAL_S = 0.5
MAX_OUTBOX = 256


class RequestHandle(QObject):
    """Per-request signals. Emitted on the GUI thread."""

    event = Signal(str, dict)
    token = Signal(str)
    status = Signal(dict)
    progress = Signal(dict)
    context = Signal(dict)
    finished = Signal(dict)
    failed = Signal(dict)

    def __init__(self, request_id: str, cmd: Command, client: RuntimeClient) -> None:
        super().__init__(client)
        self.request_id = request_id
        self.cmd = cmd
        self._client = client
        self.done = False
        self.started_at = time.monotonic()
        self.last_activity = self.started_at
        self.queued = False  # ACKed as queued behind another job: the inactivity clock is paused
        self.timeout_s: float | None = None
        self.task_id: str | None = None  # set when the request is tracked in the task registry
        self._task_updated = 0.0
        self._task_running = False

    def cancel(self) -> None:
        if not self.done:
            self._client.stop_request(self.request_id)

    def _touch(self) -> None:
        self.last_activity = time.monotonic()
        self.queued = False

    def _track(self, event: str, payload: dict[str, Any]) -> None:
        """Mirror the request's progress into the task registry (throttled; never raises)."""
        if self.task_id is None:
            return
        try:
            from noelle.tasks import get_registry

            registry = get_registry()
            if event == Event.ERROR:
                registry.fail(self.task_id, str(payload.get("code") or "INTERNAL"),
                              str(payload.get("message") or "The runtime request failed."), payload.get("hint"))
            elif event in TERMINAL_EVENTS:
                registry.complete(self.task_id)
            elif event == Event.ACK:
                return
            else:
                now = time.monotonic()
                progress = None
                if event == Event.PROGRESS:
                    current, total = payload.get("current"), payload.get("total")
                    if isinstance(current, (int, float)) and isinstance(total, (int, float)) and total > 0:
                        progress = float(current) / float(total)
                if not self._task_running or progress is not None and now - self._task_updated >= _TASK_UPDATE_INTERVAL_S:
                    message = payload.get("message") if event == Event.STATUS else None
                    registry.update(self.task_id, progress=progress,
                                    message=str(message) if isinstance(message, str) else None)
                    self._task_running = True
                    self._task_updated = now
        except Exception:  # noqa: BLE001 - task tracking must never break a request
            log.debug("task tracking failed for %s", self.request_id, exc_info=True)

    def _dispatch(self, event: str, payload: dict[str, Any]) -> None:
        if event == Event.ERROR:
            error_codes.annotate(payload)
            if not payload.get("hint") and payload["noelle_code"] != error_codes.DEFAULT:
                # newer codes get a next step
                payload["hint"] = error_codes.lookup(payload["noelle_code"]).localized_hint()
        self._track(event, payload)
        self.event.emit(event, payload)
        if event == Event.TOKEN_STREAM:
            self.token.emit(payload.get("text", ""))
        elif event == Event.STATUS:
            self.status.emit(payload)
        elif event == Event.PROGRESS:
            self.progress.emit(payload)
        elif event == Event.CONTEXT:
            self.context.emit(payload)
        if event in TERMINAL_EVENTS:
            self.done = True
            if event == Event.ERROR:
                self.failed.emit(payload)
            else:
                self.finished.emit(payload)
            self.deleteLater()


class RuntimeClient(QObject):
    state_changed = Signal(str)
    heartbeat = Signal(dict)
    models_changed = Signal(list)
    worker_crashed = Signal(int, str)
    log_line = Signal(str)
    restart_scheduled = Signal(float)  # seconds until the automatic restart
    circuit_opened = Signal(str)  # automatic restarts paused after repeated crashes; argument: explanation

    def __init__(self, settings: Settings, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._state = "stopped"
        self._process: QProcess | None = None
        self._listener: StreamListener | None = None
        self._token = ""
        self._port: int | None = None
        self._pending: dict[str, RequestHandle] = {}
        self._outbox: list[bytes] = []
        self._stdout_buffer = ""
        self._stderr_tail: deque[str] = deque(maxlen=200)
        self._stopping = False
        self._last_heartbeat = 0.0
        self._exit_handled = False
        self._init_error_reported = False
        self.last_heartbeat_payload: dict[str, Any] = {}
        self.loaded_models: list[dict[str, Any]] = []
        # Published by the worker in its HELLO result: bundled library versions, supported
        # model_type names per family and backend availability, used by Discover runnability.
        self.runtime_caps: dict[str, Any] = {}
        # ------------------------------------------------------------- supervision
        self.worker_version: str | None = None
        self.worker_protocol_version: int | None = None
        self._process_started_at: float | None = None
        self._crash_times: deque[float] = deque()
        self._restarts = 0
        self._circuit_open = False
        self._config_error = False  # init_error / protocol mismatch: restarting would only loop
        self._last_crash: dict[str, Any] | None = None
        self._kill_reason: str | None = None
        self._unresponsive_since: float | None = None
        self._reconnect_attempts = 0
        self._restart_due: float | None = None
        self.ipc_stats: dict[str, int] = {"received": 0, "invalid": 0, "late": 0, "coalesced": 0, "timeouts": 0}
        self._watchdog = QTimer(self)
        self._watchdog.setInterval(2000)
        self._watchdog.timeout.connect(self._check_heartbeat)
        self._restart_timer = QTimer(self)
        self._restart_timer.setSingleShot(True)
        self._restart_timer.timeout.connect(self._auto_restart)
        self._start_timer = QTimer(self)
        self._start_timer.setSingleShot(True)
        self._start_timer.timeout.connect(self._on_start_timeout)
        self._request_timer = QTimer(self)
        self._request_timer.setInterval(1000)
        self._request_timer.timeout.connect(self._check_request_timeouts)

    # ----------------------------------------------------------- properties
    @property
    def state(self) -> str:
        return self._state

    @property
    def is_ready(self) -> bool:
        return self._state == "ready"

    @property
    def endpoint(self) -> str | None:
        return f"tcp://127.0.0.1:{self._port}" if self._port else None

    @property
    def token(self) -> str:
        return self._token

    @property
    def pid(self) -> int | None:
        if self._process is None:
            return None
        try:
            pid = int(self._process.processId())
        except (AttributeError, RuntimeError, TypeError):
            return None
        return pid or None

    @property
    def circuit_open(self) -> bool:
        return self._circuit_open

    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_tail)

    def supervisor_status(self) -> dict[str, Any]:
        """Snapshot for the diagnostics page and reports."""
        now = time.monotonic()
        return {
            "state": self._state,
            "pid": self.pid,
            "uptime_s": (now - self._process_started_at) if self._process_started_at and self._process else None,
            "restarts": self._restarts,
            "consecutive_crashes": len(self._crash_times),
            "circuit_open": self._circuit_open,
            "next_restart_in_s": max(self._restart_due - now, 0.0) if self._restart_due is not None else None,
            "last_crash": dict(self._last_crash) if self._last_crash else None,
            "protocol_version": self.worker_protocol_version,
            "worker_version": self.worker_version,
            "pending_requests": len(self._pending),
            "last_heartbeat_age_s": (now - self._last_heartbeat) if self._last_heartbeat else None,
            "ipc": dict(self.ipc_stats),
            "worker": {key: self.last_heartbeat_payload.get(key) for key in _HEALTH_KEYS
                       if key in self.last_heartbeat_payload},
        }

    def _set_state(self, state: str) -> None:
        if state != self._state:
            log.info("runtime state: %s -> %s", self._state, state)
            self._state = state
            self.state_changed.emit(state)

    def _setting(self, key: str, default: Any) -> Any:
        value = self.settings.get(key, default)
        return default if value is None else value

    def _float_setting(self, key: str, default: float) -> float:
        try:
            return float(self._setting(key, default))
        except (TypeError, ValueError):
            return default

    # ----------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            return
        self._restart_timer.stop()
        self._restart_due = None
        self._stopping = False
        self._exit_handled = False
        self._init_error_reported = False
        self._kill_reason = None
        self._unresponsive_since = None
        self._reconnect_attempts = 0
        self._token = secrets.token_hex(16)
        self._port = None
        self.runtime_caps = {}  # a restarted worker may use a different environment
        self.worker_protocol_version = None
        self._stdout_buffer = ""
        python = self.settings.get("runtime.python") or None
        env_name = self.settings.get("runtime.environment")
        if env_name and not python:
            try:
                from noelle.runtime import environment_manager

                python = str(environment_manager.python_for(env_name))
            except Exception as exc:  # noqa: BLE001 - fall back, but make the misconfiguration visible
                log.warning("Could not resolve runtime environment %r; using the application interpreter: %s",
                            env_name, exc)
                self._stderr_tail.append(f"Runtime environment '{env_name}' could not be resolved: {exc}")
                python = None
        command = worker_command(python)
        log.info("starting the model runtime: device=%s environment=%s exe=%s",
                 self.settings.get("runtime.device", "auto"), env_name or "application", command[0])
        args = command[1:] + ["worker", "--port", "0", "--parent-pid", str(os.getpid()),
                              "--device", str(self.settings.get("runtime.device", "auto")),
                              "--headroom", str(self.settings.get("runtime.safety_headroom", 0.15))]
        budget = self.settings.get("runtime.memory_budget_gb")
        if budget:
            args += ["--memory-budget-gb", str(budget)]
        if not self.settings.get("runtime.keep_models_loaded", True):
            args.append("--no-keep-loaded")
        args += _worker_limit_args(self.settings)
        env = build_worker_env(self._token, hf_home=self.settings.get("storage.hf_home"),
                               offline=bool(self.settings.get("runtime.offline", True)))
        qenv = QProcessEnvironment()
        for key, value in env.items():
            qenv.insert(key, value)
        process = QProcess(self)
        process.setProcessEnvironment(qenv)
        process.setProgram(command[0])
        process.setArguments(args)
        # Bind the process into every slot: a queued signal from an older worker must never be
        # mistaken for the current one after a restart.
        process.readyReadStandardOutput.connect(lambda p=process: self._on_stdout(p))
        process.readyReadStandardError.connect(lambda p=process: self._on_stderr(p))
        process.finished.connect(lambda code, status, p=process: self._on_finished(p, code, status))
        process.errorOccurred.connect(lambda error, p=process: self._on_process_error(p, error))
        previous, self._process = self._process, process
        if previous is not None:
            _dispose_process(previous)  # a dead worker replaced by this one
        self._set_state("starting")
        self._process_started_at = time.monotonic()
        self._start_timer.start(int(self._float_setting("runtime.start_timeout_s", 120.0) * 1000))
        self._request_timer.start()
        process.start()

    def stop(self, timeout_ms: int = 5000) -> None:
        log.info("stopping the model runtime (timeout %d ms)", timeout_ms)
        self._stopping = True
        self._watchdog.stop()
        self._restart_timer.stop()
        self._start_timer.stop()
        self._request_timer.stop()
        self._restart_due = None
        process, self._process = self._process, None  # ignore any signal this process emits while stopping
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            if self._listener is not None and self._port:
                _, frame = make_request(Command.SHUTDOWN, {}, auth=self._token)
                self._listener.send(frame)
            if not process.waitForFinished(timeout_ms):
                process.kill()
                process.waitForFinished(2000)
        if process is not None:
            _dispose_process(process)
        self._teardown_listener()
        self._process_started_at = None
        self._fail_pending(error_payload(ErrorCode.CANCELLED, "The runtime was stopped."))
        self._set_state("stopped")

    def restart(self) -> None:
        """Manual restart: also resets the crash circuit and any configuration-error latch."""
        self._crash_times.clear()
        self._circuit_open = False
        self._config_error = False
        self.stop()
        self.start()

    def kill_for_test(self) -> None:
        """Simulate a hard crash (used by the OOM-resilience test)."""
        if self.pid:
            # Windows has no SIGKILL; os.kill with SIGTERM is TerminateProcess there (also a hard stop).
            os.kill(self.pid, getattr(signal, "SIGKILL", signal.SIGTERM))

    # -------------------------------------------------------------- requests
    def request(self, cmd: Command, payload: dict[str, Any] | None = None) -> RequestHandle:
        request_id, frame = make_request(cmd, payload or {}, auth=self._token)
        handle = RequestHandle(request_id, cmd, self)
        handle.timeout_s = self._timeout_for(cmd)
        log.debug("request %s %s", cmd, request_id)
        if self._state == "stopped" or self._process is None and self._state not in ("restarting", "failed"):
            self.start()
        if self._state in ("crashed", "unresponsive", "failed"):
            if self._state == "failed":
                message = ("The model runtime crashed repeatedly, so automatic restarts are paused. "
                           "Restart it from the status bar.")
                extra = {"noelle_code": "NOELLE-RUNTIME-004"}
            elif self._state == "crashed":
                message = "The model runtime crashed. Restart it from the status bar."
                extra = {}
            else:
                message = "The model runtime is not responding. Restart it from the status bar."
                extra = {"noelle_code": "NOELLE-RUNTIME-003"}
            log.warning("refusing %s %s: runtime is %s", cmd, request_id, self._state)
            self._refuse_later(handle, message, **extra)
            return handle
        if self._listener is None and len(self._outbox) >= MAX_OUTBOX:
            log.warning("refusing %s %s: %d requests already waiting for the runtime", cmd, request_id,
                        len(self._outbox))
            self._refuse_later(handle, "Too many requests are waiting for the model runtime to start.",
                               code="BUSY", noelle_code="NOELLE-IPC-005")
            return handle
        self._pending[request_id] = handle
        self._register_task(handle, payload or {})
        if self._listener is None:
            self._outbox.append(frame)
        else:
            self._listener.send(frame)
        return handle

    def stop_request(self, request_id: str | None = None) -> None:
        log.info("requesting cancellation of worker request %s", request_id or "all")
        _, frame = make_request(Command.STOP_GENERATION, {"target_id": request_id}, auth=self._token)
        if self._listener is not None:
            self._listener.send(frame)

    def _timeout_for(self, cmd: Command | str) -> float | None:
        overrides = self.settings.get("runtime.request_timeouts") or {}
        value: Any = overrides.get(str(cmd)) if isinstance(overrides, dict) else None
        if value is None:
            value = REQUEST_TIMEOUTS_S.get(str(cmd), LIGHT_TIMEOUT_S if cmd in LIGHT_COMMANDS else 900.0)
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            return 900.0
        return seconds if seconds > 0 else None  # 0 / negative disables the timeout for that command

    def _register_task(self, handle: RequestHandle, payload: dict[str, Any]) -> None:
        if handle.cmd in LIGHT_COMMANDS or handle.cmd == Command.SHUTDOWN:
            return
        try:
            from noelle.tasks import get_registry

            model = payload.get("model_id") or payload.get("model") or payload.get("collection") or ""
            title = f"{handle.cmd.title().replace('_', ' ')}" + (f" · {model}" if isinstance(model, str) and model else "")
            get_registry().create(f"runtime.{handle.cmd}", title, category=TASK_CATEGORIES.get(str(handle.cmd),
                                                                                             "inference"),
                                  task_id=handle.request_id, correlation_id=handle.request_id,
                                  on_cancel=lambda _record, h=handle: h.cancel(),
                                  metadata={"model_id": model} if isinstance(model, str) and model else None)
            handle.task_id = handle.request_id
        except Exception:  # noqa: BLE001 - tracking is best effort
            log.debug("could not register task for %s", handle.request_id, exc_info=True)

    # ------------------------------------------------------------- internals
    def _on_stdout(self, process: QProcess) -> None:
        if process is not self._process:
            return
        self._stdout_buffer += bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if len(self._stdout_buffer) > 1_000_000:  # a runaway child printing without newlines
            self._stdout_buffer = self._stdout_buffer[-100_000:]
        while "\n" in self._stdout_buffer:
            line, self._stdout_buffer = self._stdout_buffer.split("\n", 1)
            line = line.strip()
            if line.startswith(READY_PREFIX) and self._port is None:
                port = parse_ready_port(line)
                if port is None:
                    # A malformed handshake would otherwise leave the app in "starting" forever.
                    self._stderr_tail.append(f"The runtime sent an invalid ready line: {line[:200]}")
                    self.log_line.emit(self._stderr_tail[-1])
                    log.error("the runtime sent an invalid ready line: %s", line[:200])
                    process.kill()
                    self._handle_exit(-1, crashed=True)
                    continue
                self._port = port
                self._start_timer.stop()
                log.info("model runtime is ready on port %d", port)
                self._connect()
            elif line:
                self.log_line.emit(line)

    def _on_stderr(self, process: QProcess) -> None:
        if process is not self._process:
            return
        text = bytes(process.readAllStandardError()).decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.strip():
                self._stderr_tail.append(line)
                log.debug("worker stderr: %s", line)
                self.log_line.emit(line)

    def _connect(self) -> None:
        log.info("connecting to the model runtime at %s", self.endpoint)
        listener = StreamListener(self.endpoint or "", self)
        listener.messages_received.connect(self._on_batch)
        listener.connection_error.connect(self._on_ipc_error)
        self._listener = listener
        listener.start()
        hello = self.request(Command.HELLO)
        hello.finished.connect(self._on_hello)
        for frame in self._outbox:
            listener.send(frame)
        self._outbox.clear()
        self._last_heartbeat = time.monotonic()
        self._watchdog.start()
        self._set_state("warming")

    def _on_hello(self, payload: dict[str, Any]) -> None:
        self._reconnect_attempts = 0
        version = payload.get("version")
        self.worker_version = str(version) if version is not None else None
        try:
            protocol = int(payload.get("protocol_version", PROTOCOL_VERSION))
        except (TypeError, ValueError):
            protocol = -1
        self.worker_protocol_version = protocol
        if protocol != PROTOCOL_VERSION:
            diagnosis = (f"The runtime speaks protocol version {protocol}, but this Noelle needs version "
                         f"{PROTOCOL_VERSION}. Update or recreate the runtime environment in Settings.")
            log.error("protocol mismatch: worker %s, desktop %s", protocol, PROTOCOL_VERSION)
            self._config_error = True
            self._kill_reason = "protocol"
            if self._process is not None:
                self._process.kill()
            self._handle_exit(-1, crashed=True, diagnosis=diagnosis, code="PROTOCOL_MISMATCH")
            return
        caps = payload.get("runtime_caps")
        if isinstance(caps, dict):
            self.runtime_caps = caps
            log.debug("runtime capabilities received: %d model types",
                      len(caps.get("all_model_types") or ()))

    def _note_worker_health(self, payload: dict[str, Any]) -> None:
        """Log worker-side faults the heartbeat reports and pick up recomputed runtime facts."""
        previous = self.last_heartbeat_payload
        if payload.get("lane_alive") is False and previous.get("lane_alive") is not False:
            log.error("the runtime's model lane died; the worker is restarting it")
        error = payload.get("error")
        if isinstance(error, str) and error and error != previous.get("error"):
            log.warning("runtime heartbeat reported a problem: %s", error)
        rev = payload.get("runtime_caps_rev")
        if rev is not None and previous.get("runtime_caps_rev") is not None and rev != previous.get("runtime_caps_rev"):
            # Fetch the new facts. A plain HELLO: asking for a refresh would recompute (and bump) them again.
            hello = self.request(Command.HELLO)
            hello.finished.connect(self._on_hello)

    def _on_batch(self, messages: list[Any]) -> None:
        """Validate, coalesce and dispatch one batch of frames from the listener thread."""
        pending_token: dict[str, Any] | None = None
        coalesced = 0
        for message in messages:
            valid = _validate(message)
            if valid is None:
                self.ipc_stats["invalid"] += 1
                if self.ipc_stats["invalid"] in (1, 10, 100) or self.ipc_stats["invalid"] % 1000 == 0:
                    log.warning("dropped %d invalid message(s) from the runtime (latest: %.200r)",
                                self.ipc_stats["invalid"], message)
                continue
            self.ipc_stats["received"] += 1
            # Adjacent tokens of the same request/view are merged so a fast stream cannot flood the GUI thread.
            if valid["event"] == Event.TOKEN_STREAM and isinstance(valid["id"], str):
                payload = valid["payload"]
                if (pending_token is not None and pending_token["id"] == valid["id"]
                        and pending_token["payload"].get("view") == payload.get("view")
                        and isinstance(payload.get("text"), str)
                        and isinstance(pending_token["payload"].get("text"), str)):
                    merged = dict(payload)
                    merged["text"] = pending_token["payload"]["text"] + payload["text"]
                    pending_token = {**valid, "payload": merged}
                    coalesced += 1
                    continue
                if pending_token is not None:
                    self._on_message(pending_token)
                pending_token = valid
                continue
            if pending_token is not None:
                self._on_message(pending_token)
                pending_token = None
            self._on_message(valid)
        if pending_token is not None:
            self._on_message(pending_token)
        self.ipc_stats["coalesced"] += coalesced

    def _on_message(self, message: dict[str, Any]) -> None:
        if not isinstance(message, dict):
            return
        request_id = message.get("id")
        event = message.get("event", "")
        payload = message.get("payload")
        if not isinstance(payload, dict):
            payload = {}
        if request_id is None:
            if event == Event.HEARTBEAT:
                self._last_heartbeat = time.monotonic()
                self._note_worker_health(payload)
                self.last_heartbeat_payload = payload
                loaded = payload.get("loaded")
                self.loaded_models = loaded if isinstance(loaded, list) else []
                init_error = payload.get("init_error")
                if isinstance(init_error, str) and init_error and not self._init_error_reported:
                    self._init_error_reported = True
                    self._config_error = True  # restarting cannot fix a broken environment
                    log.error("the runtime failed to initialise: %s", init_error)
                    diagnosis = f"The runtime could not initialise: {init_error}"
                    self._fail_pending(error_payload(ErrorCode.WORKER_CRASHED, diagnosis,
                                                     hint="Check the runtime Python and installed extras in Settings.",
                                                     noelle_code="NOELLE-RUNTIME-001"))
                    self._record_crash("WORKER_INIT_FAILED", diagnosis)
                    self._set_state("crashed")
                    self.worker_crashed.emit(-1, diagnosis)
                    return
                if self._init_error_reported:
                    return
                if self._unresponsive_since is not None:
                    log.info("the runtime is responding again after %.0fs",
                             time.monotonic() - self._unresponsive_since)
                    self._unresponsive_since = None
                current = payload.get("current")
                if isinstance(current, dict):
                    handle = self._pending.get(str(current.get("request_id")))
                    if handle is not None and handle.queued:
                        handle._touch()  # it left the worker's queue: start its inactivity clock now
                self._set_state("ready" if payload.get("runtime_ready") else "warming")
                self.heartbeat.emit(payload)
            elif event == Event.MODELS_CHANGED:
                loaded = payload.get("loaded")
                self.loaded_models = loaded if isinstance(loaded, list) else []
                self.models_changed.emit(self.loaded_models)
            return
        if not isinstance(request_id, str):
            return
        handle = self._pending.get(request_id)
        if handle is None:
            self.ipc_stats["late"] += 1  # after a timeout, a cancellation or a duplicate terminal event
            return
        if event == Event.ACK:
            handle.last_activity = time.monotonic()
            handle.queued = bool(payload.get("queued"))
        else:
            handle._touch()
        if event in TERMINAL_EVENTS:
            self._pending.pop(request_id, None)
        handle._dispatch(event, payload)

    def _check_heartbeat(self) -> None:
        if self._state == "unresponsive":
            limit = self._float_setting("runtime.unresponsive_kill_s", 60.0)
            silent = time.monotonic() - self._last_heartbeat
            if limit > 0 and silent > limit and self._process is not None:
                log.error("no worker heartbeat for %.0fs; stopping the wedged runtime", silent)
                self._kill_reason = "unresponsive"
                self._process.kill()
                self._handle_exit(CRASH_EXIT, crashed=True,
                                  diagnosis=f"The runtime stopped responding for {silent:.0f} s and was stopped.",
                                  code="WORKER_UNRESPONSIVE")
            return
        if self._state not in _CONNECTED_STATES:
            return
        timeout = self._float_setting("runtime.heartbeat_timeout_s", 20.0)
        if time.monotonic() - self._last_heartbeat > timeout:
            log.warning("no worker heartbeat for %.0fs; marking the runtime unresponsive",
                        time.monotonic() - self._last_heartbeat)
            self._unresponsive_since = time.monotonic()
            self._set_state("unresponsive")
            # Do not leave the UI stuck on "Generating…" behind a wedged worker, and do not let the jobs
            # run on unseen if it recovers: ask the worker to stop each of them.
            for request_id in list(self._pending):
                self.stop_request(request_id)
            self._fail_pending(error_payload(
                ErrorCode.WORKER_CRASHED,
                "The model runtime stopped responding (no heartbeat).",
                hint="Noelle restarts the runtime automatically if it does not recover. Your work in the app is safe.",
                noelle_code="NOELLE-RUNTIME-003"))

    def _check_request_timeouts(self) -> None:
        now = time.monotonic()
        if self._state not in _CONNECTED_STATES:
            # Waiting for a (re)start is not the request's fault: pause every inactivity clock.
            for handle in self._pending.values():
                handle.last_activity = now
            return
        for request_id, handle in list(self._pending.items()):
            if handle.timeout_s is None or handle.queued:
                continue
            silent = now - handle.last_activity
            if silent <= handle.timeout_s:
                continue
            self._pending.pop(request_id, None)
            self.ipc_stats["timeouts"] += 1
            log.warning("request %s %s timed out after %.0fs without an event; stopping it", handle.cmd,
                        request_id, silent)
            self.stop_request(request_id)
            handle._dispatch(Event.ERROR, error_payload(
                ErrorCode.TIMEOUT,
                f"The model runtime did not respond to {handle.cmd} for {silent:.0f} s, so the request was stopped.",
                hint="Try again; if it repeats, use a smaller model or raise runtime.request_timeouts in settings.",
                noelle_code="NOELLE-IPC-002"))

    def _on_start_timeout(self) -> None:
        if self._state != "starting" or self._process is None:
            return
        limit = self._float_setting("runtime.start_timeout_s", 120.0)
        log.error("the runtime did not report readiness within %.0fs; stopping it", limit)
        self._kill_reason = "start_timeout"
        self._process.kill()
        self._handle_exit(-1, crashed=True, code="WORKER_START_TIMEOUT",
                          diagnosis=f"The runtime did not start within {limit:.0f} s.")

    def _on_process_error(self, process: QProcess, error: QProcess.ProcessError) -> None:
        if process is not self._process:
            return
        if error == QProcess.ProcessError.FailedToStart:
            self._stderr_tail.append("The worker process failed to start (is the runtime Python installed?).")
            self._handle_exit(-1, crashed=True)

    def _on_finished(self, process: QProcess, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        if process is not self._process:
            return
        abrupt = exit_status == QProcess.ExitStatus.CrashExit
        code = CRASH_EXIT if abrupt else exit_code
        self._handle_exit(code, crashed=(abrupt or exit_code != 0) and not self._stopping)

    def _on_ipc_error(self, message: str) -> None:
        """The listener died. Reconnect if the worker is still alive, otherwise treat it as a crash."""
        log.error("IPC connection failed: %s", message)
        self.log_line.emit(f"IPC error: {message}")
        if self._stopping or self._state in ("stopped", "crashed", "failed", "restarting"):
            return
        self._watchdog.stop()
        self._teardown_listener()
        # Replies to the old socket's requests cannot reach a new socket (ZeroMQ routes by identity):
        # fail them now; the worker is asked to stop them once the new socket is up.
        orphaned = list(self._pending)
        self._fail_pending(error_payload(
            ErrorCode.WORKER_CRASHED, "Noelle lost its connection to the model runtime.",
            hint="Noelle reconnects automatically; try the request again.", noelle_code="NOELLE-IPC-001"))
        alive = self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning \
            if isinstance(self._process, QProcess) else False
        attempts = int(self._setting("runtime.reconnect_attempts", 2))
        if alive and self._port and self._reconnect_attempts < attempts:
            self._reconnect_attempts += 1
            self._set_state("reconnecting")
            delay = 500 * self._reconnect_attempts
            log.info("reconnecting to the runtime in %d ms (attempt %d/%d)", delay, self._reconnect_attempts, attempts)
            QTimer.singleShot(delay, lambda ids=orphaned: self._reconnect(ids))
            return
        diagnosis = ("Noelle lost its connection to the model runtime and could not reconnect. "
                     "The runtime was restarted.")
        if self._process is not None and alive:
            self._kill_reason = "ipc"
            self._process.kill()
        self._port = None
        self._handle_exit(CRASH_EXIT, crashed=True, diagnosis=diagnosis, code="IPC_ERROR")

    def _reconnect(self, orphaned: list[str]) -> None:
        if self._state != "reconnecting" or self._process is None or not self._port:
            return
        self._connect()
        for request_id in orphaned:
            self.stop_request(request_id)

    def _handle_exit(self, exit_code: int, *, crashed: bool, diagnosis: str | None = None,
                     code: str | None = None) -> None:
        if self._exit_handled:
            return
        self._exit_handled = True
        self._watchdog.stop()
        self._start_timer.stop()
        self._teardown_listener()
        self._port = None
        self._process_started_at = None
        if self._stopping or not crashed:
            self._fail_pending(error_payload(ErrorCode.CANCELLED, "The runtime stopped."))
            self._set_state("stopped")
            return
        diagnosis = diagnosis or diagnose_exit(exit_code, self.stderr_tail())
        log.error("the model runtime exited (code %s): %s", exit_code, diagnosis)
        wire = code or "WORKER_CRASHED"
        noelle_code = error_codes.classify(wire).code
        self._fail_pending(error_payload(ErrorCode.WORKER_CRASHED, diagnosis,
                                         hint=tr("runtime_client.crash_restart_hint",
                                                 "Noelle restarts the runtime automatically. Try a smaller or "
                                                 "4-bit model if it repeats."), noelle_code=noelle_code))
        self._record_crash(wire, diagnosis, exit_code=exit_code)
        self._set_state("crashed")
        self.worker_crashed.emit(exit_code, diagnosis)
        self._schedule_restart()

    def _record_crash(self, code: str, diagnosis: str, exit_code: int | None = None) -> None:
        self._last_crash = {"code": code, "noelle_code": error_codes.classify(code).code, "diagnosis": diagnosis,
                            "exit_code": exit_code, "at": time.time()}

    def _schedule_restart(self) -> None:
        if self._stopping or self._config_error or not bool(self._setting("runtime.auto_restart", True)):
            return
        now = time.monotonic()
        window = self._float_setting("runtime.restart_window_s", 300.0)
        self._crash_times.append(now)
        while self._crash_times and now - self._crash_times[0] > window:
            self._crash_times.popleft()
        limit = int(self._setting("runtime.max_restarts", 3))
        if len(self._crash_times) > limit:
            self._circuit_open = True
            message = (f"The model runtime crashed {len(self._crash_times)} times within {window / 60:.0f} minutes, "
                       "so automatic restarts are paused. Check the runtime log, then restart it manually.")
            log.error("restart circuit opened: %s", message)
            if self._last_crash is not None:
                self._last_crash["noelle_code_circuit"] = "NOELLE-RUNTIME-004"
            self._set_state("failed")
            self.circuit_opened.emit(message)
            return
        base = self._float_setting("runtime.restart_backoff_s", 1.0)
        cap = self._float_setting("runtime.restart_backoff_max_s", 30.0)
        delay = min(max(base, 0.0) * (2 ** (len(self._crash_times) - 1)), max(cap, 0.0))
        self._restart_due = now + delay
        log.info("restarting the runtime in %.1fs (crash %d of %d allowed within %.0fs)", delay,
                 len(self._crash_times), limit, window)
        self._set_state("restarting")
        self.restart_scheduled.emit(delay)
        self._restart_timer.start(int(delay * 1000))

    def _auto_restart(self) -> None:
        if self._state != "restarting" or self._stopping:
            return
        self._restarts += 1
        self._restart_due = None
        log.info("automatic runtime restart #%d", self._restarts)
        self.start()

    def _teardown_listener(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener.deleteLater()
            self._listener = None

    def _refuse_later(self, handle: RequestHandle, message: str, *, code: str = ErrorCode.WORKER_CRASHED,
                      **extra: Any) -> None:
        """Deliver an immediate refusal on the next event-loop turn, so the caller can connect.

        The timer is owned by the handle: if the handle or its client is destroyed first,
        Qt cancels the callback instead of calling into a deleted object.
        """
        payload = error_payload(code, message, **extra)
        timer = QTimer(handle)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: handle._dispatch(Event.ERROR, payload))
        timer.timeout.connect(timer.deleteLater)
        timer.start(0)

    def _fail_pending(self, payload: dict[str, Any]) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        self._outbox.clear()
        for handle in pending:
            handle._dispatch(Event.ERROR, dict(payload))


def _dispose_process(process: Any) -> None:
    """Reap an old worker QProcess before deleting it.

    Deleting a QProcess whose child has not been reaped makes its destructor wait for the
    child and emit ``finished`` into our (Python) slots while the C++ object is being torn
    down, which crashes PySide6. Reap synchronously first; the slots ignore any process that
    is no longer current. (Do not call ``process.disconnect()`` here: in PySide6 it leaves the
    lambda receivers half torn down and the later destructor crashes.)
    """
    try:
        if process.state() != QProcess.ProcessState.NotRunning:
            process.kill()
            process.waitForFinished(3000)
    except (RuntimeError, AttributeError, TypeError):
        pass
    try:
        # Detach from the client first: if the client is destroyed (app quit, tests) before the event loop
        # runs the deferred delete, a child with a pending DeferredDelete crashes Qt in ~QObject.
        process.setParent(None)
    except (RuntimeError, AttributeError, TypeError):
        pass
    try:
        process.deleteLater()
    except (RuntimeError, AttributeError):
        pass


_HEALTH_KEYS = ("lane_alive", "lane_restarts", "queue_depth", "current", "network_jobs", "error",
                "runtime_ready", "protocol_version", "runtime_caps_rev")


def _validate(message: Any) -> dict[str, Any] | None:
    """Normalised ``{"id", "event", "payload"}`` or None for a frame that breaks the event contract."""
    if not isinstance(message, dict):
        return None
    version = message.get("v", PROTOCOL_VERSION)
    if version != PROTOCOL_VERSION:
        return None
    request_id = message.get("id")
    if request_id is not None and not isinstance(request_id, str):
        return None
    event = message.get("event")
    if not isinstance(event, str) or not event:
        return None
    payload = message.get("payload")
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        return None
    return {"id": request_id, "event": event, "payload": payload}


def _worker_limit_args(settings: Settings) -> list[str]:
    """Optional worker limits; passed only when configured so older runtimes keep starting."""
    args: list[str] = []
    for key, flag in (("runtime.max_queue", "--max-queue"), ("runtime.max_loaded_models", "--max-loaded-models"),
                      ("runtime.slow_job_s", "--slow-job-s")):
        value = settings.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            args += [flag, str(number)]
    return args


CRASH_EXIT = -1000  # QProcess reports CrashExit without the signal number


def diagnose_exit(exit_code: int, stderr_tail: str) -> str:
    tail = stderr_tail.lower()
    if "out of memory" in tail or "mps backend out of memory" in tail:
        return "The worker ran out of accelerator memory and exited."
    if "segmentation fault" in tail or "fatal python error" in tail:
        return "The worker crashed in native code."
    if exit_code == CRASH_EXIT:
        return ("The worker was terminated abruptly — usually the operating system killing it under memory "
                "pressure, or a crash in a native library.")
    if exit_code in (-9, 137, 9) or "killed" in tail:
        return "The worker was killed by the operating system, most likely for using too much memory."
    if exit_code in (-11, 139):
        return "The worker crashed in native code (segmentation fault)."
    if exit_code == -1:
        return "The worker process could not be started."
    return f"The worker exited unexpectedly (exit code {exit_code})."
