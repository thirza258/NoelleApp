"""Out-of-process inference daemon.

Topology::

    clients (DEALER) ──tcp://127.0.0.1:<port>──▶ ROUTER  [I/O thread]
                                                   │  light commands answered inline
                                                   ▼
                                           job queue (FIFO, bounded)
                                                   │
                                     ┌─────────────┴──────────────┐
                                     ▼                            ▼
                         GPU lane thread               network lane (2 threads)
                                     └──────inproc PUSH──▶ PULL ─▶ ROUTER

Only the I/O thread touches the ROUTER socket. The single GPU lane executes
every model operation in arrival order, which is what keeps concurrent
playground, bench and API-server traffic from oversubscribing the GPU. Web
search and network-only tools run on a small separate network lane, so a slow
search provider never holds the GPU lane. A memory error inside a job is
caught, the job's frames are released, the allocator cache is flushed and the
client gets an ``ERROR{code: OOM}`` that says whether memory was actually
recovered; if the OS kills the process instead, the desktop shell notices the
exit and offers a restart.

Reliability rules:

* Every request gets exactly one terminal event. Queued jobs that are stopped
  get ``ERROR{code: CANCELLED}`` at once and are skipped when dequeued.
* The GPU lane never exits except on shutdown; the I/O thread restarts it (and
  fails the job it was running) if it ever dies.
* Heartbeats never take the I/O thread down: a failing payload is replaced by a
  minimal one with an ``error`` field. Clients with a queued or running job that
  did not send ``HELLO`` get a small job-scoped heartbeat so they can tell a dead
  worker from a slow job.
* Child processes (llama-server, isolated-environment bridges) are recorded in
  :mod:`noelle.runtime.children` and killed on shutdown; orphans of a crashed
  worker are swept when the next worker starts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import errno
import faulthandler
import hmac
import inspect
import itertools
import json
import logging
import os
import queue
import re
import signal
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Callable

import psutil
import zmq

from noelle import __version__, error_codes, paths
from noelle.runtime.protocol import (
    AUTH_ENV,
    LIGHT_COMMANDS,
    PROTOCOL_VERSION,
    READY_PREFIX,
    TERMINAL_EVENTS,
    Command,
    ErrorCode,
    Event,
    GenerationParams,
    ProtocolError,
    error_payload,
    make_event,
    parse_request,
)

log = logging.getLogger("noelle.worker")


def _configure_hub_kernels() -> None:
    """Standalone workers must not fetch Hub kernels unless the user opts in.

    transformers 5 enables them whenever ``kernels`` is installed; the kernels need triton,
    which has no Windows wheel, so model loading would fail. An explicit
    ``USE_HUB_KERNELS=YES`` still wins.
    """
    os.environ.setdefault("USE_HUB_KERNELS", "NO")


_configure_hub_kernels()
OUTBOX = "inproc://noelle-worker-outbox"
HEARTBEAT_INTERVAL_S = 1.0
MAX_SUBSCRIBERS = 64
DEFAULT_MAX_QUEUE = 64  # queued (not yet running) jobs; more are refused with BUSY
DEFAULT_SLOW_JOB_S = 600.0  # a job running longer is logged (never killed)
BACKEND_REFRESH_S = 30.0
NETWORK_LANE_THREADS = 2
LANE_JOIN_TIMEOUT_S = 8.0
# RUN_TOOL calls that need neither a model nor the GPU; knowledge_search loads an embedder and stays on the GPU lane.
NETWORK_TOOLS = frozenset({"web_search", "calculator", "current_datetime"})
_DISK_FULL_ERRNOS = frozenset({errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)})


@dataclass
class Job:
    identity: bytes
    request_id: str
    cmd: Command
    payload: dict[str, Any]
    stop_event: threading.Event = field(default_factory=threading.Event)
    enqueued_at: float = field(default_factory=time.time)
    lane: str = "gpu"  # "gpu" or "network"
    started_at: float | None = None  # time.monotonic() when a lane picked it up
    finished: bool = False  # a terminal event was sent (or the job was cancelled while queued)
    slow_logged_at: float = 0.0

    def describe(self) -> dict[str, Any]:
        elapsed = time.monotonic() - self.started_at if self.started_at is not None else 0.0
        return {"request_id": self.request_id, "cmd": str(self.cmd), "elapsed_s": round(elapsed, 3)}


class JobContext:
    def __init__(self, worker: Worker, job: Job) -> None:
        self.worker = worker
        self.job = job
        self.payload = job.payload

    @property
    def stop_event(self) -> threading.Event:
        return self.job.stop_event

    def emit(self, event: Event, payload: dict[str, Any] | None = None) -> None:
        if event in TERMINAL_EVENTS:
            self.job.finished = True
        self.worker.send(self.job.identity, self.job.request_id, event, payload)

    def status(self, stage: str, message: str, **extra: Any) -> None:
        self.emit(Event.STATUS, {"stage": stage, "message": message, **extra})

    def progress(self, current: float, total: float | None = None, **extra: Any) -> None:
        self.emit(Event.PROGRESS, {"current": current, "total": total, **extra})


def _json_safe(payload: Any) -> dict[str, Any]:
    """A JSON-encodable copy of an error payload: unknown objects become their (truncated) repr."""
    try:
        data = json.loads(json.dumps(payload, default=lambda obj: repr(obj)[:500]))
        if isinstance(data, dict):
            return data
    except (TypeError, ValueError, RecursionError):
        pass
    source = payload if isinstance(payload, dict) else {}
    return {key: str(source.get(key))[:2000] for key in ("code", "message", "hint", "noelle_code")
            if source.get(key) is not None}


def _drop_traceback(exc: BaseException) -> None:
    """Release the frames (and the tensors their locals hold) of a failed job before the cache is flushed."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        current = current.__cause__ or current.__context__


class Worker:
    def __init__(self, *, host: str = "127.0.0.1", port: int = 0, auth_token: str | None = None,
                 device: str = "auto", memory_budget_gb: float | None = None, headroom: float = 0.15,
                 keep_loaded: bool = True, parent_pid: int | None = None,
                 publish_discovery: bool = True, max_queue: int = DEFAULT_MAX_QUEUE,
                 max_loaded_models: int = 0, slow_job_s: float = DEFAULT_SLOW_JOB_S) -> None:
        self.ctx = zmq.Context.instance()
        self.router = self.ctx.socket(zmq.ROUTER)
        self.router.setsockopt(zmq.LINGER, 0)
        # Unbounded on purpose: ROUTER drops frames silently at the high-water mark, which would lose
        # terminal events. The job queue is bounded instead (max_queue -> BUSY).
        self.router.setsockopt(zmq.SNDHWM, 0)
        self.router.setsockopt(zmq.RCVHWM, 0)
        if port:
            self.router.bind(f"tcp://{host}:{port}")
            self.port = port
        else:
            self.port = self.router.bind_to_random_port(f"tcp://{host}")
        self.host = host
        self.outbox = self.ctx.socket(zmq.PULL)
        self.outbox.setsockopt(zmq.RCVHWM, 0)
        # One address per instance: a closed outbox unbinds asynchronously, so a reused name can still be taken.
        self.outbox_address = f"{OUTBOX}-{id(self):x}"
        self.outbox.bind(self.outbox_address)
        self._local = threading.local()
        self._push_sockets: list[zmq.Socket] = []
        self._push_lock = threading.Lock()
        self._main_ident = threading.get_ident()

        self.auth_token = auth_token
        self._warned_no_token = False
        self.device_pref = device
        self.memory_budget_gb = memory_budget_gb
        self.headroom = headroom
        self.keep_loaded = keep_loaded
        self.parent_pid = parent_pid
        # Transient helpers (evaluation, training, MCP, auto-spawn) know their endpoint; only the
        # long-lived desktop/standalone worker may publish worker.json for discovery-mode servers.
        self.publish_discovery = publish_discovery
        self.max_queue = max(int(max_queue or 0), 0)  # 0 = unbounded
        self.max_loaded_models = max(int(max_loaded_models or 0), 0)  # 0 = unlimited
        self.slow_job_s = float(slow_job_s) if slow_job_s and slow_job_s > 0 else 0.0

        self.jobs: queue.Queue[Job | None] = queue.Queue()
        self._jobs_lock = threading.Lock()
        self.pending: dict[str, Job] = {}  # queued for the GPU lane (cancelled jobs are removed at once)
        self.current: Job | None = None  # running on the GPU lane
        self.net_jobs: dict[str, Job] = {}  # queued or running on the network lane
        self._lane_job: Job | None = None  # cleared only after its terminal event: survives a lane death
        self._net_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.subscribers: dict[bytes, float] = {}
        self.started = time.time()
        self._backends: dict[str, bool] | None = None
        self._backends_at = 0.0
        self.running = True
        self.runtime_ready = threading.Event()
        self.init_error: str | None = None
        self.models: Any = None  # ModelManager, created on the GPU lane after torch imports
        self.device: str | None = None
        self._rag_engine: Any = None
        self._gpu_thread = threading.Thread(target=self._gpu_loop, name="noelle-gpu-lane", daemon=True)
        self._lane_started = False
        self.lane_restarts = 0
        # HELLO's runtime_caps imports transformers: computed on a helper thread, never on the I/O thread.
        self._caps: dict[str, Any] | None = None
        self._caps_rev = 0
        self._caps_dirty = False
        self._caps_lock = threading.Lock()
        self._caps_thread: threading.Thread | None = None
        self._hello_waiters: list[tuple[bytes, str]] = []
        self._heartbeat_error_logged = 0.0

    # ------------------------------------------------------------------ I/O
    def send(self, identity: bytes, request_id: str | None, event: Event, payload: dict[str, Any] | None = None) -> None:
        if event == Event.ERROR:
            payload = error_codes.annotate(dict(payload or {}))  # additive NOELLE-* classification
        try:
            frame = make_event(request_id, event, payload)
        except (TypeError, ValueError):
            if event != Event.ERROR:
                raise  # a handler emitted something unencodable: reported as that job's failure
            frame = make_event(request_id, event, _json_safe(payload))  # an error report must always go out
        frames = [identity, frame]
        if threading.get_ident() == self._main_ident:
            self.router.send_multipart(frames)
            return
        sock = getattr(self._local, "push", None)
        if sock is None:
            sock = self.ctx.socket(zmq.PUSH)
            sock.setsockopt(zmq.SNDHWM, 0)
            sock.setsockopt(zmq.LINGER, 1000)
            sock.connect(self.outbox_address)
            self._local.push = sock
            with self._push_lock:
                self._push_sockets.append(sock)
        sock.send_multipart(frames)

    def broadcast(self, event: Event, payload: dict[str, Any]) -> None:
        # Idle clients send nothing, so subscribers are never expired by time; ROUTER silently
        # drops frames for peers that have disconnected, and HELLO caps the table size.
        for identity in list(self.subscribers):
            self.send(identity, None, event, payload)

    def serve(self) -> int:
        self._write_discovery_file()
        print(f"{READY_PREFIX} port={self.port} pid={os.getpid()}", flush=True)
        log.info("worker %s (protocol %d) listening on %s:%s", __version__, PROTOCOL_VERSION, self.host, self.port)
        self._start_lane()
        self._request_caps()  # warm HELLO's runtime facts off the I/O thread
        if self.parent_pid:
            threading.Thread(target=self._watch_parent, name="noelle-parent-watch", daemon=True).start()
        poller = zmq.Poller()
        poller.register(self.router, zmq.POLLIN)
        poller.register(self.outbox, zmq.POLLIN)
        next_heartbeat = time.monotonic()
        try:
            while self.running:
                ready = dict(poller.poll(timeout=200))
                if self.outbox in ready:
                    self._drain_outbox()
                if self.router in ready:
                    while True:
                        try:
                            frames = self.router.recv_multipart(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if len(frames) >= 2:
                            self._handle(frames[0], frames[-1])
                if self._hello_waiters:
                    self._flush_hello_waiters()
                now = time.monotonic()
                if now >= next_heartbeat:
                    next_heartbeat = now + HEARTBEAT_INTERVAL_S
                    self._tick()
        finally:
            self._shutdown()
        return 0

    def _drain_outbox(self) -> None:
        while True:
            try:
                frames = self.outbox.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return
            self.router.send_multipart(frames)

    def _authorized(self, auth: str | None) -> bool:
        if not self.auth_token:
            if not self._warned_no_token:
                self._warned_no_token = True
                log.warning("no worker token is configured (%s); accepting unauthenticated requests", AUTH_ENV)
            return True
        if not isinstance(auth, str):
            return False
        return hmac.compare_digest(auth.encode("utf-8"), self.auth_token.encode("utf-8"))

    def _handle(self, identity: bytes, data: bytes) -> None:
        try:
            request_id, cmd, payload, auth = parse_request(data)
        except ProtocolError as exc:
            # Answer with the request id when it could be read, so the client's request ends instead of hanging.
            log.warning("rejected a malformed request (%s): %s", exc.code, exc)
            self.send(identity, exc.request_id, Event.ERROR, error_payload(
                exc.code, str(exc), hint="The client and the model runtime come from different Noelle versions; "
                                         "update or recreate the runtime environment."
                if exc.code == ErrorCode.PROTOCOL_MISMATCH else None,
                protocol_version=PROTOCOL_VERSION))
            return
        if not self._authorized(auth):
            self.send(identity, request_id, Event.ERROR, error_payload(ErrorCode.UNAUTHORIZED, "Invalid worker token."))
            return
        if identity in self.subscribers:
            self.subscribers[identity] = time.time()
        if cmd in LIGHT_COMMANDS:
            try:
                self._handle_light(identity, request_id, cmd, payload)
            except Exception as exc:  # pragma: no cover - defensive
                log.exception("light command %s failed", cmd)
                self.send(identity, request_id, Event.ERROR, error_payload(ErrorCode.INTERNAL, str(exc)))
            return
        network = self._is_network_job(cmd, payload)
        job = Job(identity, request_id, cmd, payload, lane="network" if network else "gpu")
        refusal: tuple[ErrorCode, str, str | None] | None = None
        with self._jobs_lock:
            if self._active_job(request_id) is not None:
                refusal = (ErrorCode.DUPLICATE_REQUEST, f"A request with id {request_id} is already queued or "
                                                        "running.", "Send each request with a new id.")
            elif self.max_queue and self._queued_count() >= self.max_queue:
                refusal = (ErrorCode.BUSY, f"The model runtime already has {self.max_queue} queued requests.",
                           "Wait for running jobs to finish, then try again.")
            else:
                if network:
                    self.net_jobs[request_id] = job
                    position = 0
                    busy = False
                else:
                    position = len(self.pending)  # jobs ahead of this one, excluding the running job
                    busy = self.current is not None
                    self.pending[request_id] = job
        if refusal is not None:
            code, message, hint = refusal
            log.warning("refused %s %s: %s", cmd, request_id, code)
            self.send(identity, request_id, Event.ERROR, error_payload(code, message, hint))
            return
        log.info("queued %s %s on the %s lane (position %d, busy=%s)", cmd, request_id, job.lane, position, busy)
        # "heartbeats": this worker sends job-scoped heartbeats to the requesting socket (see _job_heartbeats).
        self.send(identity, request_id, Event.ACK, {"queued": busy or position > 0, "position": position,
                                                    "lane": job.lane, "pid": os.getpid(), "heartbeats": True})
        if network:
            self._network_pool().submit(self._run_network_job, job)
        else:
            self.jobs.put(job)

    @staticmethod
    def _is_network_job(cmd: Command, payload: dict[str, Any]) -> bool:
        if cmd == Command.WEB_SEARCH:
            return True
        return cmd == Command.RUN_TOOL and str(payload.get("name") or "") in NETWORK_TOOLS

    def _active_job(self, request_id: str) -> Job | None:
        """The queued or running job with this id (caller holds ``_jobs_lock``)."""
        if request_id in self.pending:
            return self.pending[request_id]
        if request_id in self.net_jobs:
            return self.net_jobs[request_id]
        if self.current is not None and self.current.request_id == request_id:
            return self.current
        return None

    def _queued_count(self) -> int:
        """Jobs waiting for a lane, excluding cancelled ones (caller holds ``_jobs_lock``)."""
        return len(self.pending) + sum(1 for job in self.net_jobs.values() if job.started_at is None)

    # --------------------------------------------------------- light commands
    def _handle_light(self, identity: bytes, request_id: str, cmd: Command, payload: dict[str, Any]) -> None:
        if cmd == Command.HELLO:
            self.subscribers[identity] = time.time()
            while len(self.subscribers) > MAX_SUBSCRIBERS:  # forget the oldest reconnected clients
                self.subscribers.pop(min(self.subscribers, key=self.subscribers.__getitem__), None)
            refresh = bool(payload.get("refresh"))
            with self._caps_lock:
                ready = self._caps is not None and not self._caps_dirty and not refresh
            if ready:
                self.send(identity, request_id, Event.RESULT, self.hello_payload())
            else:  # answered by the I/O loop once the helper thread has the runtime facts
                self._hello_waiters.append((identity, request_id))
                self._request_caps(refresh=refresh)
        elif cmd == Command.PING:
            self.send(identity, request_id, Event.RESULT, {"pong": True, "pid": os.getpid(),
                                                           "uptime_s": time.time() - self.started,
                                                           "runtime_ready": self.runtime_ready.is_set(),
                                                           "lane_alive": self.lane_alive(),
                                                           "protocol_version": PROTOCOL_VERSION})
        elif cmd == Command.HARDWARE_STATS:
            self.send(identity, request_id, Event.RESULT, self.safe_heartbeat_payload())
        elif cmd == Command.LIST_LOADED:
            models = self.models.snapshot() if self.models is not None else []
            self.send(identity, request_id, Event.RESULT, {"models": models})
        elif cmd == Command.STOP_GENERATION:
            stopped = self.stop(payload.get("target_id"), identity=identity, scope=payload.get("scope"))
            self.send(identity, request_id, Event.RESULT, {"stopped": stopped})
        elif cmd == Command.RAG_LIST_COLLECTIONS:
            self.send(identity, request_id, Event.RESULT, {"collections": self.rag().list_collections()})
        elif cmd == Command.RAG_LIST_DOCUMENTS:
            collection = payload.get("collection") if isinstance(payload.get("collection"), str) else None
            self.send(identity, request_id, Event.RESULT, {"documents": self.rag().list_documents(collection)})
        elif cmd == Command.QUANTIZE_CAPABILITIES:
            from noelle.runtime import quantization_engine

            device = self.device or ("mps" if sys.platform == "darwin" else "cpu")
            self.send(identity, request_id, Event.RESULT,
                      {"device": device, "methods": quantization_engine.capabilities(device)})
        elif cmd == Command.SHUTDOWN:
            self.send(identity, request_id, Event.RESULT, {"shutting_down": True})
            self.running = False

    # ---------------------------------------------------------- cancellation
    def stop(self, target_id: Any = None, *, identity: bytes | None = None, scope: Any = None) -> list[str]:
        """``STOP_GENERATION`` semantics.

        * a specific ``target_id``: that job, whoever sent it (the API server and the desktop stop by id);
        * no target (``None``, ``""``, legacy ``"all"`` or ``"*"`` without ``scope``): only the jobs of the
          sending socket (``identity``), so one client's Stop never cancels another client's work;
        * ``target_id="*"`` with ``scope="all"``: every job of every client.
        """
        if target_id == "*" and scope == "all":
            log.info("stop requested for every job")
            return self.stop_all()
        if isinstance(target_id, str) and target_id and target_id not in ("*", "all"):
            stopped = self._cancel(lambda job: job.request_id == target_id)
            if not stopped:
                log.debug("stop request for %s matched no active job", target_id)
            return stopped
        if identity is None:
            return []
        return self._cancel(lambda job: job.identity == identity)

    def stop_all(self) -> list[str]:
        """Cancel every queued and running job (shutdown, parent exit, explicit ``"*"``/``all``)."""
        return self._cancel(lambda job: True)

    def _cancel(self, match: Callable[[Job], bool]) -> list[str]:
        stopped: list[str] = []
        dropped: list[Job] = []
        with self._jobs_lock:
            for job in list(self.pending.values()):
                if match(job):
                    del self.pending[job.request_id]
                    job.finished = True  # the lane skips it when it is dequeued
                    dropped.append(job)
            for job in list(self.net_jobs.values()):
                if job.started_at is None and not job.finished and match(job):
                    del self.net_jobs[job.request_id]
                    job.finished = True
                    dropped.append(job)
            running = [job for job in (self.current, *self.net_jobs.values())
                       if job is not None and job.started_at is not None and match(job)]
        for job in dropped:
            job.stop_event.set()
            stopped.append(job.request_id)
            log.info("cancelled queued %s %s", job.cmd, job.request_id)
            self.send(job.identity, job.request_id, Event.ERROR,
                      error_payload(ErrorCode.CANCELLED, "The request was cancelled before it started."))
        for job in running:
            log.info("cancellation requested for %s %s", job.cmd, job.request_id)
            job.stop_event.set()
            stopped.append(job.request_id)
        return stopped

    # ------------------------------------------------------------- HELLO caps
    def hello_payload(self) -> dict[str, Any]:
        with self._caps_lock:
            caps = self._caps
        if caps is None:  # a direct caller (tests); the I/O thread only calls this once the facts are ready
            caps = self._collect_caps()
        return {"version": __version__, "protocol_version": PROTOCOL_VERSION, "pid": os.getpid(), "port": self.port,
                "runtime_ready": self.runtime_ready.is_set(), "device": self.device, "init_error": self.init_error,
                # The shell has no transformers: publish the worker's model types/backends so Discover
                # and the detail page evaluate the same runnability rules as the loaders.
                "runtime_caps": caps}

    @staticmethod
    def _collect_caps() -> dict[str, Any]:
        from noelle.runtime import runnability

        try:
            return runnability.collect_runtime_facts().to_payload()
        except Exception as exc:  # noqa: BLE001 - HELLO must still be answered
            log.warning("collecting runtime facts failed: %s", exc)
            return {}

    def _request_caps(self, *, refresh: bool = False) -> None:
        """Compute HELLO's runtime facts on the helper thread (one at a time); ``refresh`` drops the cache first."""
        with self._caps_lock:
            if refresh:
                self._caps_dirty = True
            if self._caps_thread is not None and self._caps_thread.is_alive():
                return  # the running pass picks up the dirty flag before it finishes
            if self._caps is not None and not self._caps_dirty:
                return
            self._caps_thread = threading.Thread(target=self._caps_loop, name="noelle-runtime-facts", daemon=True)
            self._caps_thread.start()

    def _caps_loop(self) -> None:
        from noelle.runtime import runnability

        if self._lane_started:  # let the lane finish importing torch first; never wait forever
            self.runtime_ready.wait(timeout=60.0)
        while True:
            with self._caps_lock:
                refresh, self._caps_dirty = self._caps_dirty, False
            if refresh:
                runnability.clear_runtime_facts_cache()
            caps = self._collect_caps()
            with self._caps_lock:
                self._caps = caps
                self._caps_rev += 1
                if not self._caps_dirty:
                    return

    def _flush_hello_waiters(self) -> None:
        with self._caps_lock:
            busy = self._caps_thread is not None and self._caps_thread.is_alive()
            ready = self._caps is not None and not self._caps_dirty and not busy
        if not ready:
            return
        waiters, self._hello_waiters = self._hello_waiters, []
        payload = self.hello_payload()
        for identity, request_id in waiters:
            self.send(identity, request_id, Event.RESULT, payload)

    # -------------------------------------------------------------- heartbeat
    def lane_alive(self) -> bool:
        return self._gpu_thread.is_alive()

    def heartbeat_payload(self) -> dict[str, Any]:
        with self._jobs_lock:
            current = self.current.describe() if self.current is not None else None
            queue_depth = len(self.pending)  # cancelled jobs are removed from pending at once
            network = [job.describe() for job in self.net_jobs.values() if job.started_at is not None]
        data: dict[str, Any] = {
            "pid": os.getpid(),
            "uptime_s": time.time() - self.started,
            "protocol_version": PROTOCOL_VERSION,
            "runtime_ready": self.runtime_ready.is_set(),
            "init_error": self.init_error,
            "device": self.device,
            "lane_alive": self.lane_alive(),
            "lane_restarts": self.lane_restarts,
            "current": current,
            "network_jobs": network,
            "queue_depth": queue_depth,
            "busy": current["cmd"] if current is not None else None,
            "runtime_caps_rev": self._caps_rev,
            "loaded": [],
        }
        if self.models is not None and self.device is not None:
            from noelle.runtime import devices

            data["memory"] = devices.memory_snapshot(self.device)
            budget = self.models.budget()
            data["budget"] = {"total": budget.total_bytes, "usable": budget.usable_bytes, "headroom": budget.headroom}
            data["loaded"] = self.models.snapshot()
            if "mlx.core" in sys.modules:
                try:
                    import mlx.core as mx

                    data["memory"]["mlx_active"] = int(mx.get_active_memory())
                except Exception:
                    pass
        else:
            vm = psutil.virtual_memory()
            data["memory"] = {"system_total": vm.total, "system_available": vm.available,
                              "process_rss": psutil.Process().memory_info().rss}
        data["backends"] = self.backends()
        return data

    def safe_heartbeat_payload(self) -> dict[str, Any]:
        """The heartbeat, or a minimal one with an ``error`` field: telemetry must never stop the heartbeat."""
        try:
            return self.heartbeat_payload()
        except Exception as exc:  # noqa: BLE001
            now = time.monotonic()
            if now - self._heartbeat_error_logged > 60.0:
                self._heartbeat_error_logged = now
                log.warning("heartbeat telemetry failed; sending a minimal heartbeat", exc_info=True)
            return self._minimal_heartbeat(error=f"{type(exc).__name__}: {exc}")

    def _minimal_heartbeat(self, **extra: Any) -> dict[str, Any]:
        data: dict[str, Any] = {"pid": os.getpid(), "uptime_s": time.time() - self.started,
                                "protocol_version": PROTOCOL_VERSION, "runtime_ready": self.runtime_ready.is_set(),
                                "init_error": self.init_error, "device": self.device, "lane_alive": None,
                                "current": None, "queue_depth": None, "busy": None}
        try:
            data["lane_alive"] = self.lane_alive()
            current = self.current
            data["current"] = current.describe() if current is not None else None
            data["busy"] = str(current.cmd) if current is not None else None
            data["queue_depth"] = len(self.pending)
            if self.models is not None:
                data["loaded"] = self.models.snapshot()
        except Exception:  # noqa: BLE001 - whatever is known is enough
            pass
        data.update(extra)
        return data

    def _tick(self) -> None:
        """Once per heartbeat interval on the I/O thread: lane supervision, watchdog, heartbeats. Never raises."""
        for step in (self._check_lane, self._check_slow_jobs, self._send_heartbeats):
            try:
                step()
            except Exception:  # noqa: BLE001 - the I/O loop must survive its own housekeeping
                log.exception("worker housekeeping step %s failed", getattr(step, "__name__", step))

    def _send_heartbeats(self) -> None:
        if self.subscribers:
            self.broadcast(Event.HEARTBEAT, self.safe_heartbeat_payload())
        self._job_heartbeats()

    def _job_heartbeats(self) -> None:
        """A small liveness frame for sockets with an active job that are not HELLO subscribers.

        Per-request clients (``WorkerClient``, the API server) never send HELLO, so without this a
        worker that died or wedged would only show up as a request timeout minutes later.
        """
        with self._jobs_lock:
            jobs = [*self.pending.values(), *self.net_jobs.values()]
            if self.current is not None:
                jobs.append(self.current)
            current = self.current.describe() if self.current is not None else None
            depth = len(self.pending)
        identities = {job.identity for job in jobs} - set(self.subscribers)
        if not identities:
            return
        payload = {"scope": "job", "pid": os.getpid(), "uptime_s": time.time() - self.started,
                   "protocol_version": PROTOCOL_VERSION, "runtime_ready": self.runtime_ready.is_set(),
                   "lane_alive": self.lane_alive(), "current": current, "queue_depth": depth}
        for identity in identities:
            self.send(identity, None, Event.HEARTBEAT, payload)

    def _check_slow_jobs(self) -> None:
        if not self.slow_job_s:
            return
        now = time.monotonic()
        with self._jobs_lock:
            running = [job for job in (self.current, *self.net_jobs.values())
                       if job is not None and job.started_at is not None]
        for job in running:
            elapsed = now - (job.started_at or now)
            if elapsed >= self.slow_job_s and now - job.slow_logged_at >= self.slow_job_s:
                job.slow_logged_at = now
                log.warning("slow job: %s %s has been running for %.0f s on the %s lane (threshold %.0f s)",
                            job.cmd, job.request_id, elapsed, job.lane, self.slow_job_s)

    def backends(self) -> dict[str, bool]:
        """Optional engines available in *this* environment (the UI may run in another one).

        Re-checked every 30 s so a component installed while the app runs shows up; a change also
        invalidates the cached runtime facts that HELLO publishes.
        """
        now = time.time()
        if self._backends is None or now - self._backends_at > BACKEND_REFRESH_S:
            from noelle.runtime.capabilities import detect_backends

            previous = self._backends
            try:
                self._backends = detect_backends()
            except Exception:  # telemetry must never take the worker down
                log.debug("backend detection failed", exc_info=True)
                self._backends = previous if previous is not None else {}
            self._backends_at = now
            if previous is not None and self._backends != previous:
                log.info("installed backends changed; refreshing the runtime facts")
                self._request_caps(refresh=True)
        return self._backends

    # --------------------------------------------------------------- GPU lane
    def _start_lane(self) -> None:
        self._lane_started = True
        self._gpu_thread.start()

    def _check_lane(self) -> None:
        """Restart the GPU lane if it died; fail the job it was running (exactly one terminal event)."""
        if not self.running or not self._lane_started or self._gpu_thread.is_alive():
            return
        job = self._lane_job
        log.error("the GPU lane thread died%s; restarting it",
                  f" while running {job.cmd} {job.request_id}" if job is not None else "")
        with self._jobs_lock:
            self.current = None
            self._lane_job = None
        if job is not None and not job.finished:
            job.finished = True
            self.send(job.identity, job.request_id, Event.ERROR, error_payload(
                ErrorCode.INTERNAL, "The model runtime's GPU lane stopped unexpectedly while running this request.",
                hint="Try again; the lane was restarted. If it repeats, restart the runtime."))
        self.lane_restarts += 1
        self._gpu_thread = threading.Thread(target=self._gpu_loop, name="noelle-gpu-lane", daemon=True)
        self._gpu_thread.start()

    def _init_runtime(self) -> None:
        from noelle.runtime import devices
        from noelle.runtime.model_manager import ModelManager

        self.models = ModelManager(self.device_pref, memory_override_gb=self.memory_budget_gb,
                                   headroom=self.headroom, keep_loaded=self.keep_loaded,
                                   on_change=self._models_changed, max_loaded=self.max_loaded_models)
        self.device = self.models.device
        log.info("runtime ready on %s (%s)", self.device, devices.device_name(self.device))

    def _models_changed(self) -> None:
        if self.models is not None:
            self.broadcast(Event.MODELS_CHANGED, {"loaded": self.models.snapshot()})

    def _gpu_loop(self) -> None:
        if not self.runtime_ready.is_set():
            try:
                self._init_runtime()
            except BaseException as exc:  # noqa: BLE001 - jobs report it; the lane keeps serving
                self.init_error = f"{type(exc).__name__}: {exc}"
                log.exception("runtime initialisation failed")
            finally:
                self.runtime_ready.set()
        while True:
            job = self.jobs.get()
            if job is None:
                self._release_models()
                return
            try:
                self._run_lane_job(job)
            except BaseException:  # noqa: BLE001 - the lane must survive anything a job does
                try:
                    log.critical("an error escaped the GPU lane's job guard", exc_info=True)
                except BaseException:  # noqa: BLE001
                    pass

    def _run_lane_job(self, job: Job) -> None:
        with self._jobs_lock:
            if self.pending.get(job.request_id) is job:
                del self.pending[job.request_id]
            if job.finished:  # cancelled while queued: CANCELLED was already sent
                log.debug("skipping cancelled %s %s", job.cmd, job.request_id)
                return
            job.started_at = time.monotonic()
            self.current = job
            self._lane_job = job
        log.info("running %s %s", job.cmd, job.request_id)
        try:
            try:
                if job.stop_event.is_set():
                    from noelle.runtime.errors import Cancelled

                    raise Cancelled("The request was cancelled before it started.")
                if self.init_error:
                    from noelle.runtime.errors import DependencyMissing

                    raise DependencyMissing(f"The runtime failed to start: {self.init_error}",
                                            hint='Install the runtime extras: pip install "noelle[runtime]"')
                self._run_job(JobContext(self, job))
            except BaseException as exc:  # noqa: BLE001 - report everything (SystemExit included) to the client
                self._report_failure_safe(job, exc)
                del exc
        finally:
            with self._jobs_lock:
                self.current = None
            self._lane_job = None
            log.info("%s finished in %.0f ms", job.cmd, (time.monotonic() - (job.started_at or 0.0)) * 1000)

    def _release_models(self) -> None:
        """Shutdown: unload every model on the lane that owns them (frees VRAM, stops llama-server children)."""
        if self.models is None:
            return
        try:
            unloaded = self.models.unload_matching(None)
            if unloaded:
                log.info("unloaded %d model(s) at shutdown", len(unloaded))
        except BaseException:  # noqa: BLE001 - shutting down regardless
            log.warning("unloading models at shutdown failed", exc_info=True)

    # ---------------------------------------------------------- network lane
    def _network_pool(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._net_pool is None:
            self._net_pool = concurrent.futures.ThreadPoolExecutor(max_workers=NETWORK_LANE_THREADS,
                                                                   thread_name_prefix="noelle-net-lane")
        return self._net_pool

    def _run_network_job(self, job: Job) -> None:
        with self._jobs_lock:
            if job.finished:  # cancelled while queued
                self.net_jobs.pop(job.request_id, None)
                return
            job.started_at = time.monotonic()
        log.info("running %s %s on the network lane", job.cmd, job.request_id)
        try:
            try:
                if job.stop_event.is_set():
                    from noelle.runtime.errors import Cancelled

                    raise Cancelled("The request was cancelled before it started.")
                self._run_job(JobContext(self, job))
            except BaseException as exc:  # noqa: BLE001
                self._report_failure_safe(job, exc)
                del exc
        finally:
            with self._jobs_lock:
                self.net_jobs.pop(job.request_id, None)
            log.info("%s finished in %.0f ms", job.cmd, (time.monotonic() - (job.started_at or 0.0)) * 1000)

    # ---------------------------------------------------------- failures
    def _report_failure_safe(self, job: Job, exc: BaseException) -> None:
        """:meth:`_report_failure` that cannot raise: the client always gets its terminal event."""
        try:
            self._report_failure(job, exc)
        except BaseException:  # noqa: BLE001
            try:
                log.error("reporting the failure of %s %s failed", job.cmd, job.request_id, exc_info=True)
                if not job.finished:
                    from noelle.runtime.errors import redact_secrets

                    self._send_terminal_error(job, error_payload(
                        ErrorCode.INTERNAL, redact_secrets(f"{type(exc).__name__}: {exc}")[:1000]))
            except BaseException:  # noqa: BLE001 - nothing else can be done
                pass

    def _send_terminal_error(self, job: Job, payload: dict[str, Any]) -> None:
        job.finished = True
        self.send(job.identity, job.request_id, Event.ERROR, payload)

    def _report_failure(self, job: Job, exc: BaseException) -> None:
        from noelle.runtime.errors import NoelleRuntimeError, redact_secrets

        if job.finished:
            log.warning("%s %s raised after its terminal event: %s", job.cmd, job.request_id,
                        redact_secrets(f"{type(exc).__name__}: {exc}"))
            return
        oom = isinstance(exc, MemoryError)
        if not oom and self.models is not None:
            from noelle.runtime import devices

            oom = devices.is_oom(exc)
        if oom:
            log.warning("%s %s: out of memory (%s)", job.cmd, job.request_id, redact_secrets(str(exc))[:500])
            _drop_traceback(exc)  # the failed job's frames hold its tensors: release them before flushing
            payload = self._oom_payload()
        elif isinstance(exc, OSError) and getattr(exc, "errno", None) in _DISK_FULL_ERRNOS:
            log.warning("%s %s: disk full (%s)", job.cmd, job.request_id, exc)
            payload = error_payload(ErrorCode.DISK_FULL, "There is not enough free disk space to finish the request.",
                                    hint="Free disk space or move the model cache in Settings › Storage.",
                                    path=str(getattr(exc, "filename", "") or "") or None)
        elif isinstance(exc, NoelleRuntimeError):
            log.warning("%s %s failed (%s): %s", job.cmd, job.request_id, exc.code, exc.message)
            payload = error_payload(exc.code, exc.message, exc.hint, **getattr(exc, "extra", {}))
        else:
            detail = redact_secrets("".join(traceback.format_exception(exc)))
            log.error("%s failed:\n%s", job.cmd, detail)
            payload = error_payload(ErrorCode.INTERNAL, redact_secrets(f"{type(exc).__name__}: {exc}"),
                                    detail=detail[-4000:])
        self._send_terminal_error(job, payload)

    def _oom_payload(self) -> dict[str, Any]:
        """Flush the allocator, then measure: ``recovered`` is only true when memory actually came back."""
        from noelle.runtime import devices

        device = self.device
        if device:
            before = devices.allocated_bytes(device)
            devices.empty_cache(device)
            after = devices.allocated_bytes(device)
        else:  # the runtime never initialised (a host MemoryError): nothing to flush or measure
            import gc

            gc.collect()
            before = after = None
        usable = None
        if self.models is not None:
            try:
                usable = int(self.models.budget().usable_bytes)
            except Exception:  # noqa: BLE001
                usable = None
        recovered = after is not None and ((before is not None and after < before)
                                           or (usable is not None and after <= usable))
        snapshot = devices.memory_snapshot(device) if device else {}
        if recovered:
            message = "The model ran out of accelerator memory. The allocator cache was flushed and memory was released."
        else:
            message = ("The model ran out of accelerator memory, and memory is still in use after flushing the "
                       "allocator cache.")
        return error_payload(ErrorCode.OOM, message,
                             hint="Lower max tokens, unload other models, or switch to a 4-bit build."
                             + ("" if recovered else " Restart the runtime if requests keep failing."),
                             memory=snapshot, recovered=recovered, allocated_before=before, allocated_after=after)

    def _run_job(self, ctx: JobContext) -> None:
        handler = _HANDLERS.get(ctx.job.cmd)
        if handler is None:
            from noelle.runtime.errors import BadRequest

            raise BadRequest(f"Command {ctx.job.cmd} is not handled by the GPU lane.")
        _maybe_hang(ctx)
        handler(self, ctx)

    # --------------------------------------------------------------- helpers
    def rag(self) -> Any:
        if self._rag_engine is None:
            from noelle.runtime.rag_engine import RagEngine

            self._rag_engine = RagEngine(paths.vector_store_dir())
        return self._rag_engine

    def spec(self, payload: dict[str, Any], default_task: str) -> Any:
        from noelle.runtime.model_manager import ModelSpec

        data = dict(payload)
        data.setdefault("task", default_task)
        if not data.get("task"):
            data["task"] = default_task
        return ModelSpec.from_payload(data)

    # ---------------------------------------------------------- lifecycle
    def _watch_parent(self) -> None:
        while self.running:
            time.sleep(2.0)
            if not psutil.pid_exists(self.parent_pid or 0):
                log.warning("parent process %s exited; shutting down", self.parent_pid)
                self.running = False
                self.stop_all()
                time.sleep(3.0)
                from noelle.runtime import children

                children.kill_owned()  # os._exit skips atexit: stop llama-server and bridges explicitly
                os._exit(0)

    def _write_discovery_file(self) -> None:
        if not self.publish_discovery:
            return
        from noelle.storage.atomic import atomic_write_json

        try:
            atomic_write_json(paths.runtime_dir() / "worker.json",
                              {"host": self.host, "port": self.port, "pid": os.getpid(), "started": self.started,
                               "version": __version__, "protocol_version": PROTOCOL_VERSION}, indent=None)
        except OSError:
            log.warning("could not write the worker discovery file", exc_info=True)

    def _shutdown(self) -> None:
        self.running = False
        self.stop_all()  # queued clients get CANCELLED now; the running job sees its stop event
        self.jobs.put(None)  # the lane unloads every model when it reaches the sentinel
        if self._lane_started:
            self._gpu_thread.join(timeout=LANE_JOIN_TIMEOUT_S)
            if self._gpu_thread.is_alive():
                log.warning("the GPU lane did not stop within %.0f s; models were not unloaded", LANE_JOIN_TIMEOUT_S)
        if self._net_pool is not None:
            self._net_pool.shutdown(wait=False, cancel_futures=True)
        try:
            self._drain_outbox()  # deliver the last terminal events before the sockets close
        except zmq.ZMQError:
            pass
        try:
            from noelle.runtime import children

            children.kill_owned()
        except Exception:  # noqa: BLE001
            log.warning("stopping child processes failed", exc_info=True)
        try:
            discovery = paths.runtime_dir() / "worker.json"
            data = json.loads(discovery.read_text(encoding="utf-8"))
            if data.get("pid") == os.getpid():
                discovery.unlink()
        except (OSError, ValueError):
            pass
        with self._push_lock:
            for sock in self._push_sockets:
                sock.close(linger=0)
        self.outbox.close(linger=0)
        self.router.close(linger=0)
        log.info("worker stopped")


# ============================================================================
# GPU lane command handlers
# ============================================================================


def _request_id(ctx: Any) -> str:
    return str(getattr(getattr(ctx, "job", None), "request_id", None) or "")


def _check_cancelled(ctx: Any, what: str = "The request") -> None:
    """Cheap cancellation point between the stages of a job (after a model load, between chunks)."""
    stop_event = getattr(ctx, "stop_event", None)
    if stop_event is not None and stop_event.is_set():
        from noelle.runtime.errors import Cancelled

        raise Cancelled(f"{what} was cancelled.")


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, list):
                return "".join(p.get("text", "") for p in content if isinstance(p, dict))
            return str(content or "")
    return ""


def compose_system_prompt(system_prompt: str | None, blocks: list[str]) -> str | None:
    if not blocks:
        return system_prompt
    guide = ("Answer using the context below when it is relevant. Cite sources inline with their bracketed "
             "numbers, like [1]. If the context does not contain the answer, say so.")
    context = "\n\n".join(blocks)
    base = f"{system_prompt}\n\n" if system_prompt else ""
    return f"{base}{guide}\n\n### Context\n{context}"


def _cmd_load(worker: Worker, ctx: JobContext) -> None:
    spec = worker.spec(ctx.payload, "text-generation")
    already = worker.models.get(spec.key(worker.models.resolve_device(spec))) is not None
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    if ctx.stop_event.is_set():
        # A load cannot be interrupted mid-flight, but a cancelled request must not leave the
        # model resident and must not report success.
        worker.models.unload(loaded.key)
        from noelle.runtime.errors import Cancelled

        raise Cancelled("The model load was cancelled.")
    ctx.emit(Event.RESULT, {"model": loaded.describe(), "already_loaded": already})


def _cmd_unload(worker: Worker, ctx: JobContext) -> None:
    """Unload and *measure*: ``freed_bytes`` and ``memory_after`` come from the allocator and the process RSS."""
    key = ctx.payload.get("key")
    if key:
        keys = [str(key)]
    elif ctx.payload.get("all"):
        keys = worker.models.keys_matching(None)
    else:
        keys = worker.models.keys_matching(ctx.payload.get("model_id"))
    ctx.emit(Event.RESULT, worker.models.unload_keys(keys))


def _embedder_for(worker: Worker, model_id: str, ctx: JobContext) -> Any:
    from noelle.runtime.model_manager import ModelSpec

    spec = ModelSpec(model_id=model_id, task="sentence-similarity",
                     local_path=ctx.payload.get("embedding_local_path"))
    return worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))


def _web_engine(payload: dict[str, Any]) -> Any:
    from noelle.config import get_settings
    from noelle.runtime.web_search_engine import WebSearchEngine

    settings = get_settings()
    web = payload or {}
    return WebSearchEngine(
        web.get("searxng_url") or settings.get("web_search.searxng_url"),
        timeout=float(web.get("timeout_s") or settings.get("web_search.timeout_s", 10)),
        results_per_query=int(web.get("results_per_query") or settings.get("web_search.results_per_query", 4)),
        context_chars=int(web.get("context_chars") or settings.get("web_search.context_chars", 8000)),
    )


def _ground(worker: Worker, ctx: JobContext, loaded: Any, messages: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    from noelle.config import get_settings

    grounding = ctx.payload.get("grounding") or {}
    question = _last_user_text(messages)
    blocks: list[str] = []
    sources: list[dict[str, Any]] = []
    settings = get_settings()
    rag_cfg = grounding.get("rag") or {}
    if rag_cfg.get("collection") and question:
        rag = worker.rag()
        info = rag.collection_info(rag_cfg["collection"])
        if info is None:
            from noelle.runtime.errors import BadRequest

            raise BadRequest(f"Document collection '{rag_cfg['collection']}' does not exist.")
        ctx.status("retrieve", f"Searching '{rag_cfg['collection']}'…")
        embedder = _embedder_for(worker, info["embedding_model"], ctx)
        with worker.models.pinned(embedder.key):
            hits = rag.query(rag_cfg["collection"], question, embedder.engine,
                             top_k=int(rag_cfg.get("top_k") or settings.get("rag.top_k", 4)),
                             retrieval_mode=rag_cfg.get("retrieval_mode"))
        budget = int(rag_cfg.get("context_chars") or settings.get("rag.context_chars", 6000))
        start = len(sources) + 1
        if hits:
            context = rag.format_context(hits, budget, start_index=start)
            if context.strip():
                blocks.append(context)
            for offset, hit in enumerate(hits):
                index = start + offset
                if f"[{index}]" in context:  # only sources that fit the context budget
                    sources.append({"index": index, "kind": "document", **hit})
        else:
            ctx.status("retrieve", "No matching passages in the collection.")
    web_cfg = grounding.get("web") or {}
    if web_cfg.get("enabled") and question:
        engine = _web_engine(web_cfg)

        def generate_queries(prompt: str) -> list[str]:
            ctx.status("web", "Writing search queries…")
            text = loaded.engine.complete(
                "Write up to 3 short web search queries (one per line, no numbering, no quotes) that would "
                f"find information to answer this request:\n\n{prompt}", max_new_tokens=64)
            queries = []
            for line in text.splitlines():
                cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip("\"'")
                if cleaned:
                    queries.append(cleaned)
            return queries[:3]

        embedder = None
        embed_model = web_cfg.get("embedding_model") or settings.get("rag.embedding_model")
        try:
            embedder = _embedder_for(worker, embed_model, ctx)
        except Exception as exc:  # reranking is optional; fall back to lexical order
            ctx.status("web", f"Embedding model unavailable ({exc}); using lexical ranking.")
        from noelle.runtime.errors import BadRequest

        try:
            with worker.models.pinned(*([embedder.key] if embedder else [])):
                outcome = engine.ground(question, generate_queries=generate_queries,
                                        embedder=embedder.engine if embedder else None,
                                        max_queries=int(web_cfg.get("max_queries")
                                                        or settings.get("web_search.max_queries", 3)),
                                        on_status=lambda msg: ctx.status("web", msg), stop_event=ctx.stop_event,
                                        start_index=len(sources) + 1)
        except BadRequest as exc:  # search provider down or misconfigured: answer without web context
            ctx.status("web", f"Web search unavailable: {exc.message}", warning=True, hint=exc.hint)
            outcome = {}
        if outcome.get("context"):
            blocks.append(outcome["context"])
        for source in outcome.get("sources", []):
            sources.append({"kind": "web", **source})
    return blocks, sources


def _maybe_inject_fault(payload: dict[str, Any]) -> None:
    """Test hook: only active when the worker was started with NOELLE_FAULT_INJECTION=1."""
    if os.environ.get("NOELLE_FAULT_INJECTION") != "1":
        return
    fault = payload.get("_inject")
    if fault == "oom":
        import torch

        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB (injected by test)")
    if fault == "crash":
        os._exit(137)


def _maybe_hang(ctx: JobContext) -> None:
    """Test hook (NOELLE_FAULT_INJECTION=1 only): ``"_inject": "hang"`` keeps any job busy until stopped.

    Lets tests kill or stop a worker mid-request without a model.
    """
    if os.environ.get("NOELLE_FAULT_INJECTION") != "1" or ctx.payload.get("_inject") != "hang":
        return
    deadline = time.monotonic() + float(ctx.payload.get("_hang_s") or 60.0)
    while time.monotonic() < deadline and not ctx.stop_event.is_set():
        time.sleep(0.05)
    _check_cancelled(ctx)


def accepts_tools(engine: Any) -> bool:
    """The engine's ``stream_chat`` takes ``tools`` (native tool calling); older/third-party engines do not."""
    try:
        parameters = inspect.signature(engine.stream_chat).parameters
    except (TypeError, ValueError, AttributeError):
        return False
    return "tools" in parameters or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def requested_tool_calls(result: Any, schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool calls in a generation: the backend's own (native) calls, else calls parsed from the text.

    Only tools that were offered are returned; each gets an id so the client can answer with a tool message.
    """
    from noelle.runtime import tools as tools_mod

    allowed = tools_mod.schema_names(schemas)
    calls: list[dict[str, Any]] = []
    for call in getattr(result, "tool_calls", None) or []:
        if isinstance(call, dict) and call.get("name") in allowed:
            arguments = call.get("arguments")
            calls.append({"id": str(call.get("id") or tools_mod.new_call_id()), "name": str(call["name"]),
                          "arguments": arguments if isinstance(arguments, dict) else {}})
    if not calls:
        calls = [{"id": parsed.id or tools_mod.new_call_id(), "name": parsed.name, "arguments": parsed.arguments}
                 for parsed in tools_mod.parse_tool_calls(str(getattr(result, "text", "") or ""), allowed)]
    return calls


def _cmd_generate(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime import lora_manager
    from noelle.runtime import tools as tools_mod
    from noelle.runtime.errors import BadRequest

    spec = worker.spec(ctx.payload, "text-generation")
    messages = ctx.payload.get("messages") or []
    if not messages and ctx.payload.get("prompt"):
        messages = [{"role": "user", "content": str(ctx.payload["prompt"])}]
    if not messages:
        raise BadRequest("No messages to respond to.")
    tool_schemas = tools_mod.normalize_tool_schemas(ctx.payload.get("tools"))
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    if not hasattr(loaded.engine, "stream_chat"):
        raise BadRequest(f"{spec.model_id} is not a text-generation model.")
    with worker.models.pinned(loaded.key):
        _maybe_inject_fault(ctx.payload)
        if "adapter" in ctx.payload and ctx.payload["adapter"] != loaded.active_adapter:
            lora_manager.set_adapter(loaded, ctx.payload["adapter"])
        blocks, sources = _ground(worker, ctx, loaded, messages)
        if sources:
            ctx.emit(Event.CONTEXT, {"sources": sources})
        system_prompt = compose_system_prompt(ctx.payload.get("system_prompt"), blocks)
        params = GenerationParams.from_dict(ctx.payload.get("params"))
        extra: dict[str, Any] = {}
        if tool_schemas:
            if accepts_tools(loaded.engine):
                extra["tools"] = tool_schemas  # the engine renders them natively or falls back itself
            else:
                system_prompt = tools_mod.with_tool_instructions(system_prompt, tool_schemas)
        ctx.status("generate", "Generating…")
        result = loaded.engine.stream_chat(messages, params, stop_event=ctx.stop_event,
                                           on_text=lambda text: ctx.emit(Event.TOKEN_STREAM, {"text": text}),
                                           system_prompt=system_prompt, **extra)
    worker.models.touch(loaded.key)
    metrics = result.metrics()
    metrics.update(model_key=loaded.key, engine=loaded.engine_name, device=loaded.device,
                   precision=spec.precision, adapter=loaded.active_adapter)
    done: dict[str, Any] = {"text": result.text, "metrics": metrics, "sources": sources}
    if tool_schemas:
        metrics["tool_mode"] = metrics.get("tool_mode") or "prompt"
        calls = [] if ctx.stop_event.is_set() else requested_tool_calls(result, tool_schemas)
        if calls:
            log.info("generation %s requested %d tool call(s) (%s)", _request_id(ctx), len(calls),
                     metrics["tool_mode"])
        for call in calls:
            ctx.emit(Event.TOOL_CALL, call)
        done["tool_calls"] = calls
    ctx.emit(Event.GENERATION_COMPLETE, done)


def _cmd_vision(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime.errors import BadRequest

    image_path = ctx.payload.get("image_path")
    if not image_path or not os.path.isfile(image_path):
        raise BadRequest("Pick an image first.")
    spec = worker.spec(ctx.payload, "image-text-to-text")
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    params = GenerationParams.from_dict(ctx.payload.get("params"))
    with worker.models.pinned(loaded.key):
        result = loaded.engine.stream(image_path, str(ctx.payload.get("prompt") or ""), params,
                                      stop_event=ctx.stop_event,
                                      on_text=lambda text: ctx.emit(Event.TOKEN_STREAM, {"text": text}))
    metrics = result.metrics()
    metrics.update(model_key=loaded.key, engine=loaded.engine_name, device=loaded.device)
    ctx.emit(Event.GENERATION_COMPLETE, {"text": result.text, "metrics": metrics})


def _cmd_vision_pipeline(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime.errors import BadRequest

    image_path = ctx.payload.get("image_path")
    if not image_path or not os.path.isfile(image_path):
        raise BadRequest("Pick an image first.")
    default = "object-detection" if ctx.job.cmd == Command.DETECT_OBJECTS else "image-classification"
    spec = worker.spec({**ctx.payload, "task": ctx.payload.get("task") or default}, default)
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    _check_cancelled(ctx)
    result = loaded.engine.run(image_path, threshold=float(ctx.payload.get("threshold", 0.5)),
                               top_k=int(ctx.payload.get("top_k", 5)))
    ctx.emit(Event.RESULT, result)


def _cmd_transcribe(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime.errors import BadRequest

    audio_path = ctx.payload.get("audio_path")
    if not audio_path or not os.path.isfile(audio_path):
        raise BadRequest("Pick or record an audio file first.")
    spec = worker.spec(ctx.payload, "automatic-speech-recognition")
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    _check_cancelled(ctx, "The transcription")
    ctx.status("transcribe", "Transcribing…")
    result = loaded.engine.transcribe(audio_path, language=ctx.payload.get("language") or None,
                                      translate=bool(ctx.payload.get("translate")),
                                      timestamps=bool(ctx.payload.get("timestamps", True)))
    ctx.emit(Event.RESULT, result)


_KOKORO_VOICE = re.compile(r"[a-z]{2}_[a-z0-9_]{1,40}")
EMBED_BATCH = 256


def voice_argument(value: Any, engine_name: str | None) -> int | str:
    """The ``voice`` an engine understands: a speaker index, or a Kokoro voice id such as ``af_heart``.

    Anything else (OpenAI names like "alloy" from the API) selects the engine's default voice.
    """
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"-?\d{1,9}", text):
            return int(text)
        if engine_name == "kokoro" and _KOKORO_VOICE.fullmatch(text):
            return text
    return 0


def _cmd_tts(worker: Worker, ctx: JobContext) -> None:
    spec = worker.spec(ctx.payload, "text-to-speech")
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    _check_cancelled(ctx, "The speech synthesis")
    ctx.status("synthesize", "Synthesizing…")
    result = loaded.engine.synthesize(str(ctx.payload.get("text") or ""),
                                      voice=voice_argument(ctx.payload.get("voice", 0), loaded.engine_name),
                                      speed=float(ctx.payload.get("speed", 1.0)),
                                      pitch=float(ctx.payload.get("pitch", 0.0)))
    ctx.emit(Event.RESULT, result)


VOICE_INLINE, VOICE_OVERLAP, VOICE_AFTER = "streaming-inline", "streaming-overlap", "after-generation"
# Chat engines whose compute does not run on the GPU lane's torch/MLX state: llama-server is a child process
# and llama.cpp releases the GIL in native code, so a helper thread can synthesize speech in parallel.
OVERLAP_ENGINES = frozenset({"llama_server", "llama_cpp"})


def voice_mode_for(engine_name: str | None, *, progressive: bool = True) -> str:
    """How a voice turn speaks: inside the token callback on the GPU lane (default, single-threaded and safe on
    MPS/CUDA/CPU), on an overlapping helper thread (out-of-process chat engines) or after generation."""
    if not progressive:
        return VOICE_AFTER
    return VOICE_OVERLAP if engine_name in OVERLAP_ENGINES else VOICE_INLINE


def _pinned(worker: Worker, *keys: str | None) -> Any:
    live = tuple(key for key in keys if key)
    pin = getattr(worker.models, "pinned", None)
    return pin(*live) if live and callable(pin) else contextlib.nullcontext()


def _tts_fits(worker: Worker, spec: Any) -> bool:
    """Whether the TTS model can be resident next to the chat model without evicting it."""
    models = worker.models
    try:
        device = models.resolve_device(spec)
        if models.get(spec.key(device)) is not None:
            return True
        if device != models.device:
            return True  # another device: it does not compete with the chat model for memory
        estimate = models.estimate_bytes(spec, models.resolve_source(spec), device)
        return models.resident_bytes() + estimate <= models.budget().usable_bytes
    except AttributeError:
        return True  # a model manager without memory accounting
    except Exception:  # noqa: BLE001 - not downloaded or unreadable: decided after generation, as before
        return False


def _keep_chunk_file(audio: dict[str, Any], prefix: str, index: int) -> dict[str, Any]:
    """Give each spoken chunk its own file: an engine that names files per second would otherwise overwrite a
    chunk the shell has not played yet with the next one."""
    path = audio.get("audio_path") if isinstance(audio, dict) else None
    if not isinstance(path, str) or not path:
        return audio
    source = Path(path)
    if not source.is_file():
        return audio
    target = source.with_name(f"voice-{prefix}-{index:03d}{source.suffix or '.wav'}")
    try:
        os.replace(source, target)
    except OSError:
        return audio
    return {**audio, "audio_path": str(target)}


def _cmd_voice_turn(worker: Worker, ctx: JobContext) -> None:
    """One local voice turn on the GPU lane: ASR -> LLM with progressive sentence-level TTS.

    Speech starts while the answer is still being generated: every finished sentence is synthesized and sent
    as ``AUDIO_CHUNK`` at once (see :func:`voice_mode_for`). When the TTS model cannot be resident next to the
    chat model, the turn speaks after generation instead. ``STOP_GENERATION`` (barge-in) stops generation and
    pending synthesis; no ``AUDIO_CHUNK`` follows it.
    """
    from noelle.config import get_settings
    from noelle.runtime import voice as voice_mod
    from noelle.runtime.errors import BadRequest, Cancelled
    from noelle.runtime.protocol import GenerationParams

    started = time.perf_counter()
    payload = ctx.payload
    settings = get_settings()
    asr_payload = dict(payload.get("asr") or {})
    tts_payload = dict(payload.get("tts") or {})
    asr_payload.setdefault("model_id", settings.get("voice.asr_model"))
    tts_payload.setdefault("model_id", settings.get("voice.tts_model"))
    if not asr_payload.get("model_id"):
        raise BadRequest("Voice input needs a downloaded ASR model.",
                         hint="Choose one in Settings › Voice.")
    if not tts_payload.get("model_id"):
        raise BadRequest("Voice output needs a downloaded TTS model.",
                         hint="Choose one in Settings › Voice.")
    audio_path = str(payload.get("audio_path") or "")
    if not audio_path or not os.path.isfile(audio_path):
        raise BadRequest("No recording was provided.")

    ctx.status("transcribe", "Transcribing…")
    asr_spec = worker.spec({**asr_payload, "task": "automatic-speech-recognition"},
                           "automatic-speech-recognition")
    asr = worker.models.ensure(asr_spec, on_status=lambda msg: ctx.status("load", msg))
    transcript = asr.engine.transcribe(audio_path, language=payload.get("language") or None,
                                       translate=False, timestamps=False)
    ctx.emit(Event.TRANSCRIPT, {"text": transcript.get("text", ""), "chunks": transcript.get("chunks", [])})
    _check_cancelled(ctx, "The voice turn")

    messages = [dict(message) for message in (payload.get("messages") or []) if isinstance(message, dict)]
    if not messages or messages[-1].get("content") != transcript.get("text", ""):
        messages.append({"role": "user", "content": transcript.get("text", "")})
    ctx.status("load", "Loading the chat model…")
    llm_spec = worker.spec({**payload.get("llm", {}), "task": "text-generation"}, "text-generation")
    llm = worker.models.ensure(llm_spec, on_status=lambda msg: ctx.status("load", msg))
    params = GenerationParams.from_dict(payload.get("params"))
    tts_spec = worker.spec({**tts_payload, "task": "text-to-speech"}, "text-to-speech")
    mode = voice_mode_for(getattr(llm, "engine_name", None), progressive=bool(settings.get("voice.progressive", True)))
    current: dict[str, Any] = {"tts": None}
    if mode != VOICE_AFTER:
        if not _tts_fits(worker, tts_spec):
            log.info("voice turn: the TTS model does not fit next to the chat model; speaking after generation")
            mode = VOICE_AFTER
        else:
            try:
                with _pinned(worker, getattr(llm, "key", None)):  # loading TTS must not evict the chat model
                    current["tts"] = worker.models.ensure(tts_spec, on_status=lambda msg: ctx.status("load", msg))
            except Exception as exc:  # noqa: BLE001 - retried (and reported) after generation, as before
                log.warning("voice turn: TTS not loaded before generation (%s); speaking after generation",
                            type(exc).__name__)
                mode = VOICE_AFTER
    prefix = (_request_id(ctx) or uuid.uuid4().hex)[:8]
    counter = itertools.count()

    def synthesize(text: str) -> dict[str, Any]:
        tts = current["tts"]
        audio = tts.engine.synthesize(text, voice=voice_argument(payload.get("voice", 0),
                                                                 getattr(tts, "engine_name", None)),
                                      speed=float(payload.get("speed", 1.0)), pitch=float(payload.get("pitch", 0.0)))
        return _keep_chunk_file(audio, prefix, next(counter))

    speech = voice_mod.SpeechPipeline(synthesize, lambda chunk: ctx.emit(Event.AUDIO_CHUNK, chunk),
                                      stop_event=ctx.stop_event, overlap=mode == VOICE_OVERLAP)
    streaming = mode != VOICE_AFTER

    def on_text(text: str) -> None:
        ctx.emit(Event.TOKEN_STREAM, {"text": text})
        if streaming:
            speech.feed(text)

    ctx.status("generate", "Generating…")
    with _pinned(worker, getattr(llm, "key", None), getattr(current["tts"], "key", None)):
        try:
            result = llm.engine.stream_chat(messages, params, stop_event=ctx.stop_event, on_text=on_text,
                                            system_prompt=payload.get("system_prompt") or None)
        except BaseException:
            speech.cancel()
            raise
        if streaming:
            if ctx.stop_event.is_set():
                speech.cancel()
            else:
                speech.finish()  # the last sentence, then pending overlapped chunks; raises a synthesis error
    if ctx.stop_event.is_set():
        raise Cancelled("The voice turn was cancelled.")
    if not streaming:
        ctx.status("synthesize", "Synthesizing…")
        current["tts"] = worker.models.ensure(tts_spec, on_status=lambda msg: ctx.status("load", msg))
        speech.feed(result.text)
        speech.finish()
        if ctx.stop_event.is_set():
            raise Cancelled("The voice turn was cancelled.")
    first_audio = speech.first_audio_at
    metrics = result.metrics()
    metrics.update(voice_mode=mode,
                   time_to_first_audio_ms=(first_audio - started) * 1000.0 if first_audio is not None else None,
                   engine=llm.engine_name, device=llm.device, tts_engine=getattr(current["tts"], "engine_name", None),
                   tts_chunks=len(speech.chunks),
                   real_time_factor=transcript.get("metrics", {}).get("real_time_factor"))
    log.info("voice turn %s: %s, %d chunk(s), first audio %s ms", _request_id(ctx), mode, len(speech.chunks),
             f"{metrics['time_to_first_audio_ms']:.0f}" if first_audio is not None else "-")
    ctx.emit(Event.RESULT, {"transcript": transcript.get("text", ""), "text": result.text,
                            "audio_chunks": speech.chunks, "metrics": metrics})


def _cmd_image(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime.pipelines import encode_png_b64

    spec = worker.spec(ctx.payload, "text-to-image")
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    p = ctx.payload
    preview_every = int(p.get("preview_every", 1))

    def on_step(step: int, total: int, preview: bytes | None) -> None:
        ctx.progress(step, total, preview_png=encode_png_b64(preview))

    with worker.models.pinned(loaded.key):
        result = loaded.engine.generate(
            prompt=str(p.get("prompt") or ""), negative_prompt=p.get("negative_prompt") or None,
            steps=int(p.get("steps", 25)), guidance=float(p.get("guidance", 7.0)),
            seed=p.get("seed"), width=int(p.get("width", 512)), height=int(p.get("height", 512)),
            init_image=p.get("init_image") or None, strength=float(p.get("strength", 0.6)),
            stop_event=ctx.stop_event, on_step=on_step, preview_every=preview_every)
    ctx.emit(Event.RESULT, result)


def _cmd_embed(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime.errors import BadRequest

    inputs = ctx.payload.get("inputs")
    if isinstance(inputs, str):
        inputs = [inputs]
    if not inputs or not all(isinstance(t, str) for t in inputs):
        raise BadRequest("inputs must be a string or a list of strings")
    spec = worker.spec(ctx.payload, "sentence-similarity")
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    _check_cancelled(ctx, "The embedding request")
    normalize = bool(ctx.payload.get("normalize", True))
    if len(inputs) <= EMBED_BATCH:
        vectors = loaded.engine.encode(inputs, normalize=normalize)
    else:  # large requests in batches, with a cancellation point between them
        import numpy as np

        parts = []
        for start in range(0, len(inputs), EMBED_BATCH):
            _check_cancelled(ctx, "The embedding request")
            parts.append(np.asarray(loaded.engine.encode(inputs[start:start + EMBED_BATCH], normalize=normalize)))
        vectors = np.concatenate(parts, axis=0)
    tokens = 0
    try:
        tok = loaded.engine.tokenizer
        tokens = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in inputs)
    except Exception:
        tokens = sum(len(t.split()) for t in inputs)
    ctx.emit(Event.RESULT, {"embeddings": vectors.tolist(), "dimension": int(vectors.shape[1]),
                            "model": spec.model_id, "prompt_tokens": tokens})


def _cmd_rag_ingest(worker: Worker, ctx: JobContext) -> None:
    from noelle.config import get_settings
    from noelle.runtime.errors import BadRequest

    settings = get_settings()
    collection = str(ctx.payload.get("collection") or "").strip()
    files = [f for f in ctx.payload.get("files") or [] if isinstance(f, str)]
    if not collection or not files:
        raise BadRequest("A collection name and at least one file are required.")
    rag = worker.rag()
    info = rag.collection_info(collection)
    model_id = (info or {}).get("embedding_model") or ctx.payload.get("embedding_model") or settings.get(
        "rag.embedding_model")
    embedder = _embedder_for(worker, model_id, ctx)
    with worker.models.pinned(embedder.key):
        result = rag.ingest(collection, files, embedder.engine, embedding_model=model_id,
                            chunk_tokens=int(ctx.payload.get("chunk_tokens") or settings.get("rag.chunk_tokens", 512)),
                            overlap=int(ctx.payload["chunk_overlap"] if ctx.payload.get("chunk_overlap") is not None
                                        else settings.get("rag.chunk_overlap", 64)),
                            progress=lambda data: ctx.emit(Event.PROGRESS, data), stop_event=ctx.stop_event)
    ctx.emit(Event.RESULT, result)


def _cmd_rag_query(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime.errors import BadRequest

    collection = str(ctx.payload.get("collection") or "")
    rag = worker.rag()
    info = rag.collection_info(collection)
    if info is None:
        raise BadRequest(f"Collection '{collection}' does not exist.")
    embedder = _embedder_for(worker, info["embedding_model"], ctx)
    _check_cancelled(ctx, "The knowledge search")
    t0 = time.perf_counter()
    hits = rag.query(collection, str(ctx.payload.get("query") or ""), embedder.engine,
                     top_k=int(ctx.payload.get("top_k", 4)),
                     retrieval_mode=ctx.payload.get("retrieval_mode"))
    ctx.emit(Event.RESULT, {"hits": hits, "latency_ms": (time.perf_counter() - t0) * 1000.0})


def _cmd_rag_delete(worker: Worker, ctx: JobContext) -> None:
    ctx.emit(Event.RESULT, {"deleted": worker.rag().delete_collection(str(ctx.payload.get("collection") or ""))})


def _cmd_rag_delete_document(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime.errors import BadRequest

    collection = str(ctx.payload.get("collection") or "").strip()
    paths_ = [p for p in ctx.payload.get("paths") or [] if isinstance(p, str)]
    if not collection or not paths_:
        raise BadRequest("A collection name and at least one document path are required.")
    rag = worker.rag()
    removed = sum(1 for path in paths_ if rag.delete_document(collection, path))
    ctx.emit(Event.RESULT, {"collection": collection, "removed": removed})


class _RagToolAdapter:
    def __init__(self, worker: Worker, ctx: JobContext) -> None:
        self.worker = worker
        self.ctx = ctx

    def query(self, collection: str, text: str, *, top_k: int = 4) -> dict[str, Any]:
        info = self.worker.rag().collection_info(collection)
        if info is None:
            raise ValueError(f"Collection '{collection}' does not exist.")
        embedder = _embedder_for(self.worker, info["embedding_model"], self.ctx)
        return {"hits": self.worker.rag().query(collection, text, embedder.engine, top_k=top_k)}


class _WebToolAdapter:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.engine = _web_engine(payload)

    def search(self, query: str) -> dict[str, Any]:
        return {"results": self.engine.search(query)}


def _cmd_run_tool(worker: Worker, ctx: JobContext) -> None:
    from noelle.config import get_settings
    from noelle.runtime import tools

    name = str(ctx.payload.get("name") or "")
    arguments = ctx.payload.get("arguments") if isinstance(ctx.payload.get("arguments"), dict) else {}
    collection = str(ctx.payload.get("collection") or "") or None
    call_id = str(ctx.payload.get("tool_call_id") or "")
    if name == "web_search" and get_settings().get("privacy.local_only", False):
        result = tools.ToolResult(name, False, "", error="Web search is disabled in Local-only mode.")
    else:
        result = tools.execute_tool(name, arguments, rag=_RagToolAdapter(worker, ctx),
                                    web=_WebToolAdapter(ctx.payload), collection=collection)
    if call_id:  # a native tool call: announce the outcome before the terminal RESULT
        ctx.emit(Event.TOOL_RESULT, {"id": call_id, "name": name, "ok": result.ok, "summary": result.summary,
                                     "error": result.error})
    ctx.emit(Event.RESULT, result.to_dict())


def _cmd_web_search(worker: Worker, ctx: JobContext) -> None:
    engine = _web_engine(ctx.payload)
    query = str(ctx.payload.get("query") or "")
    ctx.emit(Event.RESULT, {"results": engine.search(query)})


def _cmd_quantize(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime import quantization_engine

    spec = worker.spec(ctx.payload, "text-generation")
    source = worker.models.resolve_source(spec)
    worker.models.unload_matching(spec.model_id)  # free memory for the conversion
    result = quantization_engine.quantize(
        source, str(ctx.payload.get("method") or "mlx-4bit"), model_id=spec.model_id,
        output_dir=ctx.payload.get("output_dir"), device=worker.device or "cpu",
        progress=lambda data: ctx.emit(Event.PROGRESS, data), stop_event=ctx.stop_event)
    ctx.emit(Event.RESULT, result)


def _cmd_lora_load(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime import lora_manager

    spec = worker.spec(ctx.payload, "text-generation")
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    result = lora_manager.load_adapter(loaded, str(ctx.payload.get("adapter_id") or ""),
                                       name=ctx.payload.get("adapter_name"),
                                       local_path=ctx.payload.get("adapter_local_path"),
                                       activate=bool(ctx.payload.get("activate", True)))
    worker._models_changed()
    ctx.emit(Event.RESULT, result)


def _cmd_lora_set(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime import lora_manager

    spec = worker.spec(ctx.payload, "text-generation")
    loaded = worker.models.ensure(spec, on_status=lambda msg: ctx.status("load", msg))
    result = lora_manager.set_adapter(loaded, ctx.payload.get("adapter_name"))
    worker._models_changed()
    ctx.emit(Event.RESULT, result)


def _cmd_lora_list(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime import lora_manager

    spec = worker.spec(ctx.payload, "text-generation")
    loaded = worker.models.get(spec.key(worker.models.resolve_device(spec)))
    ctx.emit(Event.RESULT, lora_manager.list_adapters(loaded) if loaded else {"adapters": [], "active_adapter": None})


def _cmd_benchmark(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime.sequential_queue import run_benchmark

    summary = run_benchmark(worker.models, ctx.payload, stop_event=ctx.stop_event, emit=ctx.emit)
    ctx.emit(Event.GENERATION_COMPLETE, summary)


def _cmd_eval(worker: Worker, ctx: JobContext) -> None:
    from noelle.runtime.evaluation_runner import run_evaluation

    summary = run_evaluation(worker.models, ctx.payload, stop_event=ctx.stop_event, emit=ctx.emit)
    ctx.emit(Event.GENERATION_COMPLETE, summary)


_HANDLERS: dict[Command, Callable[[Worker, JobContext], None]] = {
    Command.LOAD_MODEL: _cmd_load,
    Command.UNLOAD_MODEL: _cmd_unload,
    Command.GENERATE_STREAM: _cmd_generate,
    Command.VISION_GENERATE: _cmd_vision,
    Command.DETECT_OBJECTS: _cmd_vision_pipeline,
    Command.CLASSIFY_IMAGE: _cmd_vision_pipeline,
    Command.TRANSCRIBE: _cmd_transcribe,
    Command.SYNTHESIZE_SPEECH: _cmd_tts,
    Command.VOICE_TURN: _cmd_voice_turn,
    Command.GENERATE_IMAGE: _cmd_image,
    Command.EMBED: _cmd_embed,
    Command.RAG_INGEST: _cmd_rag_ingest,
    Command.RAG_QUERY: _cmd_rag_query,
    Command.RAG_DELETE_COLLECTION: _cmd_rag_delete,
    Command.RAG_DELETE_DOCUMENT: _cmd_rag_delete_document,
    Command.WEB_SEARCH: _cmd_web_search,
    Command.RUN_TOOL: _cmd_run_tool,
    Command.QUANTIZE: _cmd_quantize,
    Command.LORA_LOAD: _cmd_lora_load,
    Command.LORA_SET_ADAPTER: _cmd_lora_set,
    Command.LORA_LIST: _cmd_lora_list,
    Command.RUN_BENCHMARK: _cmd_benchmark,
    Command.RUN_EVAL: _cmd_eval,
}


# ============================================================================
# entry point
# ============================================================================


def configure_logging(name: str) -> None:
    """Child-process logging: a focused rotating file plus stderr for the supervisor."""
    from noelle import logging_setup

    if name == "worker":
        logging_setup.configure_worker_logging()
    elif name == "server":
        logging_setup.configure_server_logging()
    else:
        logging_setup.configure_process_logging(name, console=True)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--parent-pid", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--memory-budget-gb", type=float, default=None)
    parser.add_argument("--headroom", type=float, default=0.15)
    parser.add_argument("--no-keep-loaded", action="store_true")
    parser.add_argument("--no-discovery", action="store_true",
                        help="do not publish runtime/worker.json (transient helper workers)")
    parser.add_argument("--max-queue", type=int, default=DEFAULT_MAX_QUEUE,
                        help="queued requests before new ones are refused with BUSY (0 = unbounded)")
    parser.add_argument("--max-loaded-models", type=int, default=0,
                        help="models kept resident at once; the least recently used is unloaded (0 = unlimited)")
    parser.add_argument("--slow-job-s", type=float, default=DEFAULT_SLOW_JOB_S,
                        help="log a warning when one job runs longer than this many seconds (0 = off)")


_CRASH_LOG: IO[str] | None = None  # kept open for faulthandler for the life of the process


def install_crash_handlers() -> None:
    """Leave a trace for every way the worker can die.

    Uncaught exceptions (main thread and other threads) are logged at CRITICAL; native crashes
    (segfaults in torch/MLX/llama.cpp, aborts) are written by :mod:`faulthandler` to
    ``logs/worker-crash.log``, which survives the process.
    """
    global _CRASH_LOG
    from noelle.runtime.errors import redact_secrets

    def _log_uncaught(kind: str, exc_type: type[BaseException], exc: BaseException | None, tb: Any) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        log.critical("uncaught exception in %s:\n%s", kind, redact_secrets(text))

    previous_excepthook = sys.excepthook

    def excepthook(exc_type: type[BaseException], exc: BaseException, tb: Any) -> None:
        if not issubclass(exc_type, KeyboardInterrupt):
            _log_uncaught("the main thread", exc_type, exc, tb)
        previous_excepthook(exc_type, exc, tb)

    def thread_excepthook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        name = args.thread.name if args.thread is not None else "a thread"
        _log_uncaught(f"thread {name}", args.exc_type, args.exc_value, args.exc_traceback)

    sys.excepthook = excepthook
    threading.excepthook = thread_excepthook
    try:
        crash_path = paths.logs_dir() / "worker-crash.log"
        crash_path.parent.mkdir(parents=True, exist_ok=True)
        if _CRASH_LOG is None:
            _CRASH_LOG = open(crash_path, "a", encoding="utf-8")  # noqa: SIM115 - must outlive this function
        _CRASH_LOG.write(f"--- worker pid {os.getpid()} started {time.strftime('%Y-%m-%d %H:%M:%S')} "
                         f"(Noelle {__version__})\n")
        _CRASH_LOG.flush()
        faulthandler.enable(file=_CRASH_LOG, all_threads=True)
    except (OSError, ValueError, RuntimeError):
        log.warning("could not enable the native crash log", exc_info=True)


def main(args: argparse.Namespace) -> int:
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("The worker only binds to the loopback interface.", file=sys.stderr)
        return 2
    paths.ensure_dirs()
    configure_logging("worker")
    install_crash_handlers()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        from noelle.runtime import children

        swept = children.sweep_orphans()
        if swept:
            log.warning("stopped %d orphaned child process(es) left by a previous worker: %s", len(swept), swept)
    except Exception:  # noqa: BLE001 - a failed sweep must not stop the worker from starting
        log.warning("sweeping orphaned child processes failed", exc_info=True)
    worker = Worker(host=args.host, port=args.port, auth_token=os.environ.get(AUTH_ENV) or None, device=args.device,
                    memory_budget_gb=args.memory_budget_gb, headroom=args.headroom,
                    keep_loaded=not args.no_keep_loaded, parent_pid=args.parent_pid,
                    publish_discovery=not getattr(args, "no_discovery", False),
                    max_queue=getattr(args, "max_queue", DEFAULT_MAX_QUEUE),
                    max_loaded_models=getattr(args, "max_loaded_models", 0) or 0,
                    slow_job_s=getattr(args, "slow_job_s", DEFAULT_SLOW_JOB_S))

    def _terminate(signum: int, _frame: Any) -> None:
        # Only flip the flag: the handler runs on the I/O thread between bytecodes, possibly while it holds
        # the jobs lock. The serve loop notices within 200 ms and _shutdown cancels every job.
        worker.running = False

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)
    return worker.serve()
