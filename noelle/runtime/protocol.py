"""Wire contract between the desktop shell, the API server and the worker.

Transport: ZeroMQ over loopback TCP. Clients use a DEALER socket, the worker a
ROUTER socket. Every frame is one UTF-8 JSON object.

Request (client -> worker)::

    {"v": 1, "id": "<uuid>", "cmd": "GENERATE_STREAM", "auth": "<token>", "payload": {...}}

Event (worker -> client)::

    {"v": 1, "id": "<request id or null>", "event": "TOKEN_STREAM", "payload": {...}}

A request is finished when it receives one of :data:`TERMINAL_EVENTS`.
Clients ignore non-terminal events they do not know, so a newer worker can add
event types (``TOOL_CALL``, ``TOOL_RESULT``) without breaking older consumers.
Events with ``id == null`` are broadcasts (heartbeats, model load/unload
notices) delivered to every client that sent ``HELLO``. A client that has a
request queued or running but never sent ``HELLO`` still gets a small
``HEARTBEAT`` (``{"scope": "job", ...}``) every second, so it can tell a dead or
wedged worker from a slow job.

Versioning: a request without ``v`` is treated as version 1 (older clients).
Any other version mismatch is refused with ``ERROR{code: PROTOCOL_MISMATCH}``
echoing the request id when it can be read; frames are never dropped silently.

This module is pure Python on purpose: the UI imports it.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

PROTOCOL_VERSION = 1
READY_PREFIX = "NOELLE_WORKER_READY"
AUTH_ENV = "NOELLE_WORKER_TOKEN"


class Command(StrEnum):
    HELLO = "HELLO"
    PING = "PING"
    HARDWARE_STATS = "HARDWARE_STATS"
    LIST_LOADED = "LIST_LOADED"
    LOAD_MODEL = "LOAD_MODEL"
    UNLOAD_MODEL = "UNLOAD_MODEL"
    GENERATE_STREAM = "GENERATE_STREAM"
    STOP_GENERATION = "STOP_GENERATION"
    VISION_GENERATE = "VISION_GENERATE"
    DETECT_OBJECTS = "DETECT_OBJECTS"
    CLASSIFY_IMAGE = "CLASSIFY_IMAGE"
    TRANSCRIBE = "TRANSCRIBE"
    SYNTHESIZE_SPEECH = "SYNTHESIZE_SPEECH"
    VOICE_TURN = "VOICE_TURN"  # transcribe -> generate with progressive sentence-level TTS in one GPU-lane job
    GENERATE_IMAGE = "GENERATE_IMAGE"
    EMBED = "EMBED"
    RAG_INGEST = "RAG_INGEST"
    RAG_QUERY = "RAG_QUERY"
    RAG_LIST_COLLECTIONS = "RAG_LIST_COLLECTIONS"
    RAG_DELETE_COLLECTION = "RAG_DELETE_COLLECTION"
    RAG_LIST_DOCUMENTS = "RAG_LIST_DOCUMENTS"
    RAG_DELETE_DOCUMENT = "RAG_DELETE_DOCUMENT"
    WEB_SEARCH = "WEB_SEARCH"
    RUN_TOOL = "RUN_TOOL"  # execute one read-only chat tool
    QUANTIZE_CAPABILITIES = "QUANTIZE_CAPABILITIES"
    QUANTIZE = "QUANTIZE"
    LORA_LOAD = "LORA_LOAD"
    LORA_SET_ADAPTER = "LORA_SET_ADAPTER"
    LORA_LIST = "LORA_LIST"
    RUN_BENCHMARK = "RUN_BENCHMARK"
    RUN_EVAL = "RUN_EVAL"  # Evaluation Lab: dataset cases x models, scored locally
    SHUTDOWN = "SHUTDOWN"


class Event(StrEnum):
    ACK = "ACK"  # request accepted; payload: {"queued": bool, "position": int}
    STATUS = "STATUS"  # human-readable stage, e.g. {"stage": "loading", "message": "..."}
    PROGRESS = "PROGRESS"  # numeric progress, e.g. {"current": 3, "total": 20}
    CONTEXT = "CONTEXT"  # grounding sources, e.g. {"sources": [...]}
    TRANSCRIPT = "TRANSCRIPT"  # voice turn: {"text": "..."}
    # Voice turn, streamed while the answer is still generating; play in "seq" order:
    # {"seq": 0, "text": "...", "audio_path": "...", "sampling_rate": 24000}
    AUDIO_CHUNK = "AUDIO_CHUNK"
    TOKEN_STREAM = "TOKEN_STREAM"  # {"text": "...", "view": optional int}
    # GENERATE_STREAM with "tools": the model asked for a tool (native or parsed from its text);
    # {"id": "...", "name": "...", "arguments": {...}}. Sent before GENERATION_COMPLETE; the client runs the tool.
    TOOL_CALL = "TOOL_CALL"
    # RUN_TOOL with a "tool_call_id": {"id": "...", "name": "...", "ok": bool, "summary": "...", "error": ...};
    # sent before the RESULT that carries the full tool output.
    TOOL_RESULT = "TOOL_RESULT"
    QUEUE_PLAN = "QUEUE_PLAN"  # benchmark scheduling decision
    VIEW_STARTED = "VIEW_STARTED"
    VIEW_COMPLETE = "VIEW_COMPLETE"
    RESULT = "RESULT"  # terminal for non-streaming commands
    GENERATION_COMPLETE = "GENERATION_COMPLETE"  # terminal for streaming commands
    ERROR = "ERROR"  # terminal; {"code": ErrorCode, "message": str, "hint": str|None}
    HEARTBEAT = "HEARTBEAT"  # broadcast; memory + loaded models
    MODELS_CHANGED = "MODELS_CHANGED"  # broadcast after load/unload/eviction


class ErrorCode(StrEnum):
    OOM = "OOM"
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    LOAD_FAILED = "LOAD_FAILED"
    BAD_REQUEST = "BAD_REQUEST"
    CANCELLED = "CANCELLED"
    UNSUPPORTED = "UNSUPPORTED"
    NEEDS_NEWER_RUNTIME = "NEEDS_NEWER_RUNTIME"
    DEPENDENCY_MISSING = "DEPENDENCY_MISSING"
    REMOTE_CODE_BLOCKED = "REMOTE_CODE_BLOCKED"
    GATED = "GATED"
    UNAUTHORIZED = "UNAUTHORIZED"
    INTERNAL = "INTERNAL"
    WORKER_CRASHED = "WORKER_CRASHED"  # synthesized client-side when the process dies
    WORKER_UNRESPONSIVE = "WORKER_UNRESPONSIVE"  # synthesized client-side: no heartbeat within the timeout
    TIMEOUT = "TIMEOUT"  # synthesized client-side
    PROTOCOL_MISMATCH = "PROTOCOL_MISMATCH"  # the frame's "v" is not a version this side speaks
    BUSY = "BUSY"  # the worker's job queue is full; retry later
    DUPLICATE_REQUEST = "DUPLICATE_REQUEST"  # a request with this id is already queued or running
    DISK_FULL = "DISK_FULL"  # not enough free disk space for the operation
    MODEL_INCOMPLETE = "MODEL_INCOMPLETE"  # the model snapshot is missing files (interrupted download)


TERMINAL_EVENTS = frozenset({Event.RESULT, Event.GENERATION_COMPLETE, Event.ERROR})

# Commands answered immediately by the worker's I/O thread. Everything else is
# queued on the single GPU lane, which is what serialises GPU work.
LIGHT_COMMANDS = frozenset(
    {
        Command.HELLO,
        Command.PING,
        Command.HARDWARE_STATS,
        Command.LIST_LOADED,
        Command.STOP_GENERATION,
        Command.RAG_LIST_COLLECTIONS,
        Command.RAG_LIST_DOCUMENTS,
        Command.QUANTIZE_CAPABILITIES,
        Command.SHUTDOWN,
    }
)


class ProtocolError(ValueError):
    """A frame that does not follow the wire contract.

    ``request_id`` is the frame's id when it could be read, so the worker can answer the
    request instead of dropping it; ``code`` is the wire error code to answer with.
    """

    code: ErrorCode = ErrorCode.BAD_REQUEST

    def __init__(self, message: str, *, request_id: str | None = None) -> None:
        super().__init__(message)
        self.request_id = request_id


class ProtocolMismatch(ProtocolError):
    """The frame's protocol version ``v`` is not one this side speaks."""

    code = ErrorCode.PROTOCOL_MISMATCH


def version_compatible(value: Any) -> bool:
    """A frame's ``v``: missing means version 1 (older clients); otherwise it must equal :data:`PROTOCOL_VERSION`."""
    if value is None:
        return True
    return type(value) is int and value == PROTOCOL_VERSION  # bool is an int subclass: True must not pass as 1


def parse_ready_port(line: str) -> int | None:
    """Port from a ``<prefix> ... port=<n>`` handshake line, or None when it is malformed."""
    try:
        fields = dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)
        port = int(fields.get("port", ""))
    except (TypeError, ValueError):
        return None
    return port if 0 < port < 65536 else None


def new_id() -> str:
    return uuid.uuid4().hex


def encode(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=_json_default).encode("utf-8")


def decode(data: bytes) -> dict[str, Any]:
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"invalid frame: {exc}") from exc
    if not isinstance(obj, dict):
        raise ProtocolError("frame must be a JSON object")
    return obj


def make_request(cmd: Command | str, payload: dict[str, Any] | None = None, *, auth: str | None = None,
                 request_id: str | None = None) -> tuple[str, bytes]:
    rid = request_id or new_id()
    frame = {"v": PROTOCOL_VERSION, "id": rid, "cmd": str(cmd), "auth": auth, "payload": payload or {}}
    return rid, encode(frame)


def make_event(request_id: str | None, event: Event | str, payload: dict[str, Any] | None = None) -> bytes:
    return encode({"v": PROTOCOL_VERSION, "id": request_id, "event": str(event), "payload": payload or {}})


def parse_request(data: bytes) -> tuple[str, Command, dict[str, Any], str | None]:
    """``(id, cmd, payload, auth)`` of a request frame; raises :class:`ProtocolError` (with the id when readable)."""
    obj = decode(data)
    raw_id = obj.get("id")
    readable_id = raw_id if isinstance(raw_id, str) and raw_id else None
    if not version_compatible(obj.get("v")):
        raise ProtocolMismatch(f"protocol version {obj.get('v')!r} is not supported (this side speaks "
                               f"{PROTOCOL_VERSION})", request_id=readable_id)
    if readable_id is None:
        raise ProtocolError("request id missing")
    rid = readable_id
    try:
        cmd = Command(obj.get("cmd"))
    except ValueError as exc:
        raise ProtocolError(f"unknown command {obj.get('cmd')!r}", request_id=rid) from exc
    payload = obj.get("payload") or {}
    if not isinstance(payload, dict):
        raise ProtocolError("payload must be an object", request_id=rid)
    auth = obj.get("auth")
    return rid, cmd, payload, auth if isinstance(auth, str) else None


def validate_event(obj: Any) -> dict[str, Any]:
    """Check a decoded worker event (``v``, ``id``, ``event``, ``payload``) and return it.

    Raises :class:`ProtocolMismatch` for an incompatible ``v`` and :class:`ProtocolError` for any
    other malformed field, so a client never dispatches on a half-valid frame.
    """
    if not isinstance(obj, dict):
        raise ProtocolError("event must be a JSON object")
    rid = obj.get("id")
    readable_id = rid if isinstance(rid, str) and rid else None
    if not version_compatible(obj.get("v")):
        raise ProtocolMismatch(f"event protocol version {obj.get('v')!r} is not supported (this side speaks "
                               f"{PROTOCOL_VERSION})", request_id=readable_id)
    if rid is not None and not isinstance(rid, str):
        raise ProtocolError("event id must be a string or null")
    event = obj.get("event")
    if not isinstance(event, str) or not event:
        raise ProtocolError("event name missing", request_id=readable_id)
    if not isinstance(obj.get("payload"), dict):
        raise ProtocolError("event payload must be an object", request_id=readable_id)
    return obj


def error_payload(code: ErrorCode | str, message: str, hint: str | None = None, **extra: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"code": str(code), "message": message, "hint": hint}
    data.update(extra)
    return data


def _bounded_float(value: Any, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):  # NaN/inf from JSON or a buggy client
        return default
    return min(max(number, low), high)


def _bounded_int(value: Any, default: int, low: int, high: int | None = None) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if high is not None:
        number = min(number, high)
    return max(number, low)


@dataclass
class GenerationParams:
    """Sampling parameters shared by the playground, the bench and the API server."""

    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    max_new_tokens: int = 512
    seed: int | None = None
    stop: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> GenerationParams:
        data = data or {}
        params = cls()
        if "temperature" in data and data["temperature"] is not None:
            params.temperature = _bounded_float(data["temperature"], params.temperature, 0.0, 2.0)
        if "top_p" in data and data["top_p"] is not None:
            params.top_p = _bounded_float(data["top_p"], params.top_p, 0.01, 1.0)
        if "top_k" in data and data["top_k"] is not None:
            params.top_k = _bounded_int(data["top_k"], params.top_k, 0)
        if "repetition_penalty" in data and data["repetition_penalty"] is not None:
            params.repetition_penalty = _bounded_float(data["repetition_penalty"], params.repetition_penalty, 0.5, 2.5)
        if "max_new_tokens" in data and data["max_new_tokens"] is not None:
            params.max_new_tokens = _bounded_int(data["max_new_tokens"], params.max_new_tokens, 1)
        if data.get("seed") is not None:
            seed = _bounded_int(data["seed"], -1, -(2**63), 2**63 - 1)
            params.seed = None if seed < 0 else seed
        stop = data.get("stop")
        if isinstance(stop, str):
            params.stop = [stop]
        elif isinstance(stop, list):
            params.stop = [s for s in stop if isinstance(s, str) and s]
        return params

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, StrEnum):
        return str(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "__fspath__"):
        return str(obj)
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")
