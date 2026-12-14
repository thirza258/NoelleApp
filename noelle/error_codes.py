"""Unified ``NOELLE-<AREA>-<NNN>`` error classification.

Noelle has several error vocabularies that grew per subsystem: the worker wire codes
(:class:`noelle.runtime.protocol.ErrorCode`), the cloud provider kinds
(:mod:`noelle.providers.cloud_common`), workflow ``ERROR_*`` constants and download
job codes. Those codes stay exactly as they are on the wire: the API server's HTTP
mapping and the UI hints switch on them.

This module adds one stable, user-quotable classification on top of them. Every error
payload can carry an extra ``noelle_code`` field (see :func:`annotate`), every log line
about a failure can include it, and bug reports can name it::

    NOELLE-UI-001       UI failure
    NOELLE-IPC-001      Communication failure
    NOELLE-RUNTIME-001  Runtime initialization failure
    NOELLE-MODEL-001    Model loading failure
    NOELLE-GPU-001      GPU / memory resource failure
    NOELLE-PROVIDER-001 External provider failure
    NOELLE-STORAGE-001  Storage failure
    NOELLE-TASK-001     Task execution failure

The full table is :data:`CODES`; ``docs/STABILITY.md`` lists it for users. Codes are
append-only: never renumber or reuse one, because they appear in old logs and reports.

Pure Python on purpose: the worker, the API server, the CLI and the desktop shell all
import it.
"""

from __future__ import annotations

import errno
from dataclasses import dataclass
from typing import Any, Mapping

AREAS = ("UI", "IPC", "RUNTIME", "MODEL", "GPU", "PROVIDER", "STORAGE", "TASK")


@dataclass(frozen=True)
class NoelleCode:
    code: str  # "NOELLE-IPC-001"
    area: str  # one of AREAS
    title: str
    recoverable: bool
    hint: str

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "area": self.area, "title": self.title,
                "recoverable": self.recoverable, "hint": self.hint}

    def localized_title(self) -> str:
        """``title`` for display: translated in the desktop app, unchanged elsewhere."""
        texts = _localized_texts().get(self.code)
        return texts[0] if texts else self.title

    def localized_hint(self) -> str:
        """``hint`` for display: translated in the desktop app, unchanged elsewhere."""
        texts = _localized_texts().get(self.code)
        return texts[1] if texts else self.hint


def _c(code: str, title: str, recoverable: bool, hint: str) -> NoelleCode:
    area = code.split("-")[1]
    return NoelleCode(code, area, title, recoverable, hint)


CODES: dict[str, NoelleCode] = {c.code: c for c in (
    # ----------------------------------------------------------------- desktop UI
    _c("NOELLE-UI-001", "UI failure", True,
       "An unexpected error occurred in the desktop window. The error was logged; export a diagnostics "
       "report if it repeats."),
    _c("NOELLE-UI-002", "UI not responding", True,
       "The window stopped processing events for a while. Background work continues; this is logged for "
       "investigation."),
    # ----------------------------------------------------------------- IPC
    _c("NOELLE-IPC-001", "Communication failure", True,
       "Noelle lost its connection to the model runtime. It reconnects or restarts the runtime automatically."),
    _c("NOELLE-IPC-002", "Request timed out", True,
       "The runtime did not answer in time. The request was stopped; try again or use a smaller model."),
    _c("NOELLE-IPC-003", "Protocol version mismatch", False,
       "The runtime environment was built for a different Noelle version. Update or recreate it in Settings."),
    _c("NOELLE-IPC-004", "Invalid request or message", False,
       "A malformed request or reply was rejected. This is a bug; please export a diagnostics report."),
    _c("NOELLE-IPC-005", "Runtime busy", True,
       "Too many requests are queued in the runtime. Wait for running jobs to finish, then try again."),
    _c("NOELLE-IPC-006", "Duplicate request", False,
       "The same request was submitted twice; the second copy was refused."),
    _c("NOELLE-IPC-007", "Unauthorized connection", False,
       "A process without the session token tried to use the runtime. The request was refused."),
    # ----------------------------------------------------------------- runtime / worker
    _c("NOELLE-RUNTIME-001", "Runtime initialization failure", False,
       "The model runtime could not start. Check the runtime Python and installed extras in Settings."),
    _c("NOELLE-RUNTIME-002", "Runtime crashed", True,
       "The model runtime stopped unexpectedly. Noelle restarts it; try a smaller or 4-bit model if it repeats."),
    _c("NOELLE-RUNTIME-003", "Runtime not responding", True,
       "The model runtime stopped sending heartbeats. Noelle restarts it automatically."),
    _c("NOELLE-RUNTIME-004", "Runtime restart limit reached", False,
       "The runtime crashed repeatedly, so automatic restarts were paused. Restart it manually from the status "
       "bar after checking the runtime log."),
    _c("NOELLE-RUNTIME-005", "Runtime dependency missing", False,
       "A Python package the request needs is not installed in the runtime environment."),
    _c("NOELLE-RUNTIME-006", "Unsupported by this runtime", False,
       "This model or task is not supported by the installed runtime. Choose another model or update the runtime."),
    _c("NOELLE-RUNTIME-007", "Internal runtime error", True,
       "The runtime hit an unexpected error. The details are in worker.log."),
    _c("NOELLE-RUNTIME-008", "Runtime start timed out", True,
       "The runtime did not become ready in time. Noelle stopped it; check worker.log for the cause."),
    # ----------------------------------------------------------------- models
    _c("NOELLE-MODEL-001", "Model loading failure", False,
       "The model could not be loaded. Check the model files, its precision and the runtime log."),
    _c("NOELLE-MODEL-002", "Model not found", False,
       "The model is not downloaded or not loaded. Download it from Discover or pick another model."),
    _c("NOELLE-MODEL-003", "Remote code blocked", False,
       "This model needs custom code from its repository. Trust the repository in Settings only if you trust "
       "its publisher."),
    _c("NOELLE-MODEL-004", "Model access denied", False,
       "The model is gated. Accept its licence on Hugging Face and sign in with a token that has access."),
    _c("NOELLE-MODEL-005", "Model files incomplete", True,
       "Some model files are missing or damaged. Resume or repeat the download from Storage."),
    # ----------------------------------------------------------------- GPU / memory
    _c("NOELLE-GPU-001", "Out of memory", True,
       "The accelerator or system ran out of memory. Unload other models, reduce the context, or use a "
       "quantized model."),
    _c("NOELLE-GPU-002", "Model will not fit", True,
       "The memory estimate says this request cannot fit. Unload models or choose a smaller precision."),
    # ----------------------------------------------------------------- providers
    _c("NOELLE-PROVIDER-001", "External provider failure", True,
       "The cloud provider returned an error. Try again later or choose another provider."),
    _c("NOELLE-PROVIDER-002", "Provider authentication failure", False,
       "The API key is missing, invalid or lacks access. Update it in Settings › Providers."),
    _c("NOELLE-PROVIDER-003", "Provider rate limit", True,
       "The provider is rate limiting requests. Noelle retried; wait a moment before trying again."),
    _c("NOELLE-PROVIDER-004", "Provider quota exceeded", False,
       "The provider account reached its quota or billing limit."),
    _c("NOELLE-PROVIDER-005", "Provider unreachable", True,
       "Noelle could not reach the provider (network error or timeout). Check the internet connection."),
    _c("NOELLE-PROVIDER-006", "Provider temporarily disabled", True,
       "The provider failed repeatedly, so Noelle paused requests to it for a short cool-down."),
    _c("NOELLE-PROVIDER-007", "Cloud use not permitted", False,
       "Local-only mode is on or consent was declined, so nothing was sent to the cloud."),
    _c("NOELLE-PROVIDER-008", "Provider model unavailable", False,
       "The provider does not offer this model to your API key. Choose another model."),
    _c("NOELLE-PROVIDER-009", "Request rejected by provider", False,
       "The provider rejected the request (too large or invalid). Shorten the input or change parameters."),
    # ----------------------------------------------------------------- storage
    _c("NOELLE-STORAGE-001", "Storage failure", True,
       "Noelle could not read or write its data. Check folder permissions and free disk space."),
    _c("NOELLE-STORAGE-002", "Disk full", True,
       "There is not enough free disk space. Free space or move the model cache in Settings › Storage."),
    _c("NOELLE-STORAGE-003", "Damaged data recovered", True,
       "A damaged file or database was set aside and replaced. A copy is kept in the backups folder."),
    _c("NOELLE-STORAGE-004", "Data from a newer Noelle", False,
       "This data was written by a newer Noelle version. Update Noelle to use it; it was not modified."),
    # ----------------------------------------------------------------- tasks
    _c("NOELLE-TASK-001", "Task execution failure", True,
       "The operation failed. The message above explains why; details are in the logs."),
    _c("NOELLE-TASK-002", "Task interrupted", True,
       "The operation was still running when Noelle closed or crashed. Start it again."),
    _c("NOELLE-TASK-003", "Task timed out", True,
       "The operation took longer than its time limit and was stopped."),
    _c("NOELLE-TASK-004", "Task cancelled", True, "The operation was cancelled."),
    _c("NOELLE-TASK-005", "Duplicate task refused", True,
       "The same operation is already running. Wait for it to finish or cancel it first."),
)}

DEFAULT = "NOELLE-TASK-001"


def _localized_texts() -> dict[str, tuple[str, str]]:
    """``code -> (title, hint)`` in the UI language (English in the worker, API server and CLI).

    Literal ``tr()`` keys so the catalog check sees every one; :data:`CODES` itself stays English.
    """
    from noelle.app.i18n import tr

    return {
        "NOELLE-UI-001": (
            tr("error_codes.NOELLE-UI-001.title", "UI failure"),
            tr("error_codes.NOELLE-UI-001.hint",
               "An unexpected error occurred in the desktop window. The error was logged; export a diagnostics "
               "report if it repeats."),
        ),
        "NOELLE-UI-002": (
            tr("error_codes.NOELLE-UI-002.title", "UI not responding"),
            tr("error_codes.NOELLE-UI-002.hint",
               "The window stopped processing events for a while. Background work continues; this is logged for "
               "investigation."),
        ),
        "NOELLE-IPC-001": (
            tr("error_codes.NOELLE-IPC-001.title", "Communication failure"),
            tr("error_codes.NOELLE-IPC-001.hint",
               "Noelle lost its connection to the model runtime. It reconnects or restarts the runtime "
               "automatically."),
        ),
        "NOELLE-IPC-002": (
            tr("error_codes.NOELLE-IPC-002.title", "Request timed out"),
            tr("error_codes.NOELLE-IPC-002.hint",
               "The runtime did not answer in time. The request was stopped; try again or use a smaller model."),
        ),
        "NOELLE-IPC-003": (
            tr("error_codes.NOELLE-IPC-003.title", "Protocol version mismatch"),
            tr("error_codes.NOELLE-IPC-003.hint",
               "The runtime environment was built for a different Noelle version. Update or recreate it in Settings."),
        ),
        "NOELLE-IPC-004": (
            tr("error_codes.NOELLE-IPC-004.title", "Invalid request or message"),
            tr("error_codes.NOELLE-IPC-004.hint",
               "A malformed request or reply was rejected. This is a bug; please export a diagnostics report."),
        ),
        "NOELLE-IPC-005": (
            tr("error_codes.NOELLE-IPC-005.title", "Runtime busy"),
            tr("error_codes.NOELLE-IPC-005.hint",
               "Too many requests are queued in the runtime. Wait for running jobs to finish, then try again."),
        ),
        "NOELLE-IPC-006": (
            tr("error_codes.NOELLE-IPC-006.title", "Duplicate request"),
            tr("error_codes.NOELLE-IPC-006.hint",
               "The same request was submitted twice; the second copy was refused."),
        ),
        "NOELLE-IPC-007": (
            tr("error_codes.NOELLE-IPC-007.title", "Unauthorized connection"),
            tr("error_codes.NOELLE-IPC-007.hint",
               "A process without the session token tried to use the runtime. The request was refused."),
        ),
        "NOELLE-RUNTIME-001": (
            tr("error_codes.NOELLE-RUNTIME-001.title", "Runtime initialization failure"),
            tr("error_codes.NOELLE-RUNTIME-001.hint",
               "The model runtime could not start. Check the runtime Python and installed extras in Settings."),
        ),
        "NOELLE-RUNTIME-002": (
            tr("error_codes.NOELLE-RUNTIME-002.title", "Runtime crashed"),
            tr("error_codes.NOELLE-RUNTIME-002.hint",
               "The model runtime stopped unexpectedly. Noelle restarts it; try a smaller or 4-bit model if it "
               "repeats."),
        ),
        "NOELLE-RUNTIME-003": (
            tr("error_codes.NOELLE-RUNTIME-003.title", "Runtime not responding"),
            tr("error_codes.NOELLE-RUNTIME-003.hint",
               "The model runtime stopped sending heartbeats. Noelle restarts it automatically."),
        ),
        "NOELLE-RUNTIME-004": (
            tr("error_codes.NOELLE-RUNTIME-004.title", "Runtime restart limit reached"),
            tr("error_codes.NOELLE-RUNTIME-004.hint",
               "The runtime crashed repeatedly, so automatic restarts were paused. Restart it manually from the "
               "status bar after checking the runtime log."),
        ),
        "NOELLE-RUNTIME-005": (
            tr("error_codes.NOELLE-RUNTIME-005.title", "Runtime dependency missing"),
            tr("error_codes.NOELLE-RUNTIME-005.hint",
               "A Python package the request needs is not installed in the runtime environment."),
        ),
        "NOELLE-RUNTIME-006": (
            tr("error_codes.NOELLE-RUNTIME-006.title", "Unsupported by this runtime"),
            tr("error_codes.NOELLE-RUNTIME-006.hint",
               "This model or task is not supported by the installed runtime. Choose another model or update the "
               "runtime."),
        ),
        "NOELLE-RUNTIME-007": (
            tr("error_codes.NOELLE-RUNTIME-007.title", "Internal runtime error"),
            tr("error_codes.NOELLE-RUNTIME-007.hint",
               "The runtime hit an unexpected error. The details are in worker.log."),
        ),
        "NOELLE-RUNTIME-008": (
            tr("error_codes.NOELLE-RUNTIME-008.title", "Runtime start timed out"),
            tr("error_codes.NOELLE-RUNTIME-008.hint",
               "The runtime did not become ready in time. Noelle stopped it; check worker.log for the cause."),
        ),
        "NOELLE-MODEL-001": (
            tr("error_codes.NOELLE-MODEL-001.title", "Model loading failure"),
            tr("error_codes.NOELLE-MODEL-001.hint",
               "The model could not be loaded. Check the model files, its precision and the runtime log."),
        ),
        "NOELLE-MODEL-002": (
            tr("error_codes.NOELLE-MODEL-002.title", "Model not found"),
            tr("error_codes.NOELLE-MODEL-002.hint",
               "The model is not downloaded or not loaded. Download it from Discover or pick another model."),
        ),
        "NOELLE-MODEL-003": (
            tr("error_codes.NOELLE-MODEL-003.title", "Remote code blocked"),
            tr("error_codes.NOELLE-MODEL-003.hint",
               "This model needs custom code from its repository. Trust the repository in Settings only if you "
               "trust its publisher."),
        ),
        "NOELLE-MODEL-004": (
            tr("error_codes.NOELLE-MODEL-004.title", "Model access denied"),
            tr("error_codes.NOELLE-MODEL-004.hint",
               "The model is gated. Accept its licence on Hugging Face and sign in with a token that has access."),
        ),
        "NOELLE-MODEL-005": (
            tr("error_codes.NOELLE-MODEL-005.title", "Model files incomplete"),
            tr("error_codes.NOELLE-MODEL-005.hint",
               "Some model files are missing or damaged. Resume or repeat the download from Storage."),
        ),
        "NOELLE-GPU-001": (
            tr("error_codes.NOELLE-GPU-001.title", "Out of memory"),
            tr("error_codes.NOELLE-GPU-001.hint",
               "The accelerator or system ran out of memory. Unload other models, reduce the context, or use a "
               "quantized model."),
        ),
        "NOELLE-GPU-002": (
            tr("error_codes.NOELLE-GPU-002.title", "Model will not fit"),
            tr("error_codes.NOELLE-GPU-002.hint",
               "The memory estimate says this request cannot fit. Unload models or choose a smaller precision."),
        ),
        "NOELLE-PROVIDER-001": (
            tr("error_codes.NOELLE-PROVIDER-001.title", "External provider failure"),
            tr("error_codes.NOELLE-PROVIDER-001.hint",
               "The cloud provider returned an error. Try again later or choose another provider."),
        ),
        "NOELLE-PROVIDER-002": (
            tr("error_codes.NOELLE-PROVIDER-002.title", "Provider authentication failure"),
            tr("error_codes.NOELLE-PROVIDER-002.hint",
               "The API key is missing, invalid or lacks access. Update it in Settings › Providers."),
        ),
        "NOELLE-PROVIDER-003": (
            tr("error_codes.NOELLE-PROVIDER-003.title", "Provider rate limit"),
            tr("error_codes.NOELLE-PROVIDER-003.hint",
               "The provider is rate limiting requests. Noelle retried; wait a moment before trying again."),
        ),
        "NOELLE-PROVIDER-004": (
            tr("error_codes.NOELLE-PROVIDER-004.title", "Provider quota exceeded"),
            tr("error_codes.NOELLE-PROVIDER-004.hint", "The provider account reached its quota or billing limit."),
        ),
        "NOELLE-PROVIDER-005": (
            tr("error_codes.NOELLE-PROVIDER-005.title", "Provider unreachable"),
            tr("error_codes.NOELLE-PROVIDER-005.hint",
               "Noelle could not reach the provider (network error or timeout). Check the internet connection."),
        ),
        "NOELLE-PROVIDER-006": (
            tr("error_codes.NOELLE-PROVIDER-006.title", "Provider temporarily disabled"),
            tr("error_codes.NOELLE-PROVIDER-006.hint",
               "The provider failed repeatedly, so Noelle paused requests to it for a short cool-down."),
        ),
        "NOELLE-PROVIDER-007": (
            tr("error_codes.NOELLE-PROVIDER-007.title", "Cloud use not permitted"),
            tr("error_codes.NOELLE-PROVIDER-007.hint",
               "Local-only mode is on or consent was declined, so nothing was sent to the cloud."),
        ),
        "NOELLE-PROVIDER-008": (
            tr("error_codes.NOELLE-PROVIDER-008.title", "Provider model unavailable"),
            tr("error_codes.NOELLE-PROVIDER-008.hint",
               "The provider does not offer this model to your API key. Choose another model."),
        ),
        "NOELLE-PROVIDER-009": (
            tr("error_codes.NOELLE-PROVIDER-009.title", "Request rejected by provider"),
            tr("error_codes.NOELLE-PROVIDER-009.hint",
               "The provider rejected the request (too large or invalid). Shorten the input or change parameters."),
        ),
        "NOELLE-STORAGE-001": (
            tr("error_codes.NOELLE-STORAGE-001.title", "Storage failure"),
            tr("error_codes.NOELLE-STORAGE-001.hint",
               "Noelle could not read or write its data. Check folder permissions and free disk space."),
        ),
        "NOELLE-STORAGE-002": (
            tr("error_codes.NOELLE-STORAGE-002.title", "Disk full"),
            tr("error_codes.NOELLE-STORAGE-002.hint",
               "There is not enough free disk space. Free space or move the model cache in Settings › Storage."),
        ),
        "NOELLE-STORAGE-003": (
            tr("error_codes.NOELLE-STORAGE-003.title", "Damaged data recovered"),
            tr("error_codes.NOELLE-STORAGE-003.hint",
               "A damaged file or database was set aside and replaced. A copy is kept in the backups folder."),
        ),
        "NOELLE-STORAGE-004": (
            tr("error_codes.NOELLE-STORAGE-004.title", "Data from a newer Noelle"),
            tr("error_codes.NOELLE-STORAGE-004.hint",
               "This data was written by a newer Noelle version. Update Noelle to use it; it was not modified."),
        ),
        "NOELLE-TASK-001": (
            tr("error_codes.NOELLE-TASK-001.title", "Task execution failure"),
            tr("error_codes.NOELLE-TASK-001.hint",
               "The operation failed. The message above explains why; details are in the logs."),
        ),
        "NOELLE-TASK-002": (
            tr("error_codes.NOELLE-TASK-002.title", "Task interrupted"),
            tr("error_codes.NOELLE-TASK-002.hint",
               "The operation was still running when Noelle closed or crashed. Start it again."),
        ),
        "NOELLE-TASK-003": (
            tr("error_codes.NOELLE-TASK-003.title", "Task timed out"),
            tr("error_codes.NOELLE-TASK-003.hint", "The operation took longer than its time limit and was stopped."),
        ),
        "NOELLE-TASK-004": (
            tr("error_codes.NOELLE-TASK-004.title", "Task cancelled"),
            tr("error_codes.NOELLE-TASK-004.hint", "The operation was cancelled."),
        ),
        "NOELLE-TASK-005": (
            tr("error_codes.NOELLE-TASK-005.title", "Duplicate task refused"),
            tr("error_codes.NOELLE-TASK-005.hint",
               "The same operation is already running. Wait for it to finish or cancel it first."),
        ),
    }


# Worker wire codes (noelle.runtime.protocol.ErrorCode), including codes added for stability work.
_WORKER: Mapping[str, str] = {
    "OOM": "NOELLE-GPU-001",
    "PREFLIGHT_REJECTED": "NOELLE-GPU-002",
    "MODEL_NOT_FOUND": "NOELLE-MODEL-002",
    "LOAD_FAILED": "NOELLE-MODEL-001",
    "MODEL_INCOMPLETE": "NOELLE-MODEL-005",
    "BAD_REQUEST": "NOELLE-IPC-004",
    "CANCELLED": "NOELLE-TASK-004",
    "UNSUPPORTED": "NOELLE-RUNTIME-006",
    "UNSUPPORTED_LIBRARY": "NOELLE-RUNTIME-006",
    "NEEDS_NEWER_RUNTIME": "NOELLE-RUNTIME-006",
    "DEPENDENCY_MISSING": "NOELLE-RUNTIME-005",
    "REMOTE_CODE_BLOCKED": "NOELLE-MODEL-003",
    "GATED": "NOELLE-MODEL-004",
    "UNAUTHORIZED": "NOELLE-IPC-007",
    "INTERNAL": "NOELLE-RUNTIME-007",
    "WORKER_CRASHED": "NOELLE-RUNTIME-002",
    "WORKER_UNRESPONSIVE": "NOELLE-RUNTIME-003",
    "WORKER_INIT_FAILED": "NOELLE-RUNTIME-001",
    "WORKER_START_TIMEOUT": "NOELLE-RUNTIME-008",
    "RESTART_LIMIT": "NOELLE-RUNTIME-004",
    "IPC_ERROR": "NOELLE-IPC-001",
    "TIMEOUT": "NOELLE-IPC-002",
    "PROTOCOL_MISMATCH": "NOELLE-IPC-003",
    "BUSY": "NOELLE-IPC-005",
    "DUPLICATE_REQUEST": "NOELLE-IPC-006",
    "DISK_FULL": "NOELLE-STORAGE-002",
    "STORAGE_ERROR": "NOELLE-STORAGE-001",
}

# Provider codes (noelle.providers.*). Some names collide with worker codes but mean
# something else (UNAUTHORIZED = the cloud API key), so callers pass ``source="provider"``.
_PROVIDER: Mapping[str, str] = {
    "UNAUTHORIZED": "NOELLE-PROVIDER-002",
    "FORBIDDEN": "NOELLE-PROVIDER-002",
    "MISSING_API_KEY": "NOELLE-PROVIDER-002",
    "RATE_LIMITED": "NOELLE-PROVIDER-003",
    "QUOTA_EXCEEDED": "NOELLE-PROVIDER-004",
    "MODEL_NOT_FOUND": "NOELLE-PROVIDER-008",
    "MODEL_REQUIRED": "NOELLE-PROVIDER-009",
    "OVERLOADED": "NOELLE-PROVIDER-001",
    "CLOUD_ERROR": "NOELLE-PROVIDER-001",
    "REFUSED": "NOELLE-PROVIDER-001",
    "MAX_TOKENS_REACHED": "NOELLE-PROVIDER-001",
    "REQUEST_TOO_LARGE": "NOELLE-PROVIDER-009",
    "BAD_REQUEST": "NOELLE-PROVIDER-009",
    "TOOL_INVALID": "NOELLE-PROVIDER-009",
    "MISSING_IMAGE": "NOELLE-PROVIDER-009",
    "MISSING_AUDIO": "NOELLE-PROVIDER-009",
    "TIMEOUT": "NOELLE-PROVIDER-005",
    "NETWORK_ERROR": "NOELLE-PROVIDER-005",
    "OLLAMA_NOT_RUNNING": "NOELLE-PROVIDER-005",
    "OLLAMA_URL_NOT_ALLOWED": "NOELLE-PROVIDER-007",
    "CIRCUIT_OPEN": "NOELLE-PROVIDER-006",
    "NO_CLOUD_PROVIDER": "NOELLE-PROVIDER-002",
    "LOCAL_ONLY": "NOELLE-PROVIDER-007",
    "CONSENT_DENIED": "NOELLE-PROVIDER-007",
    "WORKER_CRASHED": "NOELLE-RUNTIME-002",
    "WORKER_NOT_READY": "NOELLE-RUNTIME-003",
    "WORKER_UNAVAILABLE": "NOELLE-RUNTIME-003",
    "UNSUPPORTED_TASK": "NOELLE-RUNTIME-006",
    "RUNTIME_ERROR": "NOELLE-TASK-001",
    "CANCELLED": "NOELLE-TASK-004",
}

# Workflow runner, download jobs, voice and other UI-level codes.
_OTHER: Mapping[str, str] = {
    "INVALID_GRAPH": "NOELLE-TASK-001",
    "NODE_FAILED": "NOELLE-TASK-001",
    "LOCAL_ONLY_NODE": "NOELLE-PROVIDER-007",
    "INCOMPATIBLE_PROVIDER": "NOELLE-TASK-001",
    "VOICE_MODELS_MISSING": "NOELLE-MODEL-002",
    "INTERRUPTED": "NOELLE-TASK-002",
    "TASK_TIMEOUT": "NOELLE-TASK-003",
    "DUPLICATE_TASK": "NOELLE-TASK-005",
    "CORRUPT_RECOVERED": "NOELLE-STORAGE-003",
    "SCHEMA_TOO_NEW": "NOELLE-STORAGE-004",
    "UI_ERROR": "NOELLE-UI-001",
    "UI_STALL": "NOELLE-UI-002",
}

_SOURCES: Mapping[str, tuple[Mapping[str, str], ...]] = {
    "worker": (_WORKER, _OTHER, _PROVIDER),
    "provider": (_PROVIDER, _WORKER, _OTHER),
    "workflow": (_OTHER, _PROVIDER, _WORKER),
    "download": (_WORKER, _OTHER, _PROVIDER),
}


def lookup(code: str) -> NoelleCode:
    """The entry for a ``NOELLE-*`` code (the generic task failure for unknown codes)."""
    return CODES.get(code) or CODES[DEFAULT]


def classify(code: Any, *, source: str = "worker", default: str = DEFAULT) -> NoelleCode:
    """Map a subsystem error code (or an existing ``NOELLE-*`` code) to its classification.

    ``source`` picks which vocabulary wins when a name exists in several
    (``"worker"``, ``"provider"``, ``"workflow"`` or ``"download"``).
    """
    text = str(code or "").strip()
    if text in CODES:
        return CODES[text]
    for table in _SOURCES.get(source, _SOURCES["worker"]):
        mapped = table.get(text.upper())
        if mapped:
            return CODES[mapped]
    return CODES.get(default) or CODES[DEFAULT]


def classify_exception(exc: BaseException, *, source: str = "worker") -> NoelleCode:
    """Best classification for a raised exception (structured codes first, then the type)."""
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code:
        return classify(code, source=source)
    if isinstance(exc, MemoryError):
        return CODES["NOELLE-GPU-001"]
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
        return CODES["NOELLE-STORAGE-002"]
    if isinstance(exc, TimeoutError):
        return CODES["NOELLE-TASK-003"]
    module = type(exc).__module__ or ""
    if module.startswith(("httpx", "httpcore", "requests", "urllib3")) or isinstance(exc, ConnectionError):
        return CODES["NOELLE-PROVIDER-005"]
    if module.startswith("sqlite3") or isinstance(exc, (PermissionError, IsADirectoryError, FileNotFoundError)):
        return CODES["NOELLE-STORAGE-001"]
    if module.startswith("zmq"):
        return CODES["NOELLE-IPC-001"]
    text = str(exc).lower()
    if "out of memory" in text or "insufficient memory" in text:
        return CODES["NOELLE-GPU-001"]
    return CODES[DEFAULT]


def annotate(payload: dict[str, Any] | None, *, source: str = "worker") -> dict[str, Any]:
    """Add ``noelle_code`` to an error payload in place (kept when already present) and return it."""
    if payload is None:
        payload = {}
    if not payload.get("noelle_code"):
        payload["noelle_code"] = classify(payload.get("code"), source=source).code
    return payload


def describe(payload: Mapping[str, Any] | None, *, source: str = "worker") -> str:
    """``"NOELLE-IPC-002: <message>"`` for logs and error dialogs."""
    payload = payload or {}
    code = str(payload.get("noelle_code") or classify(payload.get("code"), source=source).code)
    message = str(payload.get("message") or lookup(code).title)
    return f"{code}: {message}"
