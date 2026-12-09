"""Typed runtime failures mapped onto protocol error codes."""

from __future__ import annotations

import re

from noelle.runtime.protocol import ErrorCode

_SECRET_PATTERNS = (
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "hf_****"),
    (re.compile(r"\bsk-(?:or-)?[A-Za-z0-9_-]{20,}\b"), "sk-****"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "AIza****"),  # Google / Gemini API keys
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}"), "Bearer ****"),
)

# Credentials that are not token-shaped are recognised by the *name* they are assigned to:
# ``api_key=...``, ``"password": "..."``, ``x-api-key: ...``, ``Authorization: Basic ...``.
# The key is kept and only the value is masked. Key affixes are bounded ({0,40}) so a long
# run of word characters (a base64 blob, a data URL) cannot make the scan quadratic.
_KEY_WORDS = r"(?:api[_-]?key|access[_-]?token|refresh[_-]?token|secret|passw(?:or)?d|authorization)"
_KEY = rf"(?<![\w.-])[\w.-]{{0,40}}?{_KEY_WORDS}[\w.-]{{0,40}}"
_KEY_HINT = re.compile(r"(?i)api[_-]?key|access[_-]?token|refresh[_-]?token|secret|passw|authorization")
_SCHEME = r"(?:(?:Bearer|Basic|Token|Digest)\s+)?"
_QUOTED_VALUE = re.compile(
    rf"""(?ix)
    (?P<key>["']?{_KEY}["']?)          # key, optionally quoted (JSON, dict repr, kwargs)
    (?P<sep>\s{{0,8}}[:=]\s{{0,8}})
    (?P<quote>["'])
    (?P<scheme>{_SCHEME})
    (?P<value>(?:\\.|(?!(?P=quote))[^\\\n]){{1,4096}}?)
    (?P=quote)
    """)
_BARE_VALUE = re.compile(
    rf"""(?ix)
    (?P<key>{_KEY}["']?)               # key=value, key: value, header lines, query strings
    (?P<sep>\s{{0,8}}[:=]\s{{0,8}})
    (?P<scheme>{_SCHEME})
    (?P<value>[^\s"',;&<>(){{}}\[\]]{{1,4096}})
    """)
_NOT_A_SECRET = re.compile(r"(?i)none|null|nil|true|false|undefined|redacted|<redacted>|\*+|\{\}|\[\]")


def _mask_quoted(match: re.Match[str]) -> str:
    value = match.group("value")
    if _NOT_A_SECRET.fullmatch(value) or "****" in value:
        return match.group(0)
    quote = match.group("quote")
    return f"{match.group('key')}{match.group('sep')}{quote}{match.group('scheme')}****{quote}"


def _mask_bare(match: re.Match[str]) -> str:
    value = match.group("value")
    if _NOT_A_SECRET.fullmatch(value) or "****" in value:
        return match.group(0)
    return f"{match.group('key')}{match.group('sep')}{match.group('scheme')}****"


def redact_secrets(text: str) -> str:
    """Mask credential-shaped strings before they reach logs, UI errors or crash reports.

    Token-shaped values (``hf_…``, ``sk-…``, ``AIza…``, ``Bearer …``) are masked wherever they
    appear. Any other value is masked when it is assigned to a credential-named key (``api_key``,
    ``apikey``, ``x-api-key``, ``access_token``, ``refresh_token``, ``*secret*``,
    ``password``/``passwd``, ``authorization``) in ``key=value``, ``key: value``, JSON or
    dict-repr form; the key and an auth scheme word (``Basic``, ``Bearer``) are kept.
    """
    if not text:
        return text
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    if _KEY_HINT.search(text):
        text = _QUOTED_VALUE.sub(_mask_quoted, text)
        text = _BARE_VALUE.sub(_mask_bare, text)
    return text


def summarize_text(text: str | None) -> str:
    """``"<text: N chars>"``: log the size of a prompt or completion, never its content."""
    return f"<text: {len(text or '')} chars>"


class NoelleRuntimeError(Exception):
    code: ErrorCode = ErrorCode.INTERNAL

    def __init__(self, message: str, hint: str | None = None, **extra: object) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.extra = extra  # structured details for the UI, e.g. component="llama.cpp"


class ModelNotFound(NoelleRuntimeError):
    code = ErrorCode.MODEL_NOT_FOUND


class LoadFailed(NoelleRuntimeError):
    code = ErrorCode.LOAD_FAILED


class BadRequest(NoelleRuntimeError):
    code = ErrorCode.BAD_REQUEST


class Unsupported(NoelleRuntimeError):
    code = ErrorCode.UNSUPPORTED


class NeedsNewerRuntime(Unsupported):
    code = ErrorCode.NEEDS_NEWER_RUNTIME


class Gated(NoelleRuntimeError):
    code = ErrorCode.GATED


class DependencyMissing(NoelleRuntimeError):
    code = ErrorCode.DEPENDENCY_MISSING


class RemoteCodeBlocked(NoelleRuntimeError):
    code = ErrorCode.REMOTE_CODE_BLOCKED


class Cancelled(NoelleRuntimeError):
    code = ErrorCode.CANCELLED


class PreflightRejected(NoelleRuntimeError):
    """The memory estimate says the request cannot fit; refused before allocating."""

    code = ErrorCode.OOM


class ModelIncomplete(NoelleRuntimeError):
    """The model snapshot is missing files (an interrupted or partial download); refused before loading."""

    code = ErrorCode.MODEL_INCOMPLETE


class DiskFull(NoelleRuntimeError):
    """Not enough free disk space for the operation; refused before writing."""

    code = ErrorCode.DISK_FULL


class WorkerBusy(NoelleRuntimeError):
    """The worker's job queue is full."""

    code = ErrorCode.BUSY


class DuplicateRequest(NoelleRuntimeError):
    """A request with the same id is already queued or running."""

    code = ErrorCode.DUPLICATE_REQUEST


def require(module: str, extra: str) -> None:
    """Raise :class:`DependencyMissing` with an install hint if ``module`` is absent."""
    import importlib.util

    if importlib.util.find_spec(module) is None:
        raise DependencyMissing(f"Python package '{module}' is not installed in the runtime environment.",
                                hint=f'Install it with: pip install "noelle[{extra}]"')
