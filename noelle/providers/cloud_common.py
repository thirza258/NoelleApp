"""Shared plumbing for the cloud adapters (OpenAI, OpenRouter, Anthropic, Gemini).

Error mapping, secret redaction, Server-Sent-Events parsing, message/content
normalisation and the Local-only privacy guard live here so the adapters behave
identically. Retries, circuit breakers and cancellation live in
:mod:`noelle.providers.resilience`. Nothing in this module performs network I/O.
"""

from __future__ import annotations

import base64
import binascii
import logging
import mimetypes
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterable, Iterator, Mapping

from noelle.providers.provider import ProviderError
from noelle.runtime.errors import redact_secrets

log = logging.getLogger("noelle.providers.cloud")

# ``redact_secrets`` masks Google keys too, but only on word boundaries; this pattern also
# catches a key glued to other word characters (e.g. ``key=AIza...`` inside a token).
_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{35}")
MAX_ERROR_DETAIL = 300


# --------------------------------------------------------------------------- errors
class CloudProviderError(ProviderError):
    """A :class:`ProviderError` that also carries the HTTP status and the server's retry hint."""

    def __init__(self, code: str, message: str, *, retry_after: float | None = None,
                 http_status: int | None = None, **kwargs: Any) -> None:
        super().__init__(code, message, **kwargs)
        self.retry_after = retry_after
        self.http_status = http_status

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["retry_after"] = self.retry_after
        data["http_status"] = self.http_status
        return data


@dataclass(frozen=True)
class ErrorKind:
    code: str
    category: str
    recoverable: bool
    actions: tuple[str, ...]
    summary: str  # formatted with {name} and {model}; the HTTP status is appended when known


UNAUTHORIZED = ErrorKind("UNAUTHORIZED", "auth", False, ("configure_api_key",),
                         "{name} rejected the API key")
FORBIDDEN = ErrorKind("FORBIDDEN", "auth", False, ("check_account_access", "configure_api_key"),
                      "{name} denied access for this API key")
RATE_LIMITED = ErrorKind("RATE_LIMITED", "cloud", True, ("retry_later",),
                         "{name} rate limit reached")
QUOTA_EXCEEDED = ErrorKind("QUOTA_EXCEEDED", "billing", False, ("check_billing", "use_local_model"),
                           "{name} quota or billing limit reached")
MODEL_NOT_FOUND = ErrorKind("MODEL_NOT_FOUND", "request", False, ("change_model",),
                            "{name} does not offer model '{model}' to this API key")
OVERLOADED = ErrorKind("OVERLOADED", "cloud", True, ("retry", "use_other_model"),
                       "{name} is temporarily overloaded")
REQUEST_TOO_LARGE = ErrorKind("REQUEST_TOO_LARGE", "request", False, ("reduce_input",),
                              "The request is too large for {name}")
BAD_REQUEST = ErrorKind("BAD_REQUEST", "request", False, ("check_request",),
                        "{name} rejected the request")
CLOUD_ERROR = ErrorKind("CLOUD_ERROR", "cloud", True, ("retry",), "{name} returned an error")
TIMEOUT = ErrorKind("TIMEOUT", "network", True, ("retry",), "{name} did not answer in time")
NETWORK_ERROR = ErrorKind("NETWORK_ERROR", "network", True, ("check_connection", "retry"),
                          "Could not reach {name}")


def redact(text: object, *secrets: str | None) -> str:
    """Mask the literal API key(s) plus any credential-shaped string."""
    out = str(text)
    for secret in secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "****")
    out = _GOOGLE_KEY_RE.sub("AIza****", out)
    return redact_secrets(out)


def make_error(kind: ErrorKind, *, provider_id: str, name: str, status: int | None = None,
               model: str | None = None, detail: str = "", secrets: Iterable[str | None] = (),
               retry_after: float | None = None) -> CloudProviderError:
    message = kind.summary.format(name=name, model=model or "?")
    if status is not None:
        message = f"{message} (HTTP {status})"
    clean = redact(detail, *secrets).strip()[:MAX_ERROR_DETAIL] if detail else ""
    if clean:
        message = f"{message}: {clean}"
    if not message.endswith("."):
        message += "."
    if retry_after is not None and retry_after > 0:
        message = f"{message} Retry after {retry_after:g} s."
    return CloudProviderError(kind.code, message, category=kind.category, recoverable=kind.recoverable,
                              suggested_actions=kind.actions, provider_id=provider_id, model_id=model,
                              detail=clean or None, retry_after=retry_after, http_status=status)


def transport_error(exc: BaseException, *, provider_id: str, name: str, model: str | None = None,
                    secrets: Iterable[str | None] = ()) -> CloudProviderError:
    """Map an ``httpx`` transport failure (DNS, TLS, refused, timeout) to a structured error."""
    import httpx

    kind = TIMEOUT if isinstance(exc, httpx.TimeoutException) else NETWORK_ERROR
    return make_error(kind, provider_id=provider_id, name=name, model=model,
                      detail=f"{type(exc).__name__}: {exc}", secrets=secrets)


#: Status -> kind for OpenAI-compatible APIs (OpenAI, OpenRouter).
_OPENAI_STATUS_KINDS: dict[int, ErrorKind] = {
    400: BAD_REQUEST, 401: UNAUTHORIZED, 402: QUOTA_EXCEEDED, 403: FORBIDDEN, 404: MODEL_NOT_FOUND,
    408: TIMEOUT, 413: REQUEST_TOO_LARGE, 422: BAD_REQUEST, 429: RATE_LIMITED, 503: OVERLOADED, 529: OVERLOADED,
}
_QUOTA_MARKERS = ("insufficient_quota", "billing_hard_limit", "insufficient credits", "credit balance",
                  "exceeded your current quota")
_MODEL_MARKERS = ("model_not_found", "not a valid model", "does not exist", "no endpoints found")


def openai_compatible_error(response: Any, *, provider_id: str, name: str, model: str | None = None,
                            secrets: Iterable[str | None] = ()) -> CloudProviderError:
    """Structured error for an HTTP >= 400 answer of an OpenAI-compatible API.

    The body is redacted (the literal key plus credential-shaped strings) and truncated;
    ``Retry-After`` is honoured except for quota/billing errors, which do not clear by waiting.
    """
    status = int(response.status_code)
    message = ""
    marker = ""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            message = str(error.get("message") or "")
            marker = " ".join(str(error.get(name_) or "") for name_ in ("type", "code"))
        elif isinstance(error, str):
            message = error
        message = message or str(payload.get("message") or "")
    if not message:
        message = str(getattr(response, "text", "") or "")
    lowered = f"{marker} {message}".lower()
    kind = _OPENAI_STATUS_KINDS.get(status) or (CLOUD_ERROR if status >= 500 else BAD_REQUEST)
    if any(token in lowered for token in _QUOTA_MARKERS) and status in (400, 402, 403, 429):
        kind = QUOTA_EXCEEDED
    elif any(token in lowered for token in _MODEL_MARKERS) and status in (400, 404):
        kind = MODEL_NOT_FOUND
    elif "context_length_exceeded" in lowered or "maximum context length" in lowered:
        kind = REQUEST_TOO_LARGE
    headers = getattr(response, "headers", {}) or {}
    retry_after = None if kind is QUOTA_EXCEEDED else parse_retry_after(headers.get("retry-after"))
    return make_error(kind, provider_id=provider_id, name=name, status=status, model=model, detail=message,
                      secrets=secrets, retry_after=retry_after)


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """``Retry-After`` as seconds (delta-seconds or an HTTP date); ``None`` when absent/invalid."""
    if not value:
        return None
    text = value.strip()
    try:
        seconds = float(text)
    except ValueError:
        try:
            when = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - (now or datetime.now(timezone.utc))).total_seconds()
    return max(seconds, 0.0)


def parse_duration(value: Any) -> float | None:
    """Protobuf ``Duration`` JSON (``"17s"`` / ``"1.5s"``) to seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.endswith("s"):
        try:
            return max(float(value[:-1]), 0.0)
        except ValueError:
            return None
    return None


# ------------------------------------------------------------------------------ SSE
def iter_sse(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Yield ``(event, data)`` pairs from Server-Sent-Events lines.

    Comment lines (``: keep-alive``) are skipped; multi-line ``data`` fields are joined
    with newlines; an event without an ``event:`` field is reported as ``"message"``.
    """
    event = ""
    data: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data:
                yield event or "message", "\n".join(data)
            event, data = "", []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    if data:
        yield event or "message", "\n".join(data)


# ----------------------------------------------------------------- request options
def option(params: Mapping[str, Any], *names: str) -> Any:
    """First non-``None`` value among ``names`` in ``params`` or its nested ``params`` dict.

    The chat playground forwards generation settings as ``params={...}`` (worker style)
    while workflow nodes pass them as keyword arguments; both are honoured.
    """
    for name in names:
        if params.get(name) is not None:
            return params[name]
    nested = params.get("params")
    if isinstance(nested, Mapping):
        for name in names:
            if nested.get(name) is not None:
                return nested[name]
    return None


def int_option(params: Mapping[str, Any], *names: str, default: int) -> int:
    """Positive integer from the top-level keyword arguments only.

    Worker-style nested ``params={"max_new_tokens": 512}`` are local-generation knobs (the
    chat playground defaults to 512). A cloud model that thinks before answering would spend
    such a budget on thinking, so the cloud adapters ignore them and use their own defaults,
    as the OpenAI adapter does.
    """
    value = next((params[name] for name in names if params.get(name) is not None), None)
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


# ------------------------------------------------------------------- content model
def text_of(content: Any) -> str:
    """Plain text of an OpenAI/Anthropic-style message content (str or list of parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        content = [content]
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, Mapping) and part.get("type", "text") in ("text", "input_text") and "text" in part:
            parts.append(str(part.get("text") or ""))
    return "\n".join(p for p in parts if p)


def split_system(messages: Iterable[Mapping[str, Any]], system_prompt: str | None = None
                 ) -> tuple[str, list[Mapping[str, Any]]]:
    """Separate system instructions from the conversation.

    ``system_prompt`` (keyword) comes first, then every ``role: system`` message in order.
    """
    system_parts = [system_prompt.strip()] if system_prompt and system_prompt.strip() else []
    rest: list[Mapping[str, Any]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        if str(message.get("role", "user")) in ("system", "developer"):
            text = text_of(message.get("content")).strip()
            if text:
                system_parts.append(text)
        else:
            rest.append(message)
    return "\n\n".join(system_parts), rest


def sniff_image_mime(data: bytes, filename: str = "") -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    guessed = mimetypes.guess_type(filename)[0] if filename else None
    return guessed if guessed and guessed.startswith("image/") else "image/jpeg"


def load_image(*, data: bytes | None = None, path: str = "") -> tuple[str, str]:
    """``(mime_type, base64)`` for raw bytes or a file path."""
    if data is None:
        with open(path, "rb") as handle:
            data = handle.read()
    return sniff_image_mime(data, path), base64.b64encode(data).decode("ascii")


def _data_url(url: str) -> tuple[str, str] | None:
    if not url.startswith("data:"):
        return None
    header, _, payload = url[5:].partition(",")
    mime = header.split(";", 1)[0] or "image/jpeg"
    if ";base64" in header:
        try:
            base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            return None
        return mime, payload
    return mime, base64.b64encode(payload.encode("utf-8")).decode("ascii")


def normalize_parts(content: Any) -> list[dict[str, str]]:
    """Content in any common shape as neutral parts.

    Output items: ``{"type": "text", "text"}``, ``{"type": "image", "mime", "data"}``
    (base64) or ``{"type": "image_url", "url"}`` (remote URL).
    """
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, Mapping):
        content = [content]
    parts: list[dict[str, str]] = []
    for part in content:
        if isinstance(part, str):
            if part:
                parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, Mapping):
            continue
        kind = part.get("type", "text")
        if kind in ("text", "input_text"):
            if part.get("text"):
                parts.append({"type": "text", "text": str(part["text"])})
        elif kind in ("image_url", "input_image"):
            ref = part.get("image_url")
            url = ref.get("url") if isinstance(ref, Mapping) else ref
            if isinstance(url, str) and url:
                decoded = _data_url(url)
                parts.append({"type": "image", "mime": decoded[0], "data": decoded[1]} if decoded
                             else {"type": "image_url", "url": url})
        elif kind == "image":
            source = part.get("source") or {}
            if isinstance(source, Mapping) and source.get("type") == "base64" and source.get("data"):
                parts.append({"type": "image", "mime": str(source.get("media_type") or "image/jpeg"),
                              "data": str(source["data"])})
            elif isinstance(source, Mapping) and source.get("type") == "url" and source.get("url"):
                parts.append({"type": "image_url", "url": str(source["url"])})
        elif "text" in part and part.get("text"):
            parts.append({"type": "text", "text": str(part["text"])})
    return parts


# --------------------------------------------------------------------- privacy guard
def local_only_enabled() -> bool:
    """``privacy.local_only`` from the process settings; fails closed if they cannot be read."""
    try:
        from noelle.config.settings import get_settings

        return bool(get_settings().get("privacy.local_only", False))
    except Exception as exc:  # noqa: BLE001 - a privacy check must never let traffic through by accident
        log.warning("Could not read privacy settings; blocking cloud requests: %s", exc)
        return True


def local_only_error(*, provider_id: str, name: str, model: str | None = None) -> ProviderError:
    return ProviderError("LOCAL_ONLY", f"Local-only mode is on, so {name} was not contacted.",
                         category="privacy", recoverable=False, suggested_actions=("disable_local_only",),
                         provider_id=provider_id, model_id=model)


LocalOnlyCheck = Callable[[], bool]
