"""Pre-dispatch payload inspection and per-node cloud authorization (Hybrid privacy mode).

A downstream cloud node's payload only exists once its upstream nodes have run, so the
runner asks for approval right before each cloud node dispatches. This module holds the
Qt-free pieces of that contract:

* :class:`ConsentDecision` -- the answer a consent callback returns.
* :class:`DispatchPreview` -- what is about to leave the machine: provider, destination,
  model, the exact text payload and a summary (never the bytes) of any attachments.
* :func:`provider_destination` -- the endpoint a provider sends to, for canvas tags and previews.

Nothing here logs payload contents: previews are data for the user, not for log files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

from noelle.app.i18n import tr

# Endpoints of well-known providers, used when a provider object does not expose its base URL
# (or is not registered in this process). Unknown providers fall back to their id.
KNOWN_DESTINATIONS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "google": "https://generativelanguage.googleapis.com/v1beta",
}


class ConsentDecision(str, Enum):
    """Answer to a pre-dispatch consent request."""

    ALLOW_ONCE = "allow_once"  # send this node's payload, ask again for the next cloud node
    ALLOW_RUN = "allow_run"    # send, and do not ask again for the rest of this run
    DENY = "deny"              # stop the run before anything from this node is sent

    @classmethod
    def coerce(cls, value: Any) -> "ConsentDecision":
        """Map a callback's answer to a decision. Anything unrecognised fails closed (deny)."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value.strip().lower())
            except ValueError:
                return cls.DENY
        return cls.DENY

    @property
    def allows(self) -> bool:
        return self is not ConsentDecision.DENY


@dataclass(frozen=True)
class AttachmentSummary:
    """A binary input described by kind and size; the bytes themselves are never kept."""

    kind: str           # "image", "audio" or "data"
    size_bytes: int
    source: str = ""    # file name (no directories) or "" for inline data

    def describe(self) -> str:
        text = f"{self.kind} {format_size(self.size_bytes)}"
        return f"{text} ({self.source})" if self.source else text

    def display(self) -> str:
        """:meth:`describe` with the kind in the UI language (``describe`` stays English for ``to_dict``)."""
        translate = _KIND_TEXT.get(self.kind)
        text = f"{translate() if translate is not None else self.kind} {format_size(self.size_bytes)}"
        return f"{text} ({self.source})" if self.source else text


#: UI-language names of the attachment kinds, translated on use (never at import).
_KIND_TEXT: dict[str, Callable[[], str]] = {
    "image": lambda: tr("consent.kind_image", "image"),
    "audio": lambda: tr("consent.kind_audio", "audio"),
    "data": lambda: tr("consent.kind_data", "data"),
}


@dataclass(frozen=True)
class DispatchPreview:
    """Everything a cloud node is about to send, shown to the user before dispatch."""

    node_id: str
    node_title: str
    node_type: str
    modality: str
    provider_id: str
    provider_name: str
    destination_url: str
    destination_host: str
    model_id: str
    parts: tuple[tuple[str, str], ...] = ()          # (label, exact text) in send order
    attachments: tuple[AttachmentSummary, ...] = field(default_factory=tuple)

    @property
    def payload_text(self) -> str:
        """The full text payload. A single part is returned verbatim; several get headings."""
        if not self.parts:
            return ""
        if len(self.parts) == 1:
            return self.parts[0][1]
        return "\n\n".join(f"[{label}]\n{text}" for label, text in self.parts)

    @property
    def text_chars(self) -> int:
        return sum(len(text) for _label, text in self.parts)

    @property
    def text_bytes(self) -> int:
        return sum(len(text.encode("utf-8")) for _label, text in self.parts)

    @property
    def total_bytes(self) -> int:
        return self.text_bytes + sum(item.size_bytes for item in self.attachments)

    def attachment_summary(self) -> str:
        """The attachments for the review dialog, in the UI language."""
        if not self.attachments:
            return tr("consent.no_attachments", "none")
        return ", ".join(item.display() for item in self.attachments)

    def destination_label(self) -> str:
        return self.destination_host or self.provider_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_title": self.node_title,
            "node_type": self.node_type,
            "modality": self.modality,
            "provider_id": self.provider_id,
            "provider_name": self.provider_name,
            "destination_url": self.destination_url,
            "destination_host": self.destination_host,
            "model_id": self.model_id,
            "payload_text": self.payload_text,
            "attachments": [item.describe() for item in self.attachments],
            "total_bytes": self.total_bytes,
        }


ConsentCallback = Callable[[Any, DispatchPreview], "ConsentDecision | str"]


def format_size(size: int | float) -> str:
    """Compact human-readable byte count ("512 B", "120 KB", "3.4 MB")."""
    value = float(max(0, size))
    if value < 1024:
        return f"{int(value)} B"
    for unit in ("KB", "MB", "GB"):
        value /= 1024.0
        if value < 1024 or unit == "GB":
            text = f"{value:.1f}".rstrip("0").rstrip(".") if value < 10 else f"{value:.0f}"
            return f"{text} {unit}"
    return f"{value:.0f} GB"  # pragma: no cover - loop always returns


def _public_url(url: str) -> tuple[str, str]:
    """Return (url, host) without credentials, query string or fragment (they may hold keys)."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return "", ""
    host = parts.hostname or ""
    if not host:
        return "", ""
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", "")), netloc


def provider_destination(provider: Any = None, provider_id: str = "") -> tuple[str, str]:
    """Where a provider sends data: ``(url, host)``.

    Uses the provider's ``base_url`` (or ``api_base``/``endpoint``) when it exposes one, then the
    known endpoint for ``provider_id``; otherwise the url is empty and the host is the provider id.
    """
    pid = provider_id or str(getattr(provider, "id", "") or "")
    if provider is not None:
        for attr in ("base_url", "api_base", "endpoint"):
            value = getattr(provider, attr, None)
            if isinstance(value, str) and value.strip():
                url, host = _public_url(value)
                if host:
                    return url, host
    known = KNOWN_DESTINATIONS.get(pid.lower())
    if known:
        return _public_url(known)
    return "", pid


def describe_provider(provider_id: str) -> tuple[str, str, str]:
    """``(display name, destination url, destination host)`` for a provider id via the registry."""
    from noelle.providers.registry import get_provider

    provider = None
    try:
        provider = get_provider(provider_id)
    except Exception:  # noqa: BLE001 - a broken provider must not break previews or the canvas
        provider = None
    name = str(getattr(provider, "name", "") or provider_id)
    url, host = provider_destination(provider, provider_id)
    return name, url, host


def _size_of(value: Any) -> int:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    return 0


def _file_attachment(kind: str, path: str) -> AttachmentSummary:
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    return AttachmentSummary(kind, size, os.path.basename(path))


def _request_parts(request: Any) -> tuple[list[tuple[str, str]], list[AttachmentSummary]]:
    parts: list[tuple[str, str]] = []
    attachments: list[AttachmentSummary] = []
    system = str(getattr(request, "system_prompt", "") or "")
    if system:
        parts.append(("System prompt", system))
    texts = list(getattr(request, "texts", None) or [])
    if texts:
        # Embedding requests send ``texts``; ``prompt`` only mirrors the first one.
        if len(texts) == 1:
            parts.append(("Text", str(texts[0])))
        else:
            parts.extend((f"Text {index}", str(text)) for index, text in enumerate(texts, start=1))
    else:
        prompt = str(getattr(request, "prompt", "") or "")
        if prompt:
            parts.append(("Prompt", prompt))
    image_bytes = getattr(request, "image_bytes", None)
    image_path = str(getattr(request, "image_path", "") or "")
    if image_bytes:
        attachments.append(AttachmentSummary("image", _size_of(image_bytes)))
    elif image_path:
        attachments.append(_file_attachment("image", image_path))
    audio_bytes = getattr(request, "audio_bytes", None)
    audio_path = str(getattr(request, "audio_path", "") or "")
    if audio_bytes:
        attachments.append(AttachmentSummary("audio", _size_of(audio_bytes)))
    elif audio_path:
        attachments.append(_file_attachment("audio", audio_path))
    return parts, attachments


def _input_parts(inputs: dict[str, Any]) -> tuple[list[tuple[str, str]], list[AttachmentSummary]]:
    """Fallback for nodes without a provider request: describe the resolved inputs."""
    parts: list[tuple[str, str]] = []
    attachments: list[AttachmentSummary] = []
    for port, value in inputs.items():
        if isinstance(value, (bytes, bytearray, memoryview)):
            attachments.append(AttachmentSummary("data", len(value), port))
        elif value is not None and not isinstance(value, (dict, list, tuple)):
            parts.append((str(port), str(value)))
        elif isinstance(value, (list, tuple)):
            parts.append((str(port), "\n".join(str(item) for item in value)))
    return parts, attachments


def build_preview(node: Any, inputs: dict[str, Any], request: Any | None) -> DispatchPreview:
    """Describe what ``node`` will send for ``inputs``.

    ``request`` is the node's own :class:`~noelle.providers.base.NodeRequest` for these inputs
    (``BaseNode.build_request``), so the preview text is exactly what the provider receives.
    """
    provider_id = str(getattr(node, "provider_id", "") or "")
    name, url, host = describe_provider(provider_id)
    if request is not None:
        parts, attachments = _request_parts(request)
        modality = str(getattr(request, "modality_str", "") or getattr(node, "node_type", ""))
        model = str(getattr(request, "model", "") or "")
    else:
        parts, attachments = _input_parts(inputs)
        modality = str(getattr(node, "node_type", ""))
        model = str(getattr(node, "model_id", "") or "")
    return DispatchPreview(
        node_id=str(getattr(node, "id", "")),
        node_title=str(getattr(node, "title", "") or getattr(node, "id", "")),
        node_type=str(getattr(node, "node_type", "")),
        modality=modality,
        provider_id=provider_id,
        provider_name=name,
        destination_url=url,
        destination_host=host,
        model_id=model,
        parts=tuple(parts),
        attachments=tuple(attachments),
    )
