"""Shared plumbing for the evaluation labs: errors, targets, progress, cancellation, power, reports.

Labs call providers directly (not through the workflow runner), so they enforce the privacy rule
themselves: a cloud provider is only used when the caller passes ``allow_cloud=True`` after the
user consented (the Labs page asks; scripts must opt in explicitly).
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from noelle.app.i18n import tr

log = logging.getLogger("noelle.labs")

ProgressFn = Callable[[dict[str, Any]], Any]


class LabError(RuntimeError):
    """A lab run cannot proceed (unknown provider, malformed provider output...)."""


class LabCancelled(LabError):
    """The user cancelled the run."""


class LabDependencyError(LabError):
    """An optional dependency (numpy) is missing."""


class LabInputError(LabError, ValueError):
    """A corpus, manifest or schema file is malformed."""


class LabConsentError(LabError, PermissionError):
    """A cloud provider was selected without the user's consent to send it the lab data."""


@dataclass(frozen=True)
class ModelTarget:
    """One provider/model pair to evaluate."""

    provider_id: str
    model_id: str
    label: str = ""

    @property
    def name(self) -> str:
        return self.label or f"{self.provider_id}:{self.model_id}"

    @classmethod
    def parse(cls, text: str) -> ModelTarget:
        """``provider:model`` (the model id may itself contain ``/`` or ``:``)."""
        provider, sep, model = str(text).strip().partition(":")
        if not sep or not provider or not model:
            raise ValueError(f"expected provider:model, got {text!r}")
        return cls(provider.strip(), model.strip())

    def to_dict(self) -> dict[str, str]:
        return {"provider_id": self.provider_id, "model_id": self.model_id, "label": self.name}


def require_numpy(feature: str) -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # the desktop shell does not depend on numpy; the runtime extra does
        raise LabDependencyError(f"{feature} needs numpy. Install the runtime extra: pip install 'noelle[runtime]'.") from exc
    return np


def check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise LabCancelled("cancelled")


#: UI-language names of the progress ``stage`` ids the labs emit (the ids themselves never change).
_STAGE_TEXT: dict[str, Callable[[], str]] = {
    "queries": lambda: tr("labs_engine_common.stage_queries", "queries"),
    "documents": lambda: tr("labs_engine_common.stage_documents", "documents"),
    "scoring": lambda: tr("labs_engine_common.stage_scoring", "scoring"),
    "transcribe": lambda: tr("labs_engine_common.stage_transcribe", "transcribe"),
    "synthesize": lambda: tr("labs_engine_common.stage_synthesize", "synthesize"),
    "extract": lambda: tr("labs_engine_common.stage_extract", "extract"),
}


def stage_label(stage: str) -> str:
    """A progress ``stage`` id in the UI language, for a status line (unknown ids are returned as they are)."""
    translate = _STAGE_TEXT.get(stage)
    return translate() if translate is not None else stage


def emit(progress: ProgressFn | None, **payload: Any) -> None:
    if progress is None:
        return
    try:
        progress(payload)
    except Exception:  # noqa: BLE001 - a broken progress sink must not stop a lab run
        log.debug("lab progress callback failed", exc_info=True)


def resolve_provider(provider_id: str, lookup: Callable[[str], Any] | None = None) -> Any:
    if lookup is None:
        from noelle.providers.registry import get_provider

        lookup = get_provider
    provider = lookup(provider_id)
    if provider is None:
        raise LabError(f"Unknown provider: {provider_id}")
    return provider


def is_local(provider: Any) -> bool:
    return bool(getattr(provider, "is_local", False))


def ensure_consent(provider: Any, allow_cloud: bool) -> None:
    if not is_local(provider) and not allow_cloud:
        name = getattr(provider, "name", None) or getattr(provider, "id", "cloud provider")
        raise LabConsentError(f"{name} is a cloud provider: confirm sending the lab data to it first "
                              "(allow_cloud=True).")


def default_power_monitor() -> Any | None:
    try:
        from noelle.runtime.power import default_monitor

        monitor = default_monitor()
        return monitor if monitor.enabled else None
    except Exception:  # noqa: BLE001 - energy is optional telemetry
        log.debug("power monitor unavailable", exc_info=True)
        return None


def timed_call(provider: Any, request: Any, monitor: Any | None) -> tuple[Any, Any | None]:
    """``provider.execute(request)`` with an energy sample around local executions."""
    meter = monitor.start() if (monitor is not None and is_local(provider)) else None
    try:
        response = provider.execute(request)
    finally:
        sample = meter.stop() if meter is not None else None
    return response, sample


def md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(md_escape(h) for h in headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(md_escape(cell) for cell in row) + " |")
    return "\n".join(lines)


def write_report(path: str | Path, report: Any) -> Path:
    """Write ``report`` as Markdown (``.md``) or JSON (anything else) and return the path."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() in (".md", ".markdown"):
        target.write_text(report.to_markdown(), encoding="utf-8")
    else:
        target.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return target


def labs_dir() -> Path:
    from noelle import paths

    return paths.projects_dir() / "labs"
