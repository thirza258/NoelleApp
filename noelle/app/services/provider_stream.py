"""Run a blocking provider stream off the GUI thread and deliver tokens as Qt signals.

A provider asked for ``tools`` may yield ``{"type": "tool_call", ...}`` dicts between the text pieces
(see :meth:`noelle.providers.local_provider.LocalProvider.stream_chat`); they arrive as ``tool_call``,
before ``finished``.

Every request is registered in the process task registry (:func:`noelle.tasks.get_registry`) as
``provider.<task>`` (category ``network``, or ``inference`` for an on-device provider) with the
stream id as correlation id; cancelling the task cancels the stream. Cancelling calls the
provider's ``cancel()``, which closes the open HTTP response, so a read blocked waiting for the
next token returns at once. Error payloads carry ``noelle_code`` next to ``code``.
"""

from __future__ import annotations

import logging
import threading
import uuid
from typing import Any, Mapping

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from shiboken6 import isValid as _qt_is_valid

from noelle.providers.provider import ProviderError

log = logging.getLogger("noelle.providers.stream")


def _annotated(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        from noelle.error_codes import annotate

        annotate(payload, source="provider")
    except Exception:  # noqa: BLE001 - classification must never break error delivery
        log.debug("could not classify a provider error", exc_info=True)
    return payload


def _cancelled_payload() -> dict[str, Any]:
    return _annotated({"code": "CANCELLED", "message": "Generation stopped.", "recoverable": True,
                       "suggested_actions": []})


def _unexpected_payload(exc: BaseException) -> dict[str, Any]:
    """Structured payload for an exception a provider did not map itself (never RUNTIME_ERROR for I/O)."""
    from noelle.runtime.errors import redact_secrets

    code, category, actions = "RUNTIME_ERROR", "runtime", ["retry"]
    try:
        import httpx

        if isinstance(exc, httpx.TimeoutException):
            code, category = "TIMEOUT", "network"
        elif isinstance(exc, (httpx.TransportError, httpx.StreamError)):
            code, category, actions = "NETWORK_ERROR", "network", ["check_connection", "retry"]
    except ImportError:  # pragma: no cover - httpx is a hard dependency
        pass
    message = redact_secrets(str(exc)).strip()[:300] or type(exc).__name__
    return _annotated({"code": code, "category": category, "message": message, "recoverable": True,
                       "suggested_actions": actions})


def _registry() -> Any:
    from noelle.tasks import get_registry

    return get_registry()


class _Signals(QObject):
    token = Signal(str)
    tool_call = Signal(dict)
    finished = Signal(str, dict)
    failed = Signal(dict)


class _Task(QRunnable):
    def __init__(self, provider: Any, messages: list[dict[str, Any]], kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.provider = provider
        self.messages = messages
        self.kwargs = kwargs
        self.signals = _Signals()
        self.cancelled = False
        self.task_id: str | None = None
        self._cancel_lock = threading.Lock()
        self.setAutoDelete(False)

    def cancel(self) -> None:
        """Thread-safe: set the flag and ask the provider to stop (it closes its open response).

        Never touches Qt objects, so the task registry may call it from any thread.
        """
        with self._cancel_lock:
            if self.cancelled:
                return
            self.cancelled = True
        cancel = getattr(self.provider, "cancel", None)
        if callable(cancel):
            try:
                cancel()
            except Exception:  # noqa: BLE001 - cancellation is best effort
                log.debug("provider cancel failed", exc_info=True)

    def registry_call(self, method: str, *args: Any, **kwargs: Any) -> None:
        if not self.task_id:
            return
        try:
            getattr(_registry(), method)(self.task_id, *args, **kwargs)
        except Exception:  # noqa: BLE001 - bookkeeping must never break the stream
            log.debug("task registry %s failed", method, exc_info=True)

    @staticmethod
    def _route_metadata(metrics: Mapping[str, Any]) -> dict[str, Any]:
        keys = ("route", "provider_id", "model_id", "substituted_from", "substituted_to", "reason",
                "fallback_from", "fallback_reason")
        return {key: metrics[key] for key in keys if metrics.get(key) is not None}

    def _report_cancelled(self) -> None:
        self.registry_call("mark_cancelled", "Generation stopped.")
        self.signals.failed.emit(_cancelled_payload())

    def run(self) -> None:
        parts: list[str] = []
        if self.cancelled:  # stopped before the pool ran it: send nothing
            self._report_cancelled()
            return
        self.registry_call("mark_running")
        try:
            for token in self.provider.stream_chat(self.messages, **self.kwargs):
                if self.cancelled:
                    break
                if isinstance(token, Mapping):
                    if token.get("type") == "tool_call":
                        self.signals.tool_call.emit(dict(token))
                    continue
                parts.append(token)
                self.signals.token.emit(token)
            if self.cancelled:
                self._report_cancelled()
            else:
                metrics = dict(getattr(self.provider, "last_metrics", {}) or {})
                self.registry_call("complete", metadata=self._route_metadata(metrics))
                self.signals.finished.emit("".join(parts), metrics)
        except ProviderError as exc:
            if self.cancelled:  # the provider noticed the cancellation (closed response): report it as such
                self._report_cancelled()
                return
            payload = exc.to_dict()
            self.registry_call("fail", payload.get("code"), str(payload.get("message") or ""), source="provider")
            self.signals.failed.emit(payload)
        except Exception as exc:  # noqa: BLE001 - a provider bug must not crash the GUI
            if self.cancelled:
                self._report_cancelled()
                return
            log.exception("provider stream failed")
            payload = _unexpected_payload(exc)
            self.registry_call("fail", payload["code"], payload["message"], source="provider")
            self.signals.failed.emit(payload)


class ConsentGate(QObject):
    """Ask the GUI for cloud-egress consent from a worker thread without touching widgets there.

    ``decide`` blocks the provider task; the signal is delivered to the GUI thread (queued),
    where a dialog calls :meth:`answer`.
    """

    requested = Signal(str, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._pending: tuple[dict[str, Any], threading.Event] | None = None

    def decide(self, reason: str, destination: str, timeout: float = 180.0) -> bool:
        try:
            if not _qt_is_valid(self):
                return False
        except RuntimeError:
            return False
        event = threading.Event()
        box: dict[str, Any] = {"allowed": False}
        with self._lock:
            self._pending = (box, event)
        self.requested.emit(reason, destination)
        event.wait(timeout)
        with self._lock:
            self._pending = None
        return bool(box.get("allowed"))

    def answer(self, allowed: bool) -> None:
        with self._lock:
            pending = self._pending
        if pending is not None:
            box, event = pending
            box["allowed"] = bool(allowed)
            event.set()


class ProviderStream(QObject):
    """Handle for one provider request; token/tool_call/finished/failed are re-emitted on the GUI thread."""

    token = Signal(str)
    tool_call = Signal(dict)
    finished = Signal(str, dict)
    failed = Signal(dict)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._task: _Task | None = None
        self.provider: Any = None
        #: Correlation id of the current request (also the task registry's correlation id).
        self.stream_id: str | None = None

    @property
    def task_id(self) -> str | None:
        """Id of the current request in :func:`noelle.tasks.get_registry` (None when idle)."""
        return self._task.task_id if self._task is not None else None

    def _register(self, task: _Task, provider: Any, kwargs: Mapping[str, Any]) -> None:
        kind = f"provider.{kwargs.get('task') or 'chat'}"
        name = str(getattr(provider, "name", "") or getattr(provider, "id", "") or "Provider")
        category = "inference" if getattr(provider, "is_local", False) else "network"
        try:
            record = _registry().create(kind, f"{name} request", category=category, correlation_id=self.stream_id,
                                        metadata={"provider": str(getattr(provider, "id", "") or "")},
                                        on_cancel=lambda _record, t=task: t.cancel())
        except Exception:  # noqa: BLE001 - bookkeeping must never block a request
            log.debug("could not register the provider stream as a task", exc_info=True)
            return
        task.task_id = record.id

    def start(self, provider: Any, messages: list[dict[str, Any]], **kwargs: Any) -> None:
        if self._task is not None:
            self.cancel()
        self.provider = provider
        self.stream_id = uuid.uuid4().hex
        task = _Task(provider, messages, kwargs)
        self._register(task, provider, kwargs)
        # Bind the task into each slot: a cancelled task's late signal must not clear or
        # append to a newer request.
        task.signals.token.connect(lambda text, t=task: self._forward_token(t, text))
        task.signals.tool_call.connect(lambda call, t=task: self._forward_tool_call(t, call))
        task.signals.finished.connect(lambda text, metrics, t=task: self._forward_finished(t, text, metrics))
        task.signals.failed.connect(lambda payload, t=task: self._forward_failed(t, payload))
        self._task = task
        QThreadPool.globalInstance().start(task)

    def cancel(self) -> None:
        """Stop the current request now: the provider closes its response, so a blocked read returns."""
        if self._task is not None:
            task = self._task
            self._task = None
            task.cancel()
            task.registry_call("mark_cancelled", "Generation stopped.")

    @property
    def running(self) -> bool:
        return self._task is not None

    def _alive(self) -> bool:
        try:
            return bool(_qt_is_valid(self))
        except RuntimeError:
            return False

    def _forward_token(self, task: _Task, text: str) -> None:
        if self._alive() and self._task is task:
            self.token.emit(text)

    def _forward_tool_call(self, task: _Task, call: dict) -> None:
        if self._alive() and self._task is task:
            self.tool_call.emit(call)

    def _forward_finished(self, task: _Task, text: str, metrics: dict) -> None:
        if self._alive() and self._task is task:
            self._task = None
            self.finished.emit(text, metrics)

    def _forward_failed(self, task: _Task, payload: dict) -> None:
        if self._alive() and self._task is task:
            self._task = None
            self.failed.emit(payload)