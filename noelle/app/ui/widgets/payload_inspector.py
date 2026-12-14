"""Pre-dispatch payload inspection for Hybrid workflows (PRD §7.2).

The workflow runner executes on a task thread and calls :meth:`PayloadConsentGate.decide`
right before each cloud node sends data. The gate hands the request to the GUI thread through
a queued signal, where :class:`PayloadInspectorDialog` shows the exact payload, destination and
provider, and blocks the *runner* (never the GUI) until the user answers. No answer before the
timeout, a closed dialog or a destroyed gate all mean **deny**.
"""

from __future__ import annotations

import itertools
import logging
import math
import threading
from typing import Any

from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr
from shiboken6 import isValid as _qt_is_valid

from noelle.app.ui.widgets.common import button, label
from noelle.workflow.consent import ConsentDecision, DispatchPreview, format_size

log = logging.getLogger("noelle.ui")

DEFAULT_TIMEOUT_S = 180.0
PREVIEW_CHAR_LIMIT = 20_000


class PayloadConsentGate(QObject):
    """Ask the GUI to approve one cloud dispatch from a worker thread.

    Same pattern as :class:`noelle.app.services.provider_stream.ConsentGate`, with a richer
    payload and a three-way answer. ``requested(token, node, preview)`` is delivered to the GUI
    thread (queued); the GUI calls :meth:`answer` with that token. ``expired(token)`` tells the GUI
    that the runner stopped waiting (timeout), so an open dialog can close.
    """

    requested = Signal(int, object, object)
    expired = Signal(int)

    def __init__(self, parent: QObject | None = None, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        super().__init__(parent)
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._pending: dict[int, tuple[dict[str, ConsentDecision], threading.Event]] = {}
        self._tokens = itertools.count(1)

    def _alive(self) -> bool:
        try:
            return bool(_qt_is_valid(self))
        except RuntimeError:
            return False

    def decide(self, node: Any, preview: DispatchPreview) -> ConsentDecision:
        """Block the calling (worker) thread until the GUI answers; deny on timeout or teardown."""
        if not self._alive():
            return ConsentDecision.DENY
        if QThread.currentThread() == self.thread():
            # Waiting here would freeze the event loop that has to show the dialog.
            log.warning("payload consent requested on the GUI thread; denying (run workflows on a task thread)")
            return ConsentDecision.DENY
        token = next(self._tokens)
        event = threading.Event()
        box = {"decision": ConsentDecision.DENY}
        with self._lock:
            self._pending[token] = (box, event)
        try:
            self.requested.emit(token, node, preview)
        except RuntimeError:  # the gate was deleted between the check and the emit
            with self._lock:
                self._pending.pop(token, None)
            return ConsentDecision.DENY
        answered = event.wait(max(0.0, self.timeout_s))
        with self._lock:
            self._pending.pop(token, None)
        if not answered:
            log.info("payload consent timed out: node=%s", getattr(node, "id", ""))
            try:
                self.expired.emit(token)
            except RuntimeError:
                pass
            return ConsentDecision.DENY
        return box["decision"]

    def answer(self, token: int, decision: ConsentDecision | str) -> None:
        with self._lock:
            pending = self._pending.get(token)
        if pending is not None:
            box, event = pending
            box["decision"] = ConsentDecision.coerce(decision)
            event.set()

    def cancel(self) -> None:
        """Deny every pending request (page closing / app shutdown)."""
        with self._lock:
            pending = list(self._pending.values())
        for box, event in pending:
            box["decision"] = ConsentDecision.DENY
            event.set()

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)


class PayloadInspectorDialog(QDialog):
    """Shows what a cloud node is about to send and returns the user's decision.

    The display may be truncated for very large payloads; *Copy full payload* always copies
    everything. Closing the dialog, pressing Escape or letting the countdown run out denies.
    """

    def __init__(self, preview: DispatchPreview, parent: QWidget | None = None, *,
                 timeout_s: float | None = DEFAULT_TIMEOUT_S, char_limit: int = PREVIEW_CHAR_LIMIT) -> None:
        super().__init__(parent)
        self.preview = preview
        self._decision = ConsentDecision.DENY
        self._closed = False
        self.setWindowTitle(tr("payload_inspector.review_cloud_request", "Review cloud request"))
        self.setModal(True)
        self.setMinimumWidth(580)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)

        root.addWidget(label(tr("payload_inspector.send_data_to_provider_name", "Send data to {provider_name}?", provider_name=preview.provider_name), "h3"))
        root.addWidget(label(tr("payload_inspector.node_title_is_about_to", "“{node_title}” is about to send the payload below to an external provider. Nothing has been sent yet.", node_title=preview.node_title), "muted", wrap=True))

        form = QFormLayout()
        form.setHorizontalSpacing(14)
        destination = preview.destination_url or tr("payload_inspector.unknown_endpoint", "unknown endpoint")
        self.provider_value = label(f"{preview.provider_name} ({preview.provider_id})", selectable=True)
        self.destination_value = label(f"{preview.destination_label()}  ·  {destination}", "strong", selectable=True)
        self.model_value = label(preview.model_id or tr("payload_inspector.provider_default", "provider default"), selectable=True)
        self.node_value = label(f"{preview.node_title} ({preview.node_type} · {preview.node_id})", selectable=True)
        self.size_value = label(tr("payload_inspector.format_size_total_text_chars", "{format_size} total · {text_chars:,} characters of text", format_size=format_size(preview.total_bytes), text_chars=preview.text_chars), selectable=True)
        self.attachments_value = label(preview.attachment_summary(), selectable=True)
        form.addRow(tr("payload_inspector.provider", "Provider:"), self.provider_value)
        form.addRow(tr("payload_inspector.destination", "Destination:"), self.destination_value)
        form.addRow(tr("payload_inspector.model", "Model:"), self.model_value)
        form.addRow(tr("payload_inspector.node", "Node:"), self.node_value)
        form.addRow(tr("payload_inspector.payload_size", "Payload size:"), self.size_value)
        form.addRow(tr("payload_inspector.attachments", "Attachments:"), self.attachments_value)
        root.addLayout(form)

        full_text = preview.payload_text
        self._truncated = len(full_text) > char_limit
        self.payload_view = QPlainTextEdit()
        self.payload_view.setReadOnly(True)
        self.payload_view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.payload_view.setPlaceholderText(tr("payload_inspector.no_text_payload_see_the", "No text payload. See the attachments above."))
        self.payload_view.setPlainText(full_text[:char_limit] if self._truncated else full_text)
        self.payload_view.setMinimumHeight(180)
        root.addWidget(self.payload_view, 1)

        copy_row = QHBoxLayout()
        self.truncation_label = label(
            tr("payload_inspector.showing_the_first_char_limit", "Showing the first {char_limit:,} of {len:,} characters. Copy the full payload to see everything.", char_limit=char_limit, len=len(full_text)) if self._truncated else "", "faint", wrap=True)
        self.truncation_label.setVisible(self._truncated)
        copy_row.addWidget(self.truncation_label, 1)
        self.copy_btn = button(tr("payload_inspector.copy_full_payload", "Copy full payload"), "copy")
        self.copy_btn.clicked.connect(self.copy_payload)
        self.copy_btn.setEnabled(bool(full_text))
        copy_row.addWidget(self.copy_btn)
        root.addLayout(copy_row)

        self.remember_check = QCheckBox(tr("payload_inspector.always_allow_this_node_to", "Always allow this node to send to {provider_name}", provider_name=preview.provider_name))
        root.addWidget(self.remember_check)

        self.countdown_label = QLabel("")
        self.countdown_label.setProperty("role", "faint")
        root.addWidget(self.countdown_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.deny_btn = button(tr("payload_inspector.deny", "Deny"))
        self.allow_once_btn = button(tr("payload_inspector.allow_once", "Allow once"))
        self.allow_run_btn = button(tr("payload_inspector.allow_for_this_run", "Allow for this run"))
        for widget in (self.deny_btn, self.allow_once_btn, self.allow_run_btn):
            widget.setAutoDefault(False)
            buttons.addWidget(widget)
        self.deny_btn.setDefault(True)  # Enter denies; allowing always takes a deliberate click
        self.deny_btn.clicked.connect(lambda: self._finish(ConsentDecision.DENY))
        self.allow_once_btn.clicked.connect(lambda: self._finish(ConsentDecision.ALLOW_ONCE))
        self.allow_run_btn.clicked.connect(lambda: self._finish(ConsentDecision.ALLOW_RUN))
        root.addLayout(buttons)

        self._remaining = int(math.ceil(timeout_s)) if timeout_s and timeout_s > 0 else 0
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        if self._remaining:
            self._update_countdown()
            self._timer.start()
        self.deny_btn.setFocus()

    # ------------------------------------------------------------ results
    def decision(self) -> ConsentDecision:
        return self._decision

    def remember_node(self) -> bool:
        return self.remember_check.isChecked()

    def displayed_text(self) -> str:
        return self.payload_view.toPlainText()

    @property
    def truncated(self) -> bool:
        return self._truncated

    def copy_payload(self) -> None:
        QGuiApplication.clipboard().setText(self.preview.payload_text)
        self.copy_btn.setText(tr("payload_inspector.copied", "Copied"))

    def expire(self) -> None:
        """Close as denied (timeout or the runner stopped waiting)."""
        if not self._closed:
            self.countdown_label.setText(tr("payload_inspector.no_answer_in_time_the", "No answer in time. The request was denied."))
            self._finish(ConsentDecision.DENY)

    # ------------------------------------------------------------ internals
    def _finish(self, decision: ConsentDecision) -> None:
        self._decision = decision
        if decision.allows:
            self.accept()
        else:
            self.reject()

    def reject(self) -> None:  # Qt override: Escape and the window's close button deny
        self._decision = ConsentDecision.DENY
        super().reject()

    def done(self, result: int) -> None:  # Qt override: every way of closing ends here
        self._closed = True
        self._timer.stop()
        super().done(result)

    def _tick(self) -> None:
        self._remaining -= 1
        if self._remaining <= 0:
            self.expire()
        else:
            self._update_countdown()

    def _update_countdown(self) -> None:
        minutes, seconds = divmod(max(0, self._remaining), 60)
        self.countdown_label.setText(tr("payload_inspector.denied_automatically_in_minutes_seconds", "Denied automatically in {minutes}:{seconds:02d} if there is no answer.", minutes=minutes, seconds=seconds))
