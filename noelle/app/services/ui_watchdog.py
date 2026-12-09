"""Detect and log UI stalls (the GUI thread not processing events).

A QTimer on the GUI thread ticks every 250 ms and records a heartbeat in a
:class:`StallDetector`. A daemon thread checks the heartbeat every 0.5 s; when the
GUI thread has not ticked for longer than the threshold (2 s by default) it logs one
WARNING per stall with ``noelle_code`` ``NOELLE-UI-002`` and the GUI thread's
current Python stack (redacted), so the blocking call can be found in the logs.
When the GUI thread ticks again, the stall duration is logged.

If the GUI thread blocks inside C code that holds the GIL, the checker thread cannot
run either; the next GUI tick then notices the long gap itself and logs the stall
(without a stack). Nothing is reported once the application is shutting down, nor
while the application is not the active one (macOS App Nap throttles the timers of
hidden or background apps, which would look like stalls); the baseline is reset when
the application becomes active again.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QCoreApplication, QObject, Qt, QTimer, Signal

from noelle.runtime.errors import redact_secrets

log = logging.getLogger("noelle.ui")

UI_STALL_CODE = "NOELLE-UI-002"
DEFAULT_THRESHOLD_S = 2.0
STACK_LINES = 60


@dataclass(frozen=True)
class StallEvent:
    kind: str  # "stall" (detected while blocked), "recovered" (ticking again), "missed" (seen only afterwards)
    duration_s: float
    at: float


class StallDetector:
    """Pure stall-detection logic with an injectable clock (thread-safe)."""

    def __init__(self, threshold_s: float = DEFAULT_THRESHOLD_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.threshold_s = max(0.05, float(threshold_s))
        self._clock = clock
        self._lock = threading.Lock()
        self._last_beat: float | None = None
        self._stalled = False
        self.stall_count = 0
        self.longest_s = 0.0
        self.last_event: StallEvent | None = None

    def reset(self, now: float | None = None) -> None:
        with self._lock:
            self._last_beat = self._clock() if now is None else now
            self._stalled = False

    @property
    def stalled(self) -> bool:
        return self._stalled

    def beat(self, now: float | None = None) -> StallEvent | None:
        """GUI-thread heartbeat. Returns ``recovered`` after a detected stall, ``missed`` when the gap
        exceeded the threshold but the checker never saw it, else None."""
        now = self._clock() if now is None else now
        with self._lock:
            previous, self._last_beat = self._last_beat, now
            if previous is None:
                return None
            gap = max(0.0, now - previous)
            if self._stalled:
                self._stalled = False
                self.longest_s = max(self.longest_s, gap)
                return self._remember(StallEvent("recovered", gap, now))
            if gap > self.threshold_s:
                self.stall_count += 1
                self.longest_s = max(self.longest_s, gap)
                return self._remember(StallEvent("missed", gap, now))
            return None

    def check(self, now: float | None = None) -> StallEvent | None:
        """Checker-thread poll: returns a ``stall`` event once per stall."""
        now = self._clock() if now is None else now
        with self._lock:
            if self._last_beat is None or self._stalled:
                return None
            gap = now - self._last_beat
            if gap <= self.threshold_s:
                return None
            self._stalled = True
            self.stall_count += 1
            return self._remember(StallEvent("stall", gap, now))

    def _remember(self, event: StallEvent) -> StallEvent:
        self.last_event = event
        return event

    def summary(self) -> dict[str, Any]:
        last = self.last_event
        return {"threshold_s": self.threshold_s, "stalls": self.stall_count, "longest_s": round(self.longest_s, 3),
                "stalled_now": self._stalled,
                "last": {"kind": last.kind, "duration_s": round(last.duration_s, 3)} if last else None}


def thread_stack(ident: int | None, limit: int = STACK_LINES) -> str:
    """The current Python stack of thread ``ident`` (redacted, last ``limit`` lines); "" when unknown."""
    if ident is None:
        return ""
    frame = sys._current_frames().get(ident)  # noqa: SLF001 - documented CPython API for watchdogs
    if frame is None:
        return ""
    lines = "".join(traceback.format_stack(frame)).splitlines()
    return redact_secrets("\n".join(lines[-limit:]))


class UiWatchdog(QObject):
    """GUI-thread heartbeat plus a daemon checker thread. Create and :meth:`start` on the GUI thread."""

    stall_detected = Signal(float)  # seconds blocked so far (emitted from the checker thread: queued)
    stall_recovered = Signal(float)  # total seconds the GUI thread was blocked

    def __init__(self, parent: QObject | None = None, *, threshold_s: float = DEFAULT_THRESHOLD_S,
                 interval_ms: int = 250, check_interval_s: float = 0.5,
                 clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(parent)
        self.detector = StallDetector(threshold_s, clock)
        self.check_interval_s = max(0.05, float(check_interval_s))
        self._timer = QTimer(self)
        self._timer.setInterval(max(10, int(interval_ms)))
        self._timer.timeout.connect(self._tick)
        self._stop = threading.Event()
        self._stop.set()
        self._thread: threading.Thread | None = None
        self._gui_ident: int | None = None
        self._quit_hooked = False
        self._state_hooked = False
        # Only an observed state change suspends reporting: offscreen/minimal platforms report
        # "inactive" from the start and must still be watched.
        self._suspended = False

    @classmethod
    def from_settings(cls, settings: Any, parent: QObject | None = None) -> UiWatchdog:
        threshold = DEFAULT_THRESHOLD_S
        try:
            threshold = float(settings.get("diagnostics.ui_stall_threshold_s", DEFAULT_THRESHOLD_S))
        except Exception:  # noqa: BLE001
            pass
        return cls(parent, threshold_s=threshold)

    # ------------------------------------------------------------------ lifecycle
    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def start(self) -> None:
        if self.running:
            return
        self._gui_ident = threading.get_ident()
        self.detector.reset()
        self._stop.clear()
        self._timer.start()
        app = QCoreApplication.instance()
        if app is not None and not self._quit_hooked:
            app.aboutToQuit.connect(self.stop)
            self._quit_hooked = True
        state_changed = getattr(app, "applicationStateChanged", None)
        if state_changed is not None and not self._state_hooked:
            state_changed.connect(self._on_application_state)
            self._state_hooked = True
        self._thread = threading.Thread(target=self._run, name="noelle-ui-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop ticking and checking (call before shutdown work; also hooked to ``aboutToQuit``)."""
        self._stop.set()
        self._timer.stop()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def summary(self) -> dict[str, Any]:
        data = self.detector.summary()
        data["running"] = self.running
        data["suspended"] = self._suspended
        return data

    def set_suspended(self, suspended: bool) -> None:
        """Pause reporting (the app is in the background); resuming resets the baseline."""
        if self._suspended and not suspended:
            self.detector.reset()
        self._suspended = bool(suspended)

    # ------------------------------------------------------------------ internals
    def _on_application_state(self, state: Any) -> None:
        self.set_suspended(state != Qt.ApplicationState.ApplicationActive)

    def _closing(self) -> bool:
        if self._stop.is_set():
            return True
        try:
            return QCoreApplication.instance() is None or QCoreApplication.closingDown()
        except Exception:  # noqa: BLE001
            return True

    def _tick(self) -> None:
        event = self.detector.beat()
        if event is not None and not self._suspended and not self._closing():
            self._report(event)

    def _run(self) -> None:
        while not self._stop.wait(self.check_interval_s):
            try:
                self.check_once()
            except Exception:  # noqa: BLE001 - the watchdog must never die or raise
                pass

    def check_once(self, now: float | None = None) -> StallEvent | None:
        """One checker pass (the daemon thread calls this; tests call it directly)."""
        if self._suspended or self._closing():
            return None
        event = self.detector.check(now)
        if event is not None:
            self._report(event, thread_stack(self._gui_ident))
        return event

    def _report(self, event: StallEvent, stack: str = "") -> None:
        extra = {"noelle_code": UI_STALL_CODE}
        if event.kind == "stall":
            log.warning("UI thread not responding for %.1f s (threshold %.1f s). GUI thread stack:\n%s",
                        event.duration_s, self.detector.threshold_s, stack or "(unavailable)", extra=extra)
            self._write_crash_log(event, stack)
            self.stall_detected.emit(float(event.duration_s))
        elif event.kind == "recovered":
            log.warning("UI thread responsive again after %.1f s", event.duration_s, extra=extra)
            self.stall_recovered.emit(float(event.duration_s))
        else:
            log.warning("UI thread was blocked for %.1f s (stack not captured: the watchdog could not run, "
                        "probably a native call holding the GIL)", event.duration_s, extra=extra)
            self.stall_recovered.emit(float(event.duration_s))

    def _write_crash_log(self, event: StallEvent, stack: str) -> None:
        try:
            from noelle import logging_setup

            handle = logging_setup.crash_log_file()
            if handle is None:
                return
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            handle.write(f"\n--- {stamp} {UI_STALL_CODE}: UI thread blocked for {event.duration_s:.1f} s ---\n"
                         f"{stack or '(stack unavailable)'}\n")
            handle.flush()
        except Exception:  # noqa: BLE001 - best effort
            pass
