"""UI stall detection without real freezes (injected clock and threshold)."""

from __future__ import annotations

import logging
import threading
from typing import Any

import pytest

from noelle.app.services.ui_watchdog import StallDetector, UiWatchdog, thread_stack


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_detector_reports_one_stall_then_recovery() -> None:
    clock = Clock()
    detector = StallDetector(2.0, clock)
    detector.reset()
    for _ in range(8):  # healthy ticks every 250 ms
        clock.now += 0.25
        assert detector.beat() is None
        assert detector.check() is None
    clock.now += 1.9
    assert detector.check() is None  # under the threshold
    clock.now += 0.2
    event = detector.check()
    assert event is not None and event.kind == "stall" and event.duration_s == pytest.approx(2.1)
    clock.now += 3.0
    assert detector.check() is None  # once per stall
    assert detector.stalled
    clock.now += 0.1
    recovered = detector.beat()
    assert recovered is not None and recovered.kind == "recovered"
    assert recovered.duration_s == pytest.approx(5.2)
    assert not detector.stalled and detector.stall_count == 1 and detector.longest_s == pytest.approx(5.2)
    clock.now += 0.25
    assert detector.beat() is None


def test_detector_catches_a_stall_the_checker_missed() -> None:
    clock = Clock()
    detector = StallDetector(2.0, clock)
    detector.reset()
    clock.now += 4.0  # GIL held: the checker never ran
    event = detector.beat()
    assert event is not None and event.kind == "missed" and event.duration_s == pytest.approx(4.0)
    assert detector.stall_count == 1
    assert detector.summary()["last"] == {"kind": "missed", "duration_s": 4.0}


def test_detector_waits_for_the_first_beat() -> None:
    detector = StallDetector(1.0, Clock())
    assert detector.check() is None
    assert detector.beat() is None


def test_thread_stack_of_this_thread() -> None:
    stack = thread_stack(threading.get_ident())
    assert "test_thread_stack_of_this_thread" in stack
    assert thread_stack(None) == "" and thread_stack(-1) == ""


@pytest.fixture()
def watchdog(qapp: Any) -> Any:
    clock = Clock()
    dog = UiWatchdog(threshold_s=2.0, check_interval_s=3600, clock=clock)  # the thread never polls by itself
    dog.clock = clock
    dog.start()
    try:
        yield dog
    finally:
        dog.stop()


def test_watchdog_logs_stall_with_code_and_stack(watchdog: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="noelle.ui")
    stalls: list[float] = []
    watchdog.stall_detected.connect(stalls.append)
    watchdog.clock.now += 1.0
    assert watchdog.check_once() is None
    watchdog.clock.now += 1.5
    event = watchdog.check_once()
    assert event is not None and event.kind == "stall"
    assert watchdog.check_once() is None  # logged once
    records = [r for r in caplog.records if getattr(r, "noelle_code", None) == "NOELLE-UI-002"]
    assert len(records) == 1
    assert "not responding for 2.5 s" in records[0].getMessage()
    assert "test_watchdog_logs_stall_with_code_and_stack" in records[0].getMessage()  # GUI-thread stack
    assert stalls == [pytest.approx(2.5)]
    watchdog.clock.now += 0.5
    watchdog._tick()  # the GUI thread runs again
    assert "responsive again after 3.0 s" in caplog.records[-1].getMessage()
    assert watchdog.summary()["stalls"] == 1 and watchdog.summary()["running"] is True


def test_watchdog_is_silent_after_stop(watchdog: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="noelle.ui")
    watchdog.stop()
    assert not watchdog.running
    watchdog.clock.now += 10
    assert watchdog.check_once() is None
    watchdog._tick()
    assert not [r for r in caplog.records if getattr(r, "noelle_code", None) == "NOELLE-UI-002"]
    watchdog.start()  # can be restarted; the baseline is reset
    assert watchdog.check_once() is None


def test_watchdog_ignores_background_throttling(watchdog: Any, caplog: pytest.LogCaptureFixture) -> None:
    from PySide6.QtCore import Qt

    caplog.set_level(logging.WARNING, logger="noelle.ui")
    assert watchdog.summary()["suspended"] is False  # the offscreen "inactive" start state does not count
    watchdog._on_application_state(Qt.ApplicationState.ApplicationInactive)
    watchdog.clock.now += 30  # App Nap: timers barely run while hidden
    assert watchdog.check_once() is None
    watchdog._tick()
    watchdog._on_application_state(Qt.ApplicationState.ApplicationActive)  # baseline reset
    watchdog.clock.now += 0.25
    watchdog._tick()
    assert watchdog.check_once() is None
    assert not [r for r in caplog.records if getattr(r, "noelle_code", None) == "NOELLE-UI-002"]
    watchdog.clock.now += 3
    assert watchdog.check_once() is not None  # watched again once active


def test_watchdog_from_settings(qapp: Any) -> None:
    class Settings(dict):
        def get(self, key: str, default: Any = None) -> Any:
            return super().get(key, default)

    dog = UiWatchdog.from_settings(Settings({"diagnostics.ui_stall_threshold_s": 5}))
    assert dog.detector.threshold_s == 5.0
    assert UiWatchdog.from_settings(None).detector.threshold_s == 2.0
