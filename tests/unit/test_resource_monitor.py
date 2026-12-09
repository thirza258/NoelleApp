"""Resource history and leak heuristics with synthetic samples."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from noelle.app.services import resource_monitor
from noelle.app.services.resource_monitor import ResourceMonitor, ResourceSample

MB = 1024 * 1024


def _monitor(**overrides: Any) -> ResourceMonitor:
    options = {"sample_interval_s": 0, "idle_settle_s": 0, "min_idle_points": 3, "idle_growth": 0.15}
    options.update(overrides)
    return ResourceMonitor(**options)


def _cycle(monitor: ResourceMonitor, ts: float, idle_rss: int, pid: int = 4242, busy_rss: int = 3000 * MB) -> float:
    """A model is loaded and used, then unloaded; the worker idles at ``idle_rss``."""
    monitor.add(ResourceSample(ts, app_rss=300 * MB, worker_rss=busy_rss, loaded_model_count=1,
                               active_task_count=1, worker_pid=pid, loaded_key="m"))
    monitor.add(ResourceSample(ts + 10, app_rss=300 * MB, worker_rss=idle_rss + 50 * MB, worker_pid=pid))
    monitor.add(ResourceSample(ts + 20, app_rss=300 * MB, worker_rss=idle_rss, worker_pid=pid))
    return ts + 30


def test_worker_leak_detected_after_three_growing_idle_points(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="noelle.resources")
    monitor = _monitor()
    ts = 0.0
    for rss in (1000, 1080, 1160):
        ts = _cycle(monitor, ts, rss * MB)
        if rss != 1160:
            assert monitor.summary()["worker_leak"] is None
    summary = monitor.summary()
    leak = summary["worker_leak"]
    assert leak is not None and leak["pid"] == 4242 and leak["growth"] == pytest.approx(0.16)
    assert leak["points"] == [1000 * MB, 1080 * MB, 1160 * MB]
    assert summary["leak_suspected"] and summary["warnings"]
    assert [p["rss"] for p in summary["worker_idle_points"]] == leak["points"]  # episode minimum, not first sample
    ts = _cycle(monitor, ts, 1300 * MB)
    warnings = [r for r in caplog.records if "possible memory leak" in r.getMessage()]
    assert len(warnings) == 1  # once per worker process
    assert "worker pid 4242" in warnings[0].getMessage() and "(1000 MB -> " in warnings[0].getMessage()


@pytest.mark.parametrize("idle_values", [
    (1000, 1050, 1100),  # grows, but only 10 %
    (1000, 1200, 1100, 1180),  # not monotonic at the end: suffix too short
    (1000, 1300),  # only two idle points
])
def test_no_worker_leak_for_flat_or_noisy_memory(idle_values: tuple[int, ...]) -> None:
    monitor = _monitor()
    ts = 0.0
    for rss in idle_values:
        ts = _cycle(monitor, ts, rss * MB)
    assert monitor.summary()["worker_leak"] is None
    assert not monitor.summary()["leak_suspected"]


def test_busy_samples_and_new_worker_reset_the_series() -> None:
    monitor = _monitor()
    ts = _cycle(monitor, 0.0, 1000 * MB, pid=1)
    ts = _cycle(monitor, ts, 1100 * MB, pid=1)
    ts = _cycle(monitor, ts, 1300 * MB, pid=2)  # restarted worker: a new series
    assert monitor.summary()["worker_leak"] is None
    assert [p["pid"] for p in monitor.summary()["worker_idle_points"]] == [2]


def test_idle_points_need_to_settle() -> None:
    monitor = _monitor(idle_settle_s=60)
    ts = 0.0
    for rss in (1000, 1200, 1400):
        ts = _cycle(monitor, ts, rss * MB)  # each idle stretch lasts only 10 s
    assert monitor.idle_points() == []
    assert monitor.summary()["worker_leak"] is None


def test_app_growth_with_unchanged_loaded_state() -> None:
    monitor = _monitor(app_window_s=3600)
    for minute in range(0, 61, 5):
        monitor.add(ResourceSample(minute * 60.0, app_rss=(300 + minute * 4) * MB, loaded_key="a"))
    leak = monitor.summary()["app_leak"]
    assert leak is not None and leak["from_rss"] == 300 * MB and leak["to_rss"] == 540 * MB
    assert leak["growth"] == pytest.approx(0.8)


def test_no_app_leak_when_loaded_state_changes_or_window_too_short() -> None:
    monitor = _monitor(app_window_s=3600)
    for minute in range(0, 61, 5):
        key = "a" if minute < 30 else "a,b"  # a model was loaded half-way: not comparable
        monitor.add(ResourceSample(minute * 60.0, app_rss=(300 + minute * 4) * MB, loaded_key=key))
    assert monitor.summary()["app_leak"] is None
    short = _monitor(app_window_s=3600)
    for minute in range(0, 31, 5):
        short.add(ResourceSample(minute * 60.0, app_rss=(300 + minute * 20) * MB))
    assert short.summary()["app_leak"] is None
    flat = _monitor(app_window_s=3600)
    for minute in range(0, 121, 5):
        flat.add(ResourceSample(minute * 60.0, app_rss=(300 + minute) * MB))
    assert flat.summary()["app_leak"] is None  # +40 % over the last hour stays under 50 %


def test_ring_is_bounded_and_record_metrics_throttles() -> None:
    monitor = ResourceMonitor(max_samples=10, sample_interval_s=10)
    metrics = SimpleNamespace(timestamp=0.0, app_rss=1, worker_rss=2, worker_children_rss=3, worker_allocated=4,
                              loaded_models=[{"model_id": "b"}, {"model_id": "a"}], worker_pid=7)
    assert monitor.record_metrics(metrics, 2)
    metrics.timestamp = 5.0
    assert not monitor.record_metrics(metrics, 2)  # throttled
    latest = monitor.latest()
    assert latest is not None and latest.loaded_key == "a,b" and latest.active_task_count == 2
    assert latest.accel_allocated == 4 and latest.worker_children_rss == 3
    for index in range(30):
        monitor.add(ResourceSample(float(index)))
    assert len(monitor.samples()) == 10 and len(monitor.samples(3)) == 3
    assert monitor.summary()["peaks"]["worker_children_rss"] == 3


def test_from_settings_and_install(qapp: Any) -> None:
    from PySide6.QtCore import QObject, Signal

    class Hardware(QObject):
        hardware_telemetry_updated = Signal(object)

    class Registry:
        def active(self) -> list[int]:
            return [1, 2]

    class Settings(dict):
        def get(self, key: str, default: Any = None) -> Any:
            return super().get(key, default)

    ctx = SimpleNamespace(hardware=Hardware(), tasks=SimpleNamespace(registry=Registry()), extras={},
                          settings=Settings({"diagnostics.leak_idle_growth": 0.3,
                                             "diagnostics.resource_sample_interval_s": 0}))
    try:
        monitor = resource_monitor.install(ctx)
        assert ctx.extras["resource_monitor"] is monitor and resource_monitor.get_monitor() is monitor
        assert monitor.idle_growth == 0.3
        ctx.hardware.hardware_telemetry_updated.emit(SimpleNamespace(timestamp=1.0, app_rss=10, loaded_models=[]))
        latest = monitor.latest()
        assert latest is not None and latest.app_rss == 10 and latest.active_task_count == 2
    finally:
        resource_monitor.set_monitor(None)
