"""Resource history and memory-leak heuristics for the desktop shell.

Pure Python (no Qt import): :class:`ResourceMonitor` keeps a bounded ring of
:class:`ResourceSample` rows (app/worker/children RSS, accelerator memory, loaded
model count, active task count) and evaluates two conservative leak heuristics:

* **Worker idle growth.** Worker RSS is compared only at *idle points*: stretches
  with no loaded model and no active task (an episode's lowest RSS, after it has
  settled). If the idle RSS of the same worker process grows monotonically across
  at least ``min_idle_points`` points and by more than ``idle_growth`` overall
  (default 15 %), a leak warning is logged once for that worker.
* **App growth.** If the desktop process's RSS grows by more than ``app_growth``
  (default 50 %) over ``app_window_s`` (default 1 h) while the set of loaded models
  did not change, a warning is logged once per run.

:func:`install` connects a monitor to ``ctx.hardware.hardware_telemetry_updated``
and stores it in ``ctx.extras["resource_monitor"]``; :meth:`ResourceMonitor.summary`
feeds the diagnostics dialog and report.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Callable

log = logging.getLogger("noelle.resources")

MB = 1024 * 1024


@dataclass
class ResourceSample:
    ts: float
    app_rss: int | None = None
    worker_rss: int | None = None
    worker_children_rss: int | None = None
    accel_allocated: int | None = None
    loaded_model_count: int = 0
    active_task_count: int = 0
    worker_pid: int | None = None
    loaded_key: str = ""  # sorted loaded model ids; a change resets the app-growth window

    @property
    def idle(self) -> bool:
        return self.loaded_model_count == 0 and self.active_task_count == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IdlePoint:
    ts: float  # when the idle episode started
    rss: int  # lowest worker RSS seen during the episode
    pid: int
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _setting(settings: Any, key: str, default: Any) -> Any:
    if settings is None:
        return default
    try:
        value = settings.get(key, default)
    except Exception:  # noqa: BLE001
        return default
    return default if value is None else value


def _mb(value: float | None) -> str:
    return "—" if value is None else f"{value / MB:.0f} MB"


class ResourceMonitor:
    """Bounded resource history plus leak heuristics (thread-safe)."""

    def __init__(self, *, max_samples: int = 720, sample_interval_s: float = 10.0, idle_growth: float = 0.15,
                 min_idle_points: int = 3, idle_settle_s: float = 30.0, app_growth: float = 0.5,
                 app_window_s: float = 3600.0, clock: Callable[[], float] = time.time) -> None:
        self.max_samples = max(10, int(max_samples))
        self.sample_interval_s = max(0.0, float(sample_interval_s))
        self.idle_growth = float(idle_growth)
        self.min_idle_points = max(2, int(min_idle_points))
        self.idle_settle_s = max(0.0, float(idle_settle_s))
        self.app_growth = float(app_growth)
        self.app_window_s = max(1.0, float(app_window_s))
        self._clock = clock
        self._lock = threading.RLock()
        self._samples: deque[ResourceSample] = deque(maxlen=self.max_samples)
        self._idle_points: deque[IdlePoint] = deque(maxlen=64)
        self._episode: IdlePoint | None = None
        self._last_recorded: float | None = None
        self._worker_leak: dict[str, Any] | None = None
        self._worker_leak_logged: set[int] = set()
        self._app_leak: dict[str, Any] | None = None
        self._app_leak_logged = False
        self._peaks: dict[str, int] = {}

    @classmethod
    def from_settings(cls, settings: Any, **overrides: Any) -> ResourceMonitor:
        options: dict[str, Any] = {
            "sample_interval_s": float(_setting(settings, "diagnostics.resource_sample_interval_s", 10.0)),
            "idle_growth": float(_setting(settings, "diagnostics.leak_idle_growth", 0.15)),
            "min_idle_points": int(_setting(settings, "diagnostics.leak_min_idle_points", 3)),
            "app_growth": float(_setting(settings, "diagnostics.app_leak_growth", 0.5)),
            "app_window_s": float(_setting(settings, "diagnostics.app_leak_window_s", 3600.0)),
        }
        options.update(overrides)
        # keep at least the app window (plus slack) in the ring
        interval = max(options["sample_interval_s"], 1.0)
        options.setdefault("max_samples", max(720, int(options["app_window_s"] * 1.25 / interval)))
        return cls(**options)

    # ------------------------------------------------------------------ input
    def record_metrics(self, metrics: Any, active_task_count: int = 0, *, force: bool = False) -> bool:
        """Turn a :class:`HardwareMetrics` into a sample (throttled to ``sample_interval_s``)."""
        now = float(getattr(metrics, "timestamp", None) or self._clock())
        with self._lock:
            if (not force and self._last_recorded is not None
                    and now - self._last_recorded < self.sample_interval_s):
                return False
            self._last_recorded = now
        loaded = list(getattr(metrics, "loaded_models", None) or [])
        ids = sorted(str(m.get("model_id") or "") for m in loaded if isinstance(m, dict))
        self.add(ResourceSample(
            ts=now,
            app_rss=getattr(metrics, "app_rss", None),
            worker_rss=getattr(metrics, "worker_rss", None),
            worker_children_rss=getattr(metrics, "worker_children_rss", None),
            accel_allocated=getattr(metrics, "worker_allocated", None),
            loaded_model_count=len(loaded),
            active_task_count=int(active_task_count or 0),
            worker_pid=getattr(metrics, "worker_pid", None),
            loaded_key=",".join(ids),
        ))
        return True

    def add(self, sample: ResourceSample) -> list[str]:
        """Append a sample and evaluate the heuristics; returns warnings raised by this sample."""
        warnings: list[str] = []
        with self._lock:
            self._samples.append(sample)
            for key in ("app_rss", "worker_rss", "worker_children_rss", "accel_allocated"):
                value = getattr(sample, key)
                if value is not None and value > self._peaks.get(key, 0):
                    self._peaks[key] = int(value)
            self._track_idle(sample)
            leak = self._evaluate_worker()
            if leak is not None:
                self._worker_leak = leak
                if leak["pid"] not in self._worker_leak_logged:
                    self._worker_leak_logged.add(leak["pid"])
                    warnings.append(leak["message"])
            app = self._evaluate_app(sample)
            if app is not None:
                self._app_leak = app
                if not self._app_leak_logged:
                    self._app_leak_logged = True
                    warnings.append(app["message"])
        for message in warnings:
            log.warning("possible memory leak: %s", message)
        return warnings

    # ------------------------------------------------------------------ idle points
    def _track_idle(self, sample: ResourceSample) -> None:
        idle = sample.idle and sample.worker_rss is not None and bool(sample.worker_pid)
        episode = self._episode
        if episode is not None and (not idle or sample.worker_pid != episode.pid):
            self._close_episode()
            episode = None
        if sample.worker_pid and self._idle_points and self._idle_points[-1].pid != sample.worker_pid:
            self._idle_points.clear()  # a new worker process starts a new series
        if not idle or sample.worker_rss is None or sample.worker_pid is None:
            return
        if episode is None:
            self._episode = IdlePoint(sample.ts, int(sample.worker_rss), int(sample.worker_pid))
        else:
            episode.rss = min(episode.rss, int(sample.worker_rss))
        current = self._episode
        if current is not None:
            current.duration_s = max(0.0, sample.ts - current.ts)

    def _close_episode(self) -> None:
        episode, self._episode = self._episode, None
        if episode is not None and episode.duration_s >= self.idle_settle_s:
            self._idle_points.append(episode)

    def idle_points(self) -> list[IdlePoint]:
        """Settled idle points of the current worker process (including a settled ongoing episode)."""
        with self._lock:
            points = list(self._idle_points)
            if self._episode is not None and self._episode.duration_s >= self.idle_settle_s:
                if not points or points[-1].pid == self._episode.pid:
                    points.append(IdlePoint(**self._episode.to_dict()))
                else:
                    points = [IdlePoint(**self._episode.to_dict())]
            return points

    def _evaluate_worker(self) -> dict[str, Any] | None:
        points = self.idle_points()
        if len(points) < self.min_idle_points:
            return None
        # longest monotonically non-decreasing suffix
        start = len(points) - 1
        while start > 0 and points[start - 1].rss <= points[start].rss:
            start -= 1
        series = points[start:]
        if len(series) < self.min_idle_points or series[0].rss <= 0:
            return None
        growth = series[-1].rss / series[0].rss - 1.0
        if growth <= self.idle_growth:
            return None
        return {
            "pid": series[-1].pid,
            "growth": round(growth, 4),
            "points": [p.rss for p in series],
            "first_rss": series[0].rss,
            "last_rss": series[-1].rss,
            "message": (f"worker pid {series[-1].pid} idle memory grew {growth * 100:.0f}% across "
                        f"{len(series)} idle points ({_mb(series[0].rss)} -> {_mb(series[-1].rss)}) "
                        "with no model loaded"),
        }

    # ------------------------------------------------------------------ app growth
    def _evaluate_app(self, current: ResourceSample) -> dict[str, Any] | None:
        if current.app_rss is None:
            return None
        base: ResourceSample | None = None
        for sample in reversed(self._samples):
            if sample.loaded_key != current.loaded_key:
                break  # the loaded state changed inside the window: not comparable
            if sample.app_rss is None:
                continue
            if current.ts - sample.ts >= self.app_window_s:
                base = sample
                break
        if base is None or not base.app_rss:
            return None
        growth = current.app_rss / base.app_rss - 1.0
        if growth <= self.app_growth:
            return None
        minutes = (current.ts - base.ts) / 60
        return {
            "growth": round(growth, 4),
            "from_rss": base.app_rss,
            "to_rss": current.app_rss,
            "window_s": round(current.ts - base.ts, 1),
            "message": (f"desktop memory grew {growth * 100:.0f}% in {minutes:.0f} min "
                        f"({_mb(base.app_rss)} -> {_mb(current.app_rss)}) with no change in loaded models"),
        }

    # ------------------------------------------------------------------ output
    def samples(self, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._samples)
        if limit is not None:
            items = items[-int(limit):] if limit > 0 else []
        return [s.to_dict() for s in items]

    def latest(self) -> ResourceSample | None:
        with self._lock:
            return self._samples[-1] if self._samples else None

    def warnings(self) -> list[str]:
        with self._lock:
            return [leak["message"] for leak in (self._worker_leak, self._app_leak) if leak]

    def summary(self) -> dict[str, Any]:
        """Plain dict for the diagnostics dialog, ``summary.json`` and ``resources.json``."""
        with self._lock:
            latest = self._samples[-1].to_dict() if self._samples else None
            return {
                "samples": len(self._samples),
                "sample_interval_s": self.sample_interval_s,
                "latest": latest,
                "peaks": dict(self._peaks),
                "worker_idle_points": [p.to_dict() for p in self.idle_points()],
                "worker_leak": dict(self._worker_leak) if self._worker_leak else None,
                "app_leak": dict(self._app_leak) if self._app_leak else None,
                "leak_suspected": bool(self._worker_leak or self._app_leak),
                "warnings": self.warnings(),
                "thresholds": {"idle_growth": self.idle_growth, "min_idle_points": self.min_idle_points,
                               "idle_settle_s": self.idle_settle_s, "app_growth": self.app_growth,
                               "app_window_s": self.app_window_s},
            }


# ---------------------------------------------------------------------- wiring
_monitor: ResourceMonitor | None = None


def get_monitor() -> ResourceMonitor | None:
    """The process-wide monitor installed by :func:`install` (None before that)."""
    return _monitor


def set_monitor(monitor: ResourceMonitor | None) -> None:
    global _monitor
    _monitor = monitor


def _active_task_counter(ctx: Any) -> Callable[[], int]:
    def count() -> int:
        registry = getattr(getattr(ctx, "tasks", None), "registry", None)
        if registry is None:
            try:
                from noelle.tasks import get_registry

                registry = get_registry()
            except Exception:  # noqa: BLE001
                return 0
        try:
            return len(registry.active())
        except Exception:  # noqa: BLE001
            return 0

    return count


def install(ctx: Any, settings: Any = None) -> ResourceMonitor:
    """Create the monitor, feed it from ``ctx.hardware`` telemetry and publish it in ``ctx.extras``."""
    monitor = ResourceMonitor.from_settings(settings if settings is not None else getattr(ctx, "settings", None))
    count = _active_task_counter(ctx)

    def on_metrics(metrics: Any) -> None:
        try:
            monitor.record_metrics(metrics, count())
        except Exception:  # noqa: BLE001 - telemetry must never break the UI
            log.debug("resource sample failed", exc_info=True)

    signal = getattr(getattr(ctx, "hardware", None), "hardware_telemetry_updated", None)
    if signal is not None:
        signal.connect(on_metrics)
    monitor._on_metrics = on_metrics  # type: ignore[attr-defined] - keep the slot alive with the monitor
    extras = getattr(ctx, "extras", None)
    if isinstance(extras, dict):
        extras["resource_monitor"] = monitor
    set_monitor(monitor)
    return monitor
