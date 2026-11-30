"""Local power and energy telemetry that needs no root/sudo.

Measured sources are summed when several are available:

* **NVIDIA GPUs**: ``nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits`` reports the
  board power of every GPU in watts. The reading is cached for ``cache_ttl_s`` so timing many short
  nodes does not spawn a process per node.
* **Linux RAPL**: ``/sys/class/powercap/<zone>/energy_uj`` counters (CPU package energy in µJ). Only
  top-level zones (``intel-rapl:0``) are read; sub-zones (``intel-rapl:0:0``) and the MMIO mirror
  (``intel-rapl-mmio:0``) would count the same energy twice. Since CVE-2020-8694 many distributions
  make the counters root-only; an unreadable counter simply means "not available".

When neither is available the energy is **estimated** from a configured average draw
(``power.estimate_watts``) times the elapsed time. macOS ``powermetrics`` needs root and is
deliberately not used. Every sample is labelled ``measured`` or ``estimated``.

Pure Python (no Qt, no numpy), so the worker, the CLI and the desktop shell can all use it.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

log = logging.getLogger("noelle.power")

MEASURED = "measured"
ESTIMATED = "estimated"
MIXED = "mixed"

# Same figure as the Decision Advisor's static ``LocalHardwareParams.power_draw_watts``.
DEFAULT_ESTIMATE_WATTS = 450.0
DEFAULT_RAPL_ROOT = Path("/sys/class/powercap")
NVIDIA_SMI_ARGS = ("--query-gpu=power.draw", "--format=csv,noheader,nounits")

# ``intel-rapl:0`` / ``amd-rapl:1`` but not ``intel-rapl:0:0`` (sub-zone) nor ``intel-rapl-mmio:0``.
_TOP_LEVEL_ZONE = re.compile(r"^[a-z_]+-rapl:\d+$")


# ============================================================================
# samples
# ============================================================================


@dataclass(frozen=True)
class EnergySample:
    """Energy drawn over one span (a node execution, an embedding batch...)."""

    energy_wh: float
    power_w: float
    duration_s: float
    source: str  # MEASURED, ESTIMATED, MIXED (aggregates only) or "" when power accounting is off
    methods: tuple[str, ...] = ()

    @property
    def joules(self) -> float:
        return self.energy_wh * 3600.0

    def apply_to(self, record: Any) -> None:
        """Copy the sample onto a :class:`~noelle.providers.base.TelemetryRecord`."""
        record.energy_wh = self.energy_wh
        record.power_w = self.power_w
        record.power_source = self.source

    def to_dict(self) -> dict[str, Any]:
        return {"energy_wh": round(self.energy_wh, 6), "power_w": round(self.power_w, 2),
                "duration_s": round(self.duration_s, 4), "source": self.source, "methods": list(self.methods)}


EMPTY_SAMPLE = EnergySample(0.0, 0.0, 0.0, "", ())


def combine_sources(sources: Iterable[str]) -> str:
    """``measured``/``estimated`` when every non-empty label agrees, ``mixed`` otherwise, ``""`` for none."""
    labels = {s for s in sources if s}
    if not labels:
        return ""
    if len(labels) == 1:
        return labels.pop()
    return MIXED


def sum_samples(samples: Iterable[EnergySample]) -> EnergySample:
    """Total energy of several spans; the power is the mean over the summed duration."""
    items = [s for s in samples if s.source]
    if not items:
        return EMPTY_SAMPLE
    energy = sum(s.energy_wh for s in items)
    duration = sum(s.duration_s for s in items)
    methods = tuple(sorted({m for s in items for m in s.methods}))
    power = (energy * 3600.0 / duration) if duration > 0 else max(s.power_w for s in items)
    return EnergySample(energy, power, duration, combine_sources(s.source for s in items), methods)


# ============================================================================
# NVIDIA
# ============================================================================


def parse_nvidia_smi_power(text: str) -> list[float]:
    """Watts per GPU from ``nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits``.

    One line per GPU; ``[N/A]`` / ``[Not Supported]`` (and anything else non-numeric) is skipped.
    """
    values: list[float] = []
    for line in text.splitlines():
        token = line.strip().split(",")[0].strip()
        if not token:
            continue
        try:
            value = float(token)
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0.0:
            values.append(value)
    return values


class NvidiaSmiReader:
    """Total GPU board power through ``nvidia-smi`` (cached for ``ttl_s``)."""

    def __init__(self, command: str = "nvidia-smi", *, run: Callable[..., Any] = subprocess.run,
                 which: Callable[[str], str | None] = shutil.which, timeout_s: float = 2.0, ttl_s: float = 1.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.command = command
        self._run = run
        self._which = which
        self.timeout_s = timeout_s
        self.ttl_s = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._path: str | None = None
        self._probed = False
        self._disabled = False
        self._cached: tuple[float, float] | None = None  # (timestamp, watts)
        self._failures = 0

    def available(self) -> bool:
        return self.read_watts() is not None

    def read_watts(self) -> float | None:
        with self._lock:
            if self._disabled:
                return None
            if not self._probed:
                self._probed = True
                self._path = self._which(self.command)
                if not self._path:
                    self._disabled = True
                    return None
            now = self._clock()
            if self._cached is not None and now - self._cached[0] < self.ttl_s:
                return self._cached[1]
            watts = self._query()
            if watts is None:
                self._failures += 1
                if self._failures >= 3 or self._cached is None:
                    # Never worked, or keeps failing: stop spawning processes for nothing.
                    self._disabled = True
                return None
            self._failures = 0
            self._cached = (now, watts)
            return watts

    def _query(self) -> float | None:
        kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": self.timeout_s}
        if sys.platform == "win32":  # no console window flashing up from the GUI build
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            result = self._run([self._path or self.command, *NVIDIA_SMI_ARGS], **kwargs)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            log.debug("nvidia-smi failed: %s", exc)
            return None
        if getattr(result, "returncode", 1) != 0:
            log.debug("nvidia-smi exited with %s", getattr(result, "returncode", None))
            return None
        values = parse_nvidia_smi_power(str(getattr(result, "stdout", "") or ""))
        return sum(values) if values else None


# ============================================================================
# RAPL
# ============================================================================


@dataclass(frozen=True)
class RaplZone:
    name: str
    energy_path: Path
    max_range_uj: int


def discover_rapl_zones(root: Path | str = DEFAULT_RAPL_ROOT) -> list[RaplZone]:
    """Readable top-level RAPL zones under ``root`` (empty when absent or root-only)."""
    base = Path(root)
    try:
        entries = sorted(base.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    zones: list[RaplZone] = []
    for entry in entries:
        if not _TOP_LEVEL_ZONE.match(entry.name):
            continue
        energy = entry / "energy_uj"
        if _read_int(energy) is None:
            continue
        zones.append(RaplZone(entry.name, energy, _read_int(entry / "max_energy_range_uj") or 0))
    return zones


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):  # PermissionError (root-only counters) is an OSError
        return None


def rapl_delta_uj(before: dict[str, int], after: dict[str, int], zones: Iterable[RaplZone]) -> int:
    """µJ consumed between two counter snapshots, handling counter wrap-around per zone."""
    total = 0
    for zone in zones:
        start, end = before.get(zone.name), after.get(zone.name)
        if start is None or end is None:
            continue
        if end >= start:
            total += end - start
        elif zone.max_range_uj > 0:
            total += end + zone.max_range_uj - start
    return total


class RaplReader:
    """CPU package energy counters (Linux powercap)."""

    def __init__(self, root: Path | str = DEFAULT_RAPL_ROOT) -> None:
        self.root = Path(root)
        self._zones: list[RaplZone] | None = None
        self._lock = threading.Lock()

    @property
    def zones(self) -> list[RaplZone]:
        with self._lock:
            if self._zones is None:
                self._zones = discover_rapl_zones(self.root) if sys.platform.startswith("linux") or \
                    self.root != DEFAULT_RAPL_ROOT else []
            return self._zones

    def available(self) -> bool:
        return bool(self.zones)

    def read_uj(self) -> dict[str, int] | None:
        zones = self.zones
        if not zones:
            return None
        values = {}
        for zone in zones:
            value = _read_int(zone.energy_path)
            if value is not None:
                values[zone.name] = value
        return values or None


# ============================================================================
# monitor
# ============================================================================


class EnergyMeter:
    """Measures one span: created by :meth:`PowerMonitor.start`, finished with :meth:`stop`."""

    def __init__(self, monitor: PowerMonitor) -> None:
        self._monitor = monitor
        self._t0 = monitor.clock()
        self._gpu0 = monitor._gpu_watts() if monitor.enabled else None
        self._rapl0 = monitor._rapl_uj() if monitor.enabled else None
        self._result: EnergySample | None = None

    @property
    def sample(self) -> EnergySample | None:
        return self._result

    def stop(self) -> EnergySample:
        if self._result is not None:
            return self._result
        monitor = self._monitor
        duration = max(0.0, monitor.clock() - self._t0)
        if not monitor.enabled:
            self._result = EnergySample(0.0, 0.0, duration, "", ())
            return self._result
        joules = 0.0
        methods: list[str] = []
        instantaneous = 0.0
        if self._gpu0 is not None:
            gpu1 = monitor._gpu_watts()
            if gpu1 is not None:
                mean = (self._gpu0 + gpu1) / 2.0
                joules += mean * duration
                instantaneous += mean
                methods.append("nvidia-smi")
        if self._rapl0 is not None:
            rapl1 = monitor._rapl_uj()
            if rapl1 is not None:
                joules += rapl_delta_uj(self._rapl0, rapl1, monitor.rapl.zones if monitor.rapl else ()) / 1e6
                methods.append("rapl")
        if methods:
            power = joules / duration if duration > 0 else instantaneous
            self._result = EnergySample(joules / 3600.0, power, duration, MEASURED, tuple(methods))
        else:
            watts = monitor.estimate_watts
            self._result = EnergySample(watts * duration / 3600.0, watts, duration, ESTIMATED, ("estimate",))
        return self._result


class PowerMonitor:
    """Machine power sampling with a measured→estimated fallback chain."""

    def __init__(self, *, estimate_watts: float = DEFAULT_ESTIMATE_WATTS, enabled: bool = True,
                 nvidia: NvidiaSmiReader | bool | None = True, rapl: RaplReader | bool | None = True,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.estimate_watts = max(0.0, float(estimate_watts))
        self.enabled = bool(enabled)
        self.clock = clock
        self.nvidia: NvidiaSmiReader | None = NvidiaSmiReader() if nvidia is True else (nvidia or None)
        self.rapl: RaplReader | None = RaplReader() if rapl is True else (rapl or None)

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> PowerMonitor:
        """``power.enabled``, ``power.estimate_watts``, ``power.nvidia_smi``, ``power.rapl``, ``power.cache_ttl_s``."""
        get = _settings_getter(settings)
        try:
            watts = float(get("power.estimate_watts", DEFAULT_ESTIMATE_WATTS) or DEFAULT_ESTIMATE_WATTS)
        except (TypeError, ValueError):
            watts = DEFAULT_ESTIMATE_WATTS
        try:
            ttl = float(get("power.cache_ttl_s", 1.0) or 1.0)
        except (TypeError, ValueError):
            ttl = 1.0
        nvidia = NvidiaSmiReader(ttl_s=ttl) if get("power.nvidia_smi", True) else None
        rapl = RaplReader() if get("power.rapl", True) else None
        return cls(estimate_watts=watts, enabled=bool(get("power.enabled", True)), nvidia=nvidia, rapl=rapl)

    # ------------------------------------------------------------ readers
    def _gpu_watts(self) -> float | None:
        return self.nvidia.read_watts() if self.nvidia is not None else None

    def _rapl_uj(self) -> dict[str, int] | None:
        return self.rapl.read_uj() if self.rapl is not None else None

    def methods(self) -> tuple[str, ...]:
        """Measured sources available on this machine (empty: estimates only)."""
        if not self.enabled:
            return ()
        found = []
        if self.nvidia is not None and self.nvidia.available():
            found.append("nvidia-smi")
        if self.rapl is not None and self.rapl.available():
            found.append("rapl")
        return tuple(found)

    @property
    def source(self) -> str:
        if not self.enabled:
            return ""
        return MEASURED if self.methods() else ESTIMATED

    def describe(self) -> str:
        if not self.enabled:
            return "Power accounting is off."
        methods = self.methods()
        if methods:
            return "Measured with " + " + ".join(methods) + "."
        return f"Estimated at {self.estimate_watts:g} W (no readable power sensor; set power.estimate_watts)."

    # ------------------------------------------------------------- spans
    def start(self) -> EnergyMeter:
        return EnergyMeter(self)

    @contextmanager
    def measure(self) -> Iterator[EnergyMeter]:
        meter = self.start()
        try:
            yield meter
        finally:
            meter.stop()

    def estimate(self, duration_s: float) -> EnergySample:
        """Energy for ``duration_s`` at the configured average draw (labelled ``estimated``)."""
        if not self.enabled:
            return EMPTY_SAMPLE
        duration = max(0.0, float(duration_s))
        return EnergySample(self.estimate_watts * duration / 3600.0, self.estimate_watts, duration, ESTIMATED,
                            ("estimate",))


def _settings_getter(settings: Any | None) -> Callable[[str, Any], Any]:
    if settings is None:
        try:
            from noelle.config import get_settings

            settings = get_settings()
        except Exception as exc:  # noqa: BLE001 - power accounting must never break a run
            log.debug("settings unavailable for power accounting: %s", exc)
            return lambda _key, default=None: default
    if callable(getattr(settings, "get", None)):
        return settings.get
    return lambda _key, default=None: default


_default: PowerMonitor | None = None
_default_lock = threading.Lock()


def default_monitor() -> PowerMonitor:
    """Process-wide monitor configured from settings (created on first use)."""
    global _default
    with _default_lock:
        if _default is None:
            _default = PowerMonitor.from_settings()
        return _default


def reset_default_monitor(monitor: PowerMonitor | None = None) -> None:
    """Replace (or drop) the process-wide monitor, e.g. after settings changed or in tests."""
    global _default
    with _default_lock:
        _default = monitor
