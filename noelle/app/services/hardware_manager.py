"""Hardware telemetry for the status bar and compatibility badges.

The desktop process must not import torch, so it probes hardware with psutil
plus platform tools (``ioreg`` on macOS, ``nvidia-smi`` on NVIDIA systems,
``vulkaninfo`` for AMD/Intel GPUs on Windows and Linux) and merges in the
torch-level numbers (allocated/peak memory, Metal working-set budget) that the
worker reports in its heartbeat.

Vulkan GPUs are reported next to the CPU profile, never instead of it: PyTorch
cannot use them, so the memory budget and the device stay "cpu", while
:attr:`GpuInfo.vulkan` and :attr:`GpuInfo.llama_backend` tell the display, the
advisor and llama.cpp that a Vulkan GPU can take GGUF layers.

Process memory is sampled too: this process (``app_rss``), the worker
(``worker_rss``, live via psutil or from its heartbeat) and the worker's child
processes (``worker_children_rss``: llama-server, the OmniVoice bridge, ...).
Free disk space of the data root and the Hugging Face cache volume is sampled
every 30 s; :attr:`HardwareManager.low_disk` fires once per crossing below the
low-space threshold.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
from PySide6.QtCore import QObject, QTimer, Signal

from noelle import paths
from noelle.runtime import vulkan
from noelle.runtime.preflight import DEFAULT_HEADROOM, GB, MemoryBudget

log = logging.getLogger("noelle.hardware")

LOW_DISK_BYTES = 5 * 1024**3
LOW_DISK_FRACTION = 0.05
DISK_INTERVAL_S = 30.0
CHILDREN_EVERY_N_POLLS = 5  # the recursive child scan walks the process table; every 5 s is plenty

_IOREG_UTIL = re.compile(r'"Device Utilization %"=(\d+)')
_IOREG_INUSE = re.compile(r'"In use system memory"=(\d+)')
_IOREG_MODEL = re.compile(r'"model" = "([^"]+)"')
VULKAN_SYSTEMS = ("Linux", "Windows")  # where llama.cpp's Vulkan build is the GPU path for AMD and Intel


@dataclass
class GpuInfo:
    kind: str  # cuda | mps | cpu (what PyTorch can use)
    name: str
    total_memory: int | None = None  # dedicated VRAM, or recommended Metal working set
    cores: int | None = None
    vulkan: list[vulkan.VulkanDevice] = field(default_factory=list)  # GPUs llama.cpp can offload to (kind "cpu")

    @property
    def llama_backend(self) -> str:
        """The llama.cpp build that can use this machine's GPU: cuda, metal, vulkan or cpu."""
        if self.kind == "cuda":
            return "cuda"
        if self.kind == "mps":
            return "metal"
        return "vulkan" if self.vulkan else "cpu"

    def describe(self) -> str:
        """Display text: the accelerator name, plus the best Vulkan GPU on a CPU-only PyTorch machine."""
        if self.kind == "cpu" and self.vulkan:
            return f"{self.name} · Vulkan GPU: {self.vulkan[0].describe()}"
        return self.name


@dataclass
class HardwareMetrics:
    timestamp: float
    cpu_percent: float
    cpu_count: int
    ram_total: int
    ram_used: int
    ram_available: int
    gpu: GpuInfo
    gpu_util: float | None = None
    vram_used: int | None = None
    vram_total: int | None = None
    worker_allocated: int | None = None
    worker_peak: int | None = None
    budget_usable: int | None = None
    loaded_models: list[dict[str, Any]] = field(default_factory=list)
    runtime_state: str = "stopped"
    # process memory (resident set sizes, bytes)
    app_rss: int | None = None
    worker_pid: int | None = None
    worker_rss: int | None = None
    worker_children_rss: int | None = None  # llama-server, OmniVoice bridge and other worker children
    # free space (bytes) of the data root and of the Hugging Face cache volume; sampled every 30 s
    disk_path: str | None = None
    disk_free: int | None = None
    disk_total: int | None = None
    hf_cache_path: str | None = None
    hf_cache_free: int | None = None
    hf_cache_total: int | None = None
    disk_low: bool = False  # either volume is below the low-space threshold


def _nearest_existing(path: Path | str) -> Path | None:
    candidate = Path(path)
    for _ in range(64):
        try:
            if candidate.exists():
                return candidate
        except OSError:
            return None
        if candidate.parent == candidate:
            return None
        candidate = candidate.parent
    return None


def disk_usage(path: Path | str) -> tuple[int, int] | None:
    """``(free, total)`` bytes of the volume holding ``path`` (its nearest existing parent); None on error."""
    candidate = _nearest_existing(path)
    if candidate is None:
        return None
    try:
        usage = shutil.disk_usage(candidate)
    except OSError:
        return None
    return int(usage.free), int(usage.total)


def _volume_id(path: Path | str) -> int | None:
    candidate = _nearest_existing(path)
    try:
        return int(os.stat(candidate).st_dev) if candidate is not None else None
    except OSError:
        return None


def sample_disks(data_root: Path | str | None = None, hf_cache: Path | str | None = None) -> dict[str, Any]:
    """Free/total bytes of the data root and the Hugging Face cache volume (blocking: call off the GUI thread)."""
    root = Path(data_root) if data_root is not None else paths.home()
    cache = Path(hf_cache) if hf_cache is not None else paths.hf_hub_cache()
    data: dict[str, Any] = {"disk_path": str(root), "hf_cache_path": str(cache),
                            "disk_volume": _volume_id(root), "hf_cache_volume": _volume_id(cache)}
    usage = disk_usage(root)
    if usage:
        data["disk_free"], data["disk_total"] = usage
    usage = disk_usage(cache)
    if usage:
        data["hf_cache_free"], data["hf_cache_total"] = usage
    return data


def process_rss(pid: int | None) -> int | None:
    if not pid:
        return None
    try:
        return int(psutil.Process(pid).memory_info().rss)
    except (psutil.Error, OSError, ValueError):
        return None


def children_rss(pid: int | None) -> int | None:
    """Sum of the resident memory of every descendant of ``pid`` (None when the process is gone)."""
    if not pid:
        return None
    try:
        children = psutil.Process(pid).children(recursive=True)
    except (psutil.Error, OSError, ValueError):
        return None
    total = 0
    for child in children:
        try:
            total += int(child.memory_info().rss)
        except (psutil.Error, OSError):  # exited between the scan and the read, or not ours to inspect
            continue
    return total


class LowDiskTracker:
    """Decides when free space crosses below the threshold; reports each crossing once.

    Low means ``free < min_free_bytes`` or ``free / total < min_free_fraction``. A volume is
    "recovered" (and can fire again) only when it is clear of the threshold by ``hysteresis``.
    """

    def __init__(self, min_free_bytes: int = LOW_DISK_BYTES, min_free_fraction: float = LOW_DISK_FRACTION,
                 hysteresis: float = 1.1) -> None:
        self.min_free_bytes = max(0, int(min_free_bytes))
        self.min_free_fraction = max(0.0, float(min_free_fraction))
        self.hysteresis = max(1.0, float(hysteresis))
        self._low: dict[str, bool] = {}

    def is_low(self, free: float, total: float | None) -> bool:
        if free < self.min_free_bytes:
            return True
        return bool(total) and (free / float(total)) < self.min_free_fraction

    def update(self, key: str, free: int | None, total: int | None) -> bool:
        """Record a sample; True exactly when ``key`` has just crossed into low space."""
        if free is None:
            return False
        was_low = self._low.get(key, False)
        if was_low:
            if not self.is_low(free / self.hysteresis, total):
                self._low[key] = False
            return False
        if self.is_low(free, total):
            self._low[key] = True
            return True
        return False

    def low(self, key: str) -> bool:
        return self._low.get(key, False)


def _setting(settings: Any, key: str, default: Any) -> Any:
    if settings is None:
        return default
    try:
        value = settings.get(key, default)
    except Exception:  # noqa: BLE001
        return default
    return default if value is None else value


def _run(args: list[str], timeout: float = 2.0) -> str:
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, **kwargs).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def detect_gpu() -> GpuInfo:
    if shutil.which("nvidia-smi"):
        out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        line = out.strip().splitlines()[0] if out.strip() else ""
        if line and "," in line:
            name, total = [part.strip() for part in line.split(",", 1)]
            try:
                return GpuInfo("cuda", name, int(float(total)) * 1024 * 1024)
            except ValueError:
                return GpuInfo("cuda", name)
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        out = _run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        match = _IOREG_MODEL.search(out)
        cores = re.search(r'"gpu-core-count" = (\d+)', out)
        name = match.group(1) if match else "Apple Silicon"
        ram = psutil.virtual_memory().total
        # Metal's recommendedMaxWorkingSetSize is ~75% of unified memory on 16-32 GB machines;
        # the worker replaces this estimate with the real value once it is up.
        return GpuInfo("mps", f"{name} GPU", int(ram * 0.75), int(cores.group(1)) if cores else None)
    gpu = GpuInfo("cpu", platform.processor() or platform.machine() or "CPU", None)
    if platform.system() in VULKAN_SYSTEMS:
        gpu.vulkan = detect_vulkan()
    return gpu


def detect_vulkan() -> list[vulkan.VulkanDevice]:
    """Vulkan GPUs (AMD/Intel on Windows and Linux) via ``vulkaninfo --summary``; [] when it is not installed."""
    try:
        return vulkan.detect(runner=_run_tool, which=shutil.which)
    except Exception:  # a broken driver stack must never block startup
        return []


def _run_tool(args: list[str], timeout: float) -> str:
    return vulkan.run_tool(args, timeout)


def sample_gpu(gpu: GpuInfo) -> tuple[float | None, int | None]:
    """Return (utilization %, memory in use) without torch."""
    if gpu.kind == "cuda":
        out = _run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"])
        if out.strip():
            try:
                util, used = [float(x.strip()) for x in out.strip().splitlines()[0].split(",")[:2]]
                return util, int(used) * 1024 * 1024
            except ValueError:
                return None, None
    if gpu.kind == "mps":
        out = _run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        util = _IOREG_UTIL.search(out)
        used = _IOREG_INUSE.search(out)
        return (float(util.group(1)) if util else None, int(used.group(1)) if used else None)
    return None, None


class HardwareManager(QObject):
    """Polls CPU/RAM and process memory every second, the GPU every two seconds and free disk
    space every 30 s (all off the GUI thread).

    Settings (optional): ``hardware.disk_interval_s`` (30), ``hardware.low_disk_bytes`` (5 GiB),
    ``hardware.low_disk_fraction`` (0.05).
    """

    hardware_telemetry_updated = Signal(object)
    low_disk = Signal(str, object)  # (path, free bytes): once per crossing below the threshold

    def __init__(self, runtime: Any | None = None, parent: QObject | None = None, interval_ms: int = 1000, *,
                 settings: Any = None, disk_interval_s: float | None = None, low_disk_bytes: int | None = None,
                 low_disk_fraction: float | None = None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.gpu = detect_gpu()
        self.cpu_count = psutil.cpu_count(logical=True) or 1
        self.latest: HardwareMetrics | None = None
        self._gpu_sample: tuple[float | None, int | None] = (None, None)
        self._disk_sample: dict[str, Any] = {}
        self._children_sample: tuple[int | None, int | None] = (None, None)  # (worker pid, children rss)
        self._tick = 0
        self._busy = False
        self._last_disk: float | None = None
        self.disk_interval_s = float(disk_interval_s if disk_interval_s is not None
                                     else _setting(settings, "hardware.disk_interval_s", DISK_INTERVAL_S))
        self.low_disk_tracker = LowDiskTracker(
            int(low_disk_bytes if low_disk_bytes is not None
                else _setting(settings, "hardware.low_disk_bytes", LOW_DISK_BYTES)),
            float(low_disk_fraction if low_disk_fraction is not None
                  else _setting(settings, "hardware.low_disk_fraction", LOW_DISK_FRACTION)))
        psutil.cpu_percent(None)  # prime the counter
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._poll)
        if runtime is not None:
            runtime.heartbeat.connect(self._on_heartbeat)

    def start(self) -> None:
        self._poll()
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    # ------------------------------------------------------------- budget
    def memory_budget(self, headroom: float = DEFAULT_HEADROOM) -> MemoryBudget:
        ram = psutil.virtual_memory().total
        beat = getattr(self.runtime, "last_heartbeat_payload", None) or {}
        budget = beat.get("budget") or {}
        if budget.get("total"):
            return MemoryBudget(int(budget["total"]), headroom, ram, beat.get("device") or self.gpu.kind)
        if self.gpu.total_memory:
            return MemoryBudget(int(self.gpu.total_memory), headroom, ram, self.gpu.kind)
        return MemoryBudget(int(ram * 0.7), headroom, ram, "cpu")

    # ------------------------------------------------------------- polling
    def _worker_pid(self) -> int | None:
        """The worker's pid, read on the GUI thread (QProcess must not be touched from the pool)."""
        try:
            pid = getattr(self.runtime, "pid", None)
        except Exception:  # noqa: BLE001 - a half-torn-down runtime client
            pid = None
        if not pid:
            beat = getattr(self.runtime, "last_heartbeat_payload", None) or {}
            pid = beat.get("pid") if getattr(self.runtime, "state", "stopped") not in ("stopped", "crashed") else None
        try:
            return int(pid) if pid else None
        except (TypeError, ValueError):
            return None

    def _poll(self) -> None:
        if self._busy:
            return
        self._busy = True
        sample_gpu_now = self._tick % 2 == 0
        sample_children_now = self._tick % CHILDREN_EVERY_N_POLLS == 0
        self._tick += 1
        now = time.monotonic()
        sample_disk_now = self._last_disk is None or now - self._last_disk >= self.disk_interval_s
        if sample_disk_now:
            self._last_disk = now
        from noelle.app.services.task_runner import runner

        runner().submit(self._sample, sample_gpu_now, self._worker_pid(), sample_disk_now, sample_children_now,
                        on_result=self._publish, on_finished=lambda: setattr(self, "_busy", False))

    def _sample(self, sample_gpu_now: bool, worker_pid: int | None = None, sample_disk_now: bool = False,
                sample_children_now: bool = True) -> dict[str, Any]:
        vm = psutil.virtual_memory()
        data: dict[str, Any] = {
            "cpu_percent": psutil.cpu_percent(None),
            "ram_total": vm.total,
            "ram_used": vm.total - vm.available,
            "ram_available": vm.available,
            "app_rss": process_rss(os.getpid()),
            "worker_pid": worker_pid,
        }
        if worker_pid:
            data["worker_rss"] = process_rss(worker_pid)
            if sample_children_now:
                data["worker_children_rss"] = children_rss(worker_pid)
        if sample_gpu_now:
            data["gpu_sample"] = sample_gpu(self.gpu)
        if sample_disk_now:
            try:
                data["disk_sample"] = sample_disks()
            except Exception:  # noqa: BLE001 - telemetry must never break polling
                data["disk_sample"] = {}
        return data

    def _check_low_disk(self, disk: dict[str, Any]) -> None:
        seen: set[int] = set()
        for prefix in ("disk", "hf_cache"):
            path, free, total = disk.get(f"{prefix}_path"), disk.get(f"{prefix}_free"), disk.get(f"{prefix}_total")
            if path is None or free is None:
                continue
            volume = disk.get(f"{prefix}_volume")
            if volume is not None:
                if volume in seen:  # the cache lives on the data root's volume: report it once
                    continue
                seen.add(volume)
            if self.low_disk_tracker.update(prefix, free, total):
                log.warning("low disk space: %.1f GB free of %.1f GB on %s", free / GB, (total or 0) / GB, path)
                self.low_disk.emit(str(path), int(free))

    def _publish(self, data: dict[str, Any]) -> None:
        if "gpu_sample" in data:
            self._gpu_sample = data["gpu_sample"]
        if "disk_sample" in data:
            self._disk_sample = dict(data["disk_sample"] or {})
            self._check_low_disk(self._disk_sample)
        beat = getattr(self.runtime, "last_heartbeat_payload", None) or {}
        memory = beat.get("memory") or {}
        budget = beat.get("budget") or {}
        util, used = self._gpu_sample
        vram_total = memory.get("total") or self.gpu.total_memory
        worker_pid = data.get("worker_pid")
        if "worker_children_rss" in data:
            self._children_sample = (worker_pid, data["worker_children_rss"])
        children_pid, children = self._children_sample
        worker_rss = data.get("worker_rss")
        if worker_rss is None and worker_pid and beat.get("pid") == worker_pid:
            worker_rss = memory.get("process_rss")
        disk = self._disk_sample
        metrics = HardwareMetrics(
            timestamp=time.time(),
            cpu_percent=float(data["cpu_percent"]),
            cpu_count=self.cpu_count,
            ram_total=int(data["ram_total"]),
            ram_used=int(data["ram_used"]),
            ram_available=int(data["ram_available"]),
            gpu=self.gpu,
            gpu_util=util,
            vram_used=used if used is not None else memory.get("allocated"),
            vram_total=vram_total,
            worker_allocated=memory.get("allocated"),
            worker_peak=memory.get("peak"),
            budget_usable=budget.get("usable"),
            loaded_models=list(beat.get("loaded") or []),
            runtime_state=getattr(self.runtime, "state", "stopped"),
            app_rss=data.get("app_rss"),
            worker_pid=worker_pid,
            worker_rss=worker_rss,
            worker_children_rss=children if (worker_pid and children_pid == worker_pid) else None,
            disk_path=disk.get("disk_path"),
            disk_free=disk.get("disk_free"),
            disk_total=disk.get("disk_total"),
            hf_cache_path=disk.get("hf_cache_path"),
            hf_cache_free=disk.get("hf_cache_free"),
            hf_cache_total=disk.get("hf_cache_total"),
            disk_low=self.low_disk_tracker.low("disk") or self.low_disk_tracker.low("hf_cache"),
        )
        self.latest = metrics
        self.hardware_telemetry_updated.emit(metrics)

    def _on_heartbeat(self, payload: dict[str, Any]) -> None:
        memory = payload.get("memory") or {}
        if payload.get("device") == "mps" and memory.get("total"):
            self.gpu.total_memory = int(memory["total"])
        if payload.get("device") == "cuda" and memory.get("total"):
            self.gpu.total_memory = int(memory["total"])


def probe_profile(headroom: float = DEFAULT_HEADROOM, backends: dict[str, bool] | None = None) -> Any:
    """Hardware profile for the advisor without a running worker (CLI, MCP server, tests).

    Uses the same fallbacks as :meth:`HardwareManager.memory_budget` when no worker heartbeat exists.
    """
    from noelle.runtime import advisor, capabilities

    gpu = detect_gpu()
    ram = psutil.virtual_memory().total
    if gpu.total_memory:
        budget = MemoryBudget(int(gpu.total_memory), headroom, ram, gpu.kind)
    else:
        budget = MemoryBudget(int(ram * 0.7), headroom, ram, "cpu")
    found = dict(backends if backends is not None else capabilities.detect_backends_cached())
    if backends is None and gpu.vulkan:
        found["vulkan"] = True  # a Vulkan GPU llama.cpp can offload GGUF layers to
    return advisor.HardwareProfile(budget.device, gpu.name, budget, found,
                                   advisor.memory_bandwidth(gpu.name, budget.device))


def describe_gb(value: int | None) -> str:
    return "—" if value is None else f"{value / GB:.1f} GB"
