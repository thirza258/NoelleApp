"""Process memory, disk telemetry and low-disk crossings in the hardware manager (psutil mocked)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest

from noelle.app.services import hardware_manager as hm

GB = 1024**3


class _Runtime:
    def __init__(self, pid: int | None = 5000, payload: dict[str, Any] | None = None) -> None:
        self.pid = pid
        self.state = "ready"
        self.last_heartbeat_payload = payload or {}
        self.heartbeat = SimpleNamespace(connect=lambda fn: None)


class _FakeProcess:
    rss = {os.getpid(): 300 * 1024**2, 5000: 2 * GB, 6001: 500 * 1024**2, 6002: 100 * 1024**2}
    tree = {5000: [6001, 6002]}

    def __init__(self, pid: int | None = None) -> None:
        self.pid = os.getpid() if pid is None else pid
        if self.pid not in self.rss:
            raise psutil.NoSuchProcess(self.pid)

    def memory_info(self) -> Any:
        if self.pid == 6002 and getattr(_FakeProcess, "child_gone", False):
            raise psutil.NoSuchProcess(self.pid)
        return SimpleNamespace(rss=self.rss[self.pid])

    def children(self, recursive: bool = False) -> list[_FakeProcess]:
        assert recursive
        return [_FakeProcess(pid) for pid in self.tree.get(self.pid, [])]


@pytest.fixture()
def manager(qapp: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(hm, "detect_gpu", lambda: hm.GpuInfo("cpu", "CPU", None))
    monkeypatch.setattr(hm.psutil, "Process", _FakeProcess)
    _FakeProcess.child_gone = False
    return hm.HardwareManager(_Runtime())


def test_sample_reports_app_worker_and_children_rss(manager: Any) -> None:
    data = manager._sample(False, 5000, False, True)
    assert data["app_rss"] == 300 * 1024**2
    assert data["worker_pid"] == 5000 and data["worker_rss"] == 2 * GB
    assert data["worker_children_rss"] == 600 * 1024**2
    _FakeProcess.child_gone = True  # a child exits between the scan and the read
    assert manager._sample(False, 5000, False, True)["worker_children_rss"] == 500 * 1024**2
    assert hm.process_rss(424242) is None and hm.children_rss(None) is None


def test_publish_exposes_memory_and_disk_fields(manager: Any, monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:
    seen: list[Any] = []
    manager.hardware_telemetry_updated.connect(seen.append)
    monkeypatch.setattr(hm, "disk_usage", lambda path: (200 * GB, 500 * GB))
    data = manager._sample(False, manager._worker_pid(), True, True)
    assert {"disk_path", "disk_free", "disk_total", "hf_cache_path", "hf_cache_free"} <= set(data["disk_sample"])
    manager._publish(data)
    metrics = seen[-1]
    assert metrics.app_rss == 300 * 1024**2 and metrics.worker_rss == 2 * GB
    assert metrics.worker_children_rss == 600 * 1024**2 and metrics.worker_pid == 5000
    assert metrics.disk_free == 200 * GB and metrics.disk_total == 500 * GB
    assert metrics.hf_cache_free == 200 * GB and not metrics.disk_low
    # the disk numbers are kept between the 30 s samples
    manager._publish(manager._sample(False, 5000, False, False))
    assert seen[-1].disk_free == 200 * GB and seen[-1].worker_children_rss == 600 * 1024**2


def test_worker_rss_falls_back_to_heartbeat(qapp: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hm, "detect_gpu", lambda: hm.GpuInfo("cpu", "CPU", None))
    runtime = _Runtime(pid=None, payload={"pid": 7777, "memory": {"process_rss": 123}})
    manager = hm.HardwareManager(runtime)
    assert manager._worker_pid() == 7777  # pid from the heartbeat while the runtime is up
    manager._publish({"cpu_percent": 1.0, "ram_total": 1, "ram_used": 1, "ram_available": 0,
                      "worker_pid": 7777, "worker_rss": None})
    assert manager.latest.worker_rss == 123
    runtime.state = "stopped"
    assert manager._worker_pid() is None


def test_low_disk_fires_once_per_crossing(manager: Any) -> None:
    events: list[tuple[str, int]] = []
    manager.low_disk.connect(lambda path, free: events.append((path, free)))
    total = 1000 * GB

    def publish(free: int, cache_free: int | None = None, same_volume: bool = True) -> None:
        disk = {"disk_path": "/data", "disk_free": free, "disk_total": total, "disk_volume": 1,
                "hf_cache_path": "/cache", "hf_cache_free": free if cache_free is None else cache_free,
                "hf_cache_total": total, "hf_cache_volume": 1 if same_volume else 2}
        manager._publish({"cpu_percent": 1.0, "ram_total": 1, "ram_used": 1, "ram_available": 0,
                          "disk_sample": disk})

    publish(100 * GB)
    assert events == []
    publish(4 * GB)  # below 5 GB
    assert events == [("/data", 4 * GB)] and manager.latest.disk_low
    publish(3 * GB)
    publish(int(5.2 * GB))  # above the threshold but inside the hysteresis band: still low
    assert len(events) == 1 and manager.latest.disk_low
    publish(100 * GB)  # recovered (clear of both 5 GB and 5 % by the hysteresis margin)
    assert not manager.latest.disk_low
    publish(2 * GB)  # second crossing
    assert len(events) == 2
    publish(100 * GB, cache_free=1 * GB, same_volume=False)  # the cache lives on another, full volume
    assert events[-1] == ("/cache", 1 * GB) and manager.latest.disk_low


def test_low_disk_tracker_rules() -> None:
    tracker = hm.LowDiskTracker(min_free_bytes=5 * GB, min_free_fraction=0.05)
    assert tracker.is_low(4 * GB, 1000 * GB)
    assert tracker.is_low(40 * GB, 1000 * GB)  # 4 % of the volume
    assert not tracker.is_low(60 * GB, 1000 * GB)
    assert not tracker.update("x", None, None)


def test_settings_configure_thresholds(qapp: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hm, "detect_gpu", lambda: hm.GpuInfo("cpu", "CPU", None))

    class Settings(dict):
        def get(self, key: str, default: Any = None) -> Any:
            return super().get(key, default)

    manager = hm.HardwareManager(None, settings=Settings({"hardware.low_disk_bytes": GB,
                                                          "hardware.low_disk_fraction": 0.01,
                                                          "hardware.disk_interval_s": 60}))
    assert manager.low_disk_tracker.min_free_bytes == GB and manager.low_disk_tracker.min_free_fraction == 0.01
    assert manager.disk_interval_s == 60


def test_sample_disks_walks_up_to_an_existing_folder(tmp_path: Path) -> None:
    data = hm.sample_disks(tmp_path / "missing" / "deeper", tmp_path)
    assert data["disk_free"] > 0 and data["disk_total"] >= data["disk_free"]
    assert data["disk_volume"] == data["hf_cache_volume"]
    assert hm.disk_usage(tmp_path) is not None
