"""Hardware snapshot for the training planner (no Qt imports: used by the training worker)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from noelle import paths
from noelle.runtime import devices
from noelle.training.config import HardwareInfo


def _free_disk(path: Path) -> int:
    try:
        return int(shutil.disk_usage(path).free)
    except OSError:
        return 0


def _cuda_memory() -> tuple[int, ...]:
    """Total memory of every visible CUDA GPU (the planner checks DDP against the smallest one)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return ()
        return tuple(int(torch.cuda.get_device_properties(index).total_memory)
                     for index in range(torch.cuda.device_count()))
    except Exception:  # noqa: BLE001
        return ()


def hardware_info() -> HardwareInfo:
    device = devices.resolve_device("auto")
    budget = devices.memory_budget(device, None, 0.0)
    snap = devices.memory_snapshot(device)
    gpu_name = str(snap.get("device_name") or devices.device_name(device))
    gpu_memory = _cuda_memory() if device == "cuda" else ()
    return HardwareInfo(device=device, gpu_name=gpu_name,
                        vram_total_bytes=int(budget.total_bytes if device in ("cuda", "mps") else 0),
                        vram_usable_bytes=int(budget.usable_bytes if device in ("cuda", "mps") else 0),
                        ram_total_bytes=int(budget.system_ram_bytes or 0),
                        disk_free_bytes=_free_disk(paths.home()), gpu_count=len(gpu_memory),
                        gpu_memory=gpu_memory)

DISK_MARGIN = 1.1  # the plan's estimate plus 10%: checkpoints and the final save must all fit


def disk_shortfall(needed_bytes: int, free_bytes: int, *, margin: float = DISK_MARGIN) -> str | None:
    """A user-facing refusal when ``free_bytes`` < ``needed_bytes`` × ``margin``; None when it fits.

    An unknown free space (0, e.g. the disk could not be queried) or estimate never blocks a run.
    """
    if needed_bytes <= 0 or free_bytes <= 0:
        return None
    required = int(needed_bytes * margin)
    if free_bytes >= required:
        return None
    return (f"Not enough disk space for this training run: it needs about {required / 1e9:.1f} GB "
            f"(checkpoints and the final model, plus 10%) but only {free_bytes / 1e9:.1f} GB is free in "
            f"{paths.home()}. Free some space or keep fewer checkpoints (save_total_limit), then start again.")


def disk_problem(plan: Any, hardware: Any) -> str | None:
    """:func:`disk_shortfall` for a :class:`~noelle.training.config.TrainingPlan` on this hardware."""
    return disk_shortfall(int(getattr(plan, "disk_bytes", 0) or 0), int(getattr(hardware, "disk_free_bytes", 0) or 0))
