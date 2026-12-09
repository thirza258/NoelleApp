"""Device selection, dtype policy and memory accounting for the worker.

Imports torch, so it must only be used inside worker processes.

PyTorch devices are ``cuda``, ``mps`` and ``cpu``. On AMD/Intel machines without CUDA or Metal
a Vulkan GPU may still exist: :func:`vulkan_devices` lists it (from ``vulkaninfo``) and
:func:`llama_cpp_backend` turns that into a hint for llama.cpp, whose Vulkan build can offload
GGUF layers to it. The PyTorch device is never changed by it.
"""

from __future__ import annotations

import gc
import os
import platform
import shutil
import subprocess
import sys
from functools import lru_cache
from typing import Any

import psutil

from noelle.runtime.preflight import DEFAULT_HEADROOM, GB, MemoryBudget


def _torch() -> Any:
    import torch
    return torch


def resolve_device(preference: str | None = "auto") -> str:
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return "cpu"
    try:
        torch = _torch()
        cuda = torch.cuda.is_available()
        mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    except Exception:
        cuda = mps = False
    if pref in ("cuda", "gpu") and cuda:
        return "cuda"
    if pref in ("mps", "metal") and mps:
        return "mps"
    if pref == "cpu":
        return "cpu"
    if cuda:
        return "cuda"
    if mps:
        return "mps"
    return "cpu"


@lru_cache(maxsize=4)
def device_name(device: str) -> str:
    if device == "cuda":
        try:
            return _torch().cuda.get_device_name(0)
        except Exception:
            return "NVIDIA GPU"
    if device == "mps":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=2).stdout.strip()
            return f"{out} GPU" if out else "Apple Silicon GPU"
        except (OSError, subprocess.SubprocessError):
            return "Apple Silicon GPU"
    return platform.processor() or platform.machine() or "CPU"


def torch_dtype(device: str, precision: str | None) -> Any:
    torch = _torch()
    precision = (precision or "auto").lower()
    if precision == "fp32":
        return torch.float32
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16 if device != "cpu" else torch.float32
    if precision == "auto":
        if device == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device == "mps":
            return torch.float16
        return torch.float32
    # quantized precisions compute in half precision on accelerators
    return torch.float16 if device != "cpu" else torch.float32


def _memory_info(device: str) -> tuple[int, int]:
    """``(free, total)`` accelerator memory using APIs available on torch 2.4 as well as newer ones.

    ``torch.accelerator`` only exists from torch 2.5, while Noelle supports 2.4, so the
    backend-specific functions are preferred and the unified API is only a fallback.
    """
    torch = _torch()
    if device == "cuda":
        mem_get_info = getattr(torch.cuda, "mem_get_info", None)
        if mem_get_info is not None:
            free, total = mem_get_info()
            return int(free), int(total)
    elif device == "mps":
        recommended = getattr(torch.mps, "recommended_max_memory", None)
        driver = getattr(torch.mps, "driver_allocated_memory", None)
        if recommended is not None and driver is not None:
            total = int(recommended())
            return max(total - int(driver()), 0), total
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None:
        free, total = accelerator.get_memory_info()
        return int(free), int(total)
    raise RuntimeError(f"memory information is unavailable for device '{device}'")


def _allocator_stats(device: str) -> tuple[int, int]:
    """``(allocated, peak)`` bytes held by live tensors in this process."""
    torch = _torch()
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None:
        return int(accelerator.memory_allocated()), int(accelerator.max_memory_allocated())
    if device == "cuda":
        return int(torch.cuda.memory_allocated()), int(torch.cuda.max_memory_allocated())
    return int(torch.mps.current_allocated_memory()), int(torch.mps.driver_allocated_memory())


def memory_snapshot(device: str) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    snap: dict[str, Any] = {
        "device": device,
        "device_name": device_name(device),
        "system_total": vm.total,
        "system_available": vm.available,
        "process_rss": psutil.Process().memory_info().rss,
    }
    try:
        if device in ("cuda", "mps"):
            torch = _torch()
            free, total = _memory_info(device)
            allocated, peak = _allocator_stats(device)
            snap.update(total=total, free=free, allocated=allocated, peak=peak)
            if device == "cuda":
                snap["reserved"] = int(torch.cuda.memory_reserved())
            else:
                snap["reserved"] = int(torch.mps.driver_allocated_memory())
        else:
            snap.update(total=vm.total, free=vm.available, allocated=snap["process_rss"], peak=snap["process_rss"],
                        reserved=snap["process_rss"])
    except Exception as exc:  # telemetry must never take the worker down
        snap["error"] = str(exc)
    return snap


def memory_budget(device: str, override_gb: float | None = None, headroom: float = DEFAULT_HEADROOM) -> MemoryBudget:
    env_override = os.environ.get("NOELLE_MEMORY_BUDGET_GB")
    if env_override:
        override_gb = float(env_override)
    system_ram = psutil.virtual_memory().total
    if override_gb:
        return MemoryBudget(int(override_gb * GB), headroom, system_ram, device)
    if device in ("cuda", "mps"):
        try:
            _, total = _memory_info(device)
            return MemoryBudget(int(total), headroom, system_ram, device)
        except Exception:
            pass
    return MemoryBudget(int(psutil.virtual_memory().available), headroom, system_ram, device)


def free_bytes(device: str) -> int:
    if device in ("cuda", "mps"):
        try:
            free, _ = _memory_info(device)
            return int(free)
        except Exception:
            pass
    return int(psutil.virtual_memory().available)


def reset_peak(device: str) -> None:
    if device in ("cuda", "mps"):
        try:
            torch = _torch()
            accelerator = getattr(torch, "accelerator", None)
            if accelerator is not None:
                accelerator.reset_peak_memory_stats()
            elif device == "cuda":
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def peak_bytes(device: str) -> int | None:
    if device in ("cuda", "mps"):
        try:
            return _allocator_stats(device)[1]
        except Exception:
            return None
    return psutil.Process().memory_info().rss


def synchronize(device: str) -> None:
    try:
        torch = _torch()
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
    except Exception:
        pass


def empty_cache(device: str | None = None) -> None:
    """Return freed blocks to the driver: ``gc.collect()`` then the backend's cache flush (torch and MLX)."""
    gc.collect()
    try:
        torch = _torch()
        if torch.cuda.is_available() and device in (None, "cuda"):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        if torch.backends.mps.is_available() and device in (None, "mps"):
            torch.mps.empty_cache()
    except Exception:
        pass
    _clear_mlx_cache()


def _clear_mlx_cache() -> None:
    """Flush MLX's Metal buffer cache, only when MLX is already in use (never imports it)."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return
    try:
        clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        if clear is not None:
            clear()
    except Exception:
        pass


def mlx_active_bytes() -> int | None:
    """Bytes held by live MLX arrays, or None when MLX is not in use."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return None
    try:
        getter = getattr(mx, "get_active_memory", None) or getattr(getattr(mx, "metal", None), "get_active_memory")
        return int(getter())
    except Exception:
        return None


def allocated_bytes(device: str | None) -> int | None:
    """Memory held by this process's tensors right now: the accelerator allocator (plus MLX) on GPUs,
    the process RSS on CPU. None when it cannot be measured; callers must not guess."""
    total: int | None = None
    if device in ("cuda", "mps"):
        try:
            total = _allocator_stats(device)[0]
        except Exception:
            total = None
    elif device is not None:
        try:
            total = int(psutil.Process().memory_info().rss)
        except Exception:
            total = None
    mlx = mlx_active_bytes()
    if mlx is not None and device != "cpu":
        total = (total or 0) + mlx
    return total


_OOM_MARKERS = (
    "out of memory",  # CUDA / MPS / generic allocators
    "insufficient memory",  # MLX Metal: "Command buffer execution failed: Insufficient Memory"
    "kiogpucommandbuffercallbackerroroutofmemory",  # Metal's error name
    "[metal::malloc]",  # MLX refusing an allocation larger than the device allows
    "failed to allocate memory",
)


def is_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is a memory exhaustion error (torch CUDA/MPS, MLX Metal, Python ``MemoryError``)."""
    if isinstance(exc, MemoryError):
        return True
    torch = sys.modules.get("torch")  # a torch OOM can only come from an imported torch
    oom_type = getattr(torch, "OutOfMemoryError", None) if torch is not None else None
    if isinstance(oom_type, type) and isinstance(exc, oom_type):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in _OOM_MARKERS)


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


@lru_cache(maxsize=1)
def vulkan_devices() -> tuple[dict[str, Any], ...]:
    """Vulkan GPUs of this machine (Windows and Linux; best first), probed once per process."""
    if platform.system() not in ("Linux", "Windows"):
        return ()
    from noelle.runtime import vulkan

    try:
        return tuple(device.to_dict() for device in vulkan.detect(which=shutil.which))
    except Exception:  # telemetry must never take the worker down
        return ()


def llama_cpp_backend(device: str) -> str:
    """The llama.cpp GPU backend for a PyTorch device: cuda, metal, vulkan (a Vulkan GPU on a CPU device) or cpu."""
    if device == "cuda":
        return "cuda"
    if device == "mps":
        return "metal"
    return "vulkan" if vulkan_devices() else "cpu"


def runtime_info() -> dict[str, Any]:
    torch = _torch()
    mps_backend = getattr(torch.backends, "mps", None)
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(mps_backend and mps_backend.is_available()),
        "apple_silicon": is_apple_silicon(),
        "python": platform.python_version(),
    }
    if not info["cuda_available"] and not info["mps_available"]:
        gpus = vulkan_devices()
        if gpus:
            info["vulkan"] = [dict(gpu) for gpu in gpus]
        info["llama_backend"] = "vulkan" if gpus else "cpu"
    else:
        info["llama_backend"] = "cuda" if info["cuda_available"] else "metal"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["cuda"] = {
            "name": props.name,
            "total_memory": props.total_memory,
            "capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
        }
    return info
