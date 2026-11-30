"""Multi-GPU (DDP) helpers: torch-free CUDA discovery, ``accelerate launch`` commands, rank context.

Only command construction, configuration and plan math can be tested without GPUs; the DDP
runtime itself (NCCL, process groups) is exercised by real multi-GPU machines.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class DistributedContext:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


def _env_int(environ: Mapping[str, str], name: str, default: int) -> int:
    try:
        return int(str(environ.get(name, default)).strip())
    except (TypeError, ValueError):
        return default


def distributed_context(environ: Mapping[str, str] | None = None) -> DistributedContext:
    """Rank information exported by ``accelerate launch``/``torchrun`` (single process otherwise)."""
    environ = os.environ if environ is None else environ
    world = max(_env_int(environ, "WORLD_SIZE", 1), 1)
    rank = max(_env_int(environ, "RANK", 0), 0)
    local_rank = max(_env_int(environ, "LOCAL_RANK", rank), 0)
    return DistributedContext(rank=rank, local_rank=local_rank, world_size=world)


@dataclass(frozen=True)
class CudaGpu:
    index: int
    name: str
    total_memory: int  # bytes


def parse_nvidia_smi(output: str, visible: str | None = None) -> list[CudaGpu]:
    """Parse ``nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits``."""
    gpus: list[CudaGpu] = []
    for line in output.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            gpus.append(CudaGpu(int(parts[0]), ",".join(parts[1:-1]), int(float(parts[-1])) * 1024 * 1024))
        except ValueError:
            continue
    if visible is not None and visible.strip() != "":
        order: list[int] = []
        for item in visible.split(","):
            try:
                order.append(int(item.strip()))
            except ValueError:
                return gpus  # UUID-style masks: keep the physical list
        by_index = {gpu.index: gpu for gpu in gpus}
        gpus = [CudaGpu(position, by_index[index].name, by_index[index].total_memory)
                for position, index in enumerate(order) if index in by_index]
    return gpus


def list_cuda_gpus(run: Callable[[list[str]], str] | None = None) -> list[CudaGpu]:
    """CUDA GPUs visible to training, via ``nvidia-smi`` (never imports torch: safe in the shell)."""
    executable = shutil.which("nvidia-smi")
    if run is None and not executable:
        return []

    def default_run(args: list[str]) -> str:
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL,
                                  **kwargs).stdout
        except (OSError, subprocess.SubprocessError):
            return ""

    output = (run or default_run)([executable or "nvidia-smi", "--query-gpu=index,name,memory.total",
                                   "--format=csv,noheader,nounits"])
    return parse_nvidia_smi(output, os.environ.get("CUDA_VISIBLE_DEVICES"))


def select_gpu_ids(num_gpus: int, gpu_ids: Sequence[int] | None = None) -> list[int]:
    return list(gpu_ids) if gpu_ids else list(range(max(int(num_gpus), 1)))


def multi_gpu_problem(*, platform_name: str | None = None, frozen: bool | None = None,
                      python: str | None = None, available: int | None = None, requested: int = 2) -> str | None:
    """Why DDP cannot be launched here, or ``None``."""
    platform_name = sys.platform if platform_name is None else platform_name
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if platform_name == "win32":
        return "Multi-GPU training is not supported on Windows (no NCCL backend); set GPUs to 1."
    if platform_name == "darwin":
        return "Multi-GPU training needs NVIDIA CUDA GPUs; set GPUs to 1."
    if frozen and not python:
        return ("Multi-GPU training needs a training environment with accelerate: create one with the training "
                "profile and select it in Training environment.")
    if available is not None and available < requested:
        return f"The run asks for {requested} GPUs but only {available} CUDA GPU(s) are available."
    return None


def accelerate_command(python: str, run_id: str, config_path: str | Path, gpu_ids: Sequence[int], *,
                       mixed_precision: str = "no") -> list[str]:
    """``accelerate launch`` one ``noelle train-worker`` per GPU (DDP on a single machine).

    Port 0 lets accelerate pick a free rendezvous port, so concurrent apps never collide. Precision is
    left to TrainingArguments (bf16/fp16), which sets accelerate's mixed precision itself.
    """
    ids = [int(index) for index in gpu_ids]
    return [python, "-m", "accelerate.commands.launch", "--multi_gpu", "--num_processes", str(len(ids)),
            "--num_machines", "1", "--gpu_ids", ",".join(str(index) for index in ids),
            "--mixed_precision", mixed_precision, "--dynamo_backend", "no", "--main_process_port", "0",
            "--module", "noelle", "train-worker", "--run-id", run_id, "--config", str(config_path)]


class RankStore:
    """Read-through view of the training store for non-zero DDP ranks: rank 0 owns every write."""

    _WRITES = frozenset({"update", "add_metric", "add_checkpoint", "create", "delete"})

    def __init__(self, store: Any) -> None:
        self._store = store

    def __getattr__(self, name: str) -> Any:
        if name in self._WRITES:
            return lambda *args, **kwargs: None
        return getattr(self._store, name)


def should_stop(stop_event: Any, world_size: int) -> bool:
    """Agree on stopping across ranks (all-reduce MAX) so every replica stops at the same step."""
    try:
        local = bool(stop_event.is_set())
    except AttributeError:
        local = False
    if world_size <= 1:
        return local
    try:
        import torch
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            return local
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
        flag = torch.tensor([1.0 if local else 0.0], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item() > 0)
    except Exception:  # noqa: BLE001 - never let the stop check crash a training step
        return local


def parent_alive(pid: int) -> bool:
    try:
        import psutil

        return bool(psutil.pid_exists(pid))
    except Exception:  # noqa: BLE001
        return True
