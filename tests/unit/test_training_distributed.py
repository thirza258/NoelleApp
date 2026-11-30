"""Multi-GPU (DDP): accelerate launch commands, launch guards and per-GPU plan math.

Only command construction, configuration and plan math are testable without GPUs.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from noelle.training import distributed
from noelle.training.config import (
    ConfigError,
    DatasetConfig,
    HardwareInfo,
    ModelConfig,
    TrainingConfig,
    TrainingParams,
    estimate_plan,
)
from noelle.training.store import TrainingStore

GB = 10**9


def _config(tmp_path: Path, gpus: int = 1, **params: Any) -> TrainingConfig:
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(json.dumps({"instruction": "Hi", "output": "Hello"}) + "\n", encoding="utf-8")
    return TrainingConfig(name="ddp", output_name="ddp-run", mode="lora", model=ModelConfig(id="org/model"),
                          dataset=DatasetConfig(path=str(dataset), max_seq_length=1024),
                          params=TrainingParams(num_gpus=gpus, batch_size=2, gradient_accumulation_steps=4, **params))


def _hardware(count: int, memory: tuple[int, ...] | None = None) -> HardwareInfo:
    memory = memory or tuple(24 * GB for _ in range(count))
    return HardwareInfo(device="cuda", gpu_name="RTX", vram_total_bytes=memory[0], vram_usable_bytes=int(memory[0] * 0.9),
                        ram_total_bytes=256 * GB, gpu_count=count, gpu_memory=memory)


@pytest.mark.parametrize("gpus", [2, 4])
def test_accelerate_launch_command(gpus: int, tmp_path: Path) -> None:
    ids = list(range(gpus))
    command = distributed.accelerate_command("/env/bin/python", "run-1", tmp_path / "config.json", ids)
    assert command == ["/env/bin/python", "-m", "accelerate.commands.launch", "--multi_gpu",
                       "--num_processes", str(gpus), "--num_machines", "1", "--gpu_ids", ",".join(map(str, ids)),
                       "--mixed_precision", "no", "--dynamo_backend", "no", "--main_process_port", "0",
                       "--module", "noelle", "train-worker", "--run-id", "run-1", "--config",
                       str(tmp_path / "config.json")]


def test_accelerate_parses_the_command(tmp_path: Path) -> None:
    pytest.importorskip("accelerate")
    from accelerate.commands.launch import launch_command_parser

    command = distributed.accelerate_command(sys.executable, "run-2", tmp_path / "c.json", [1, 3])
    args = launch_command_parser().parse_args(command[3:])
    assert args.multi_gpu and args.num_processes == 2 and args.gpu_ids == "1,3" and args.module
    assert args.training_script == "noelle"
    assert args.training_script_args == ["train-worker", "--run-id", "run-2", "--config", str(tmp_path / "c.json")]


@pytest.mark.parametrize("gpus", [2, 4])
def test_plan_per_gpu_memory_and_effective_batch(gpus: int, tmp_path: Path) -> None:
    kwargs = {"param_count": 7 * GB, "dataset_samples": 1600, "dataset_avg_tokens": 256}
    single = estimate_plan(_config(tmp_path, 1), _hardware(gpus), **kwargs)
    multi = estimate_plan(_config(tmp_path, gpus), _hardware(gpus), **kwargs)
    assert multi.num_gpus == gpus
    assert multi.effective_batch == 2 * 4 * gpus == _config(tmp_path, gpus).effective_batch
    assert multi.expected_steps == single.expected_steps // gpus == 1600 // (8 * gpus) * 3
    trainable = 7 * GB * min(16 / 64 * 0.02, 0.05)
    # DDP replicates the model: per-GPU memory is the single-GPU estimate plus the gradient buckets.
    assert multi.estimated_vram_bytes == single.estimated_vram_bytes + int(trainable * 4)
    assert multi.total_vram_bytes == multi.estimated_vram_bytes * gpus
    assert multi.estimated_seconds < single.estimated_seconds
    assert any(f"DDP across {gpus} GPUs" in note for note in multi.notes)


def test_plan_checks_the_smallest_selected_gpu_and_gpu_count(tmp_path: Path) -> None:
    config = _config(tmp_path, 2)
    config.params.gpu_ids = [0, 1]
    kwargs = {"param_count": 7 * GB, "dataset_samples": 100, "dataset_avg_tokens": 256}
    roomy = estimate_plan(config, _hardware(2, (80 * GB, 80 * GB)), **kwargs)
    tight = estimate_plan(config, _hardware(2, (80 * GB, 12 * GB)), **kwargs)
    assert roomy.risk == "SAFE" and tight.risk in ("HIGH RISK", "UNSUPPORTED")
    config.params.num_gpus = 4
    config.params.gpu_ids = []
    missing = estimate_plan(config, _hardware(2), **kwargs)
    assert missing.risk == "UNSUPPORTED" and any("Only 2 CUDA GPU(s)" in note for note in missing.notes)
    cpu = estimate_plan(config, HardwareInfo(device="cpu"), **kwargs)
    assert cpu.risk == "UNSUPPORTED"


def test_gpu_config_validation(tmp_path: Path) -> None:
    config = _config(tmp_path, 2)
    config.params.gpu_ids = [0]
    with pytest.raises(ConfigError, match="one GPU index per selected GPU"):
        config.validate()
    config.params.gpu_ids = [1, 1]
    with pytest.raises(ConfigError, match="unique"):
        config.validate()
    config.params.gpu_ids = [2, 3]
    config.validate()
    restored = TrainingConfig.from_dict({**config.to_dict(), "training": {**config.to_dict()["params"],
                                                                         "gpu_ids": "2, 3"}})
    assert restored.params.gpu_ids == [2, 3] and restored.world_size == 2


@pytest.mark.parametrize("platform_name, frozen, python, fragment", [
    ("win32", False, "/py", "Windows"),
    ("darwin", False, "/py", "NVIDIA CUDA"),
    ("linux", True, None, "training environment"),
])
def test_multi_gpu_launch_guards(platform_name: str, frozen: bool, python: str | None, fragment: str) -> None:
    problem = distributed.multi_gpu_problem(platform_name=platform_name, frozen=frozen, python=python)
    assert problem and fragment in problem
    assert distributed.multi_gpu_problem(platform_name="linux", frozen=False, python="/py") is None
    assert "only 1" in str(distributed.multi_gpu_problem(platform_name="linux", frozen=False, python="/py",
                                                         available=1, requested=2))


def test_nvidia_smi_parsing_respects_visible_devices() -> None:
    output = "0, NVIDIA A100-SXM4-80GB, 81920\n1, NVIDIA RTX 4090, 24564\n2, NVIDIA RTX 4090, 24564\n"
    gpus = distributed.parse_nvidia_smi(output)
    assert [gpu.index for gpu in gpus] == [0, 1, 2] and gpus[0].total_memory == 81920 * 1024 * 1024
    visible = distributed.parse_nvidia_smi(output, "2,0")
    assert [(gpu.index, gpu.name) for gpu in visible] == [(0, "NVIDIA RTX 4090"), (1, "NVIDIA A100-SXM4-80GB")]
    assert distributed.list_cuda_gpus(run=lambda _args: output)[1].name == "NVIDIA RTX 4090"


def test_rank_context_and_rank_store(tmp_path: Path) -> None:
    context = distributed.distributed_context({"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "2"})
    assert context.distributed and not context.is_main and context.local_rank == 1
    assert distributed.distributed_context({}).is_main
    store = TrainingStore(tmp_path / "training.db")
    run = store.create(_config(tmp_path))
    view = distributed.RankStore(store)
    view.update(run["id"], status="failed")
    view.add_metric(run["id"], {"step": 1, "loss": 1.0})
    assert store.get(run["id"])["status"] == "preparing" and store.metrics(run["id"]) == []
    assert view.run_dir(run["id"]) == store.run_dir(run["id"])
    stop = threading.Event()
    assert distributed.should_stop(stop, 1) is False
    stop.set()
    assert distributed.should_stop(stop, 4) is True  # no process group: falls back to the local flag


def test_manager_launches_ddp_through_accelerate(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.training import manager as manager_module

    store = TrainingStore(tmp_path / "training.db")
    settings = SimpleNamespace(get=lambda _key, default=None: default)
    manager = manager_module.TrainingManager(settings, SimpleNamespace(), store=store)
    config = _config(tmp_path, 2)
    program, args = manager._command("run-9", tmp_path / "config.json", config)
    assert program == sys.executable
    assert args[:3] == ["-m", "accelerate.commands.launch", "--multi_gpu"]
    assert args[args.index("--num_processes") + 1] == "2" and args[-4:] == ["--run-id", "run-9", "--config",
                                                                            str(tmp_path / "config.json")]
    program, args = manager._command("run-9", tmp_path / "config.json", _config(tmp_path, 1))
    assert "accelerate.commands.launch" not in args and "train-worker" in args

    monkeypatch.setattr(manager_module, "multi_gpu_problem", lambda **_kwargs: "Multi-GPU training is not supported")
    with pytest.raises(ConfigError, match="not supported"):
        manager.start(config)
    assert store.list() == []  # refused before a run record exists
