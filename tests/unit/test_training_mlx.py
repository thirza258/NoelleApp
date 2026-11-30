"""MLX backend: config/argument building for mlx-lm and a clear error off Apple Silicon.

Builders are pure Python and run everywhere; tests that import mlx-lm skip off Apple Silicon.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from noelle.training import config as config_module
from noelle.training import mlx_backend
from noelle.training.config import (
    MLX_PLATFORM_MESSAGE,
    ConfigError,
    DatasetConfig,
    HardwareInfo,
    LoRAConfig,
    MLXConfig,
    ModelConfig,
    TrainingConfig,
    TrainingParams,
    estimate_plan,
    mlx_iterations,
    mlx_supported,
)

APPLE = mlx_supported() and importlib.util.find_spec("mlx_lm") is not None
apple_only = pytest.mark.skipif(not APPLE, reason="MLX needs Apple Silicon with mlx-lm installed")


def _config(tmp_path: Path, **params: Any) -> TrainingConfig:
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(json.dumps({"instruction": "Hi", "output": "Hello"}) + "\n", encoding="utf-8")
    return TrainingConfig(name="mlx", output_name="mlx-lora", mode="lora", backend="mlx",
                          model=ModelConfig(id="org/tiny", local_path=str(tmp_path)),
                          dataset=DatasetConfig(path=str(dataset), max_seq_length=512),
                          lora=LoRAConfig(rank=8, alpha=16, dropout=0.1, target_modules=["q_proj", "v_proj"]),
                          params=TrainingParams(**params), mlx=MLXConfig(num_layers=4, fuse=True))


def _pretend_platform(monkeypatch: pytest.MonkeyPatch, system: str, machine: str) -> None:
    monkeypatch.setattr(config_module.platform, "system", lambda: system)
    monkeypatch.setattr(config_module.platform, "machine", lambda: machine)


# ------------------------------------------------------- off Apple Silicon


def test_mlx_backend_is_refused_off_apple_silicon(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _pretend_platform(monkeypatch, "Linux", "x86_64")
    config = _config(tmp_path)
    with pytest.raises(ConfigError) as info:
        config.validate()
    assert MLX_PLATFORM_MESSAGE in info.value.problems
    with pytest.raises(ConfigError, match="Apple Silicon"):
        mlx_backend.require_mlx_platform()
    _pretend_platform(monkeypatch, "Darwin", "x86_64")  # Intel Mac / Rosetta Python
    assert not mlx_supported()


def test_worker_reports_mlx_unsupported_event(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _pretend_platform(monkeypatch, "Windows", "AMD64")
    events: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    store = SimpleNamespace(update=lambda _run, **fields: updates.append(fields))
    with pytest.raises(ConfigError):
        mlx_backend.run_mlx_training(_config(tmp_path), "run-1", store, events.append, threading.Event())
    assert events[-1]["code"] == "MLX_UNSUPPORTED" and "Apple Silicon" in events[-1]["message"]
    assert updates[-1]["status"] == "failed"


def test_mlx_backend_trains_lora_only_on_one_gpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _pretend_platform(monkeypatch, "Darwin", "arm64")
    config = _config(tmp_path)
    config.validate()
    config.mode = "full"
    config.params.num_gpus = 2
    config.mlx.num_layers = 0
    with pytest.raises(ConfigError) as info:
        config.validate()
    text = str(info.value)
    assert "LoRA adapters only" in text and "one Apple GPU" in text and "-1 (all)" in text
    assert config.world_size == 1  # DDP never applies to MLX


def test_auto_config_suggests_mlx_for_lora_on_apple_silicon(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _pretend_platform(monkeypatch, "Darwin", "arm64")
    monkeypatch.setattr(config_module, "mlx_installed", lambda: True)
    config = _config(tmp_path)
    config.backend = "transformers"
    hardware = HardwareInfo(device="mps", vram_total_bytes=24 * 10**9, vram_usable_bytes=18 * 10**9)
    assert estimate_plan(config, hardware, param_count=500_000_000).recommended["backend"] == "mlx"
    config.mode = "dpo"
    assert estimate_plan(config, hardware, param_count=500_000_000).recommended["backend"] == "transformers"


# --------------------------------------------------------- pure builders


def test_lora_parameters_use_scale_and_target_keys(tmp_path: Path) -> None:
    config = _config(tmp_path)
    names = ["", "self_attn", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.down_proj"]
    keys = mlx_backend.lora_keys(names, config.lora.target_modules)
    assert keys == ["self_attn.q_proj", "self_attn.v_proj"]
    assert mlx_backend.lora_parameters(config, keys) == {"rank": 8, "scale": 2.0, "dropout": 0.1, "keys": keys}
    assert "keys" not in mlx_backend.lora_parameters(config, [])
    assert mlx_backend.resolve_num_layers(16, 4) == 4 and mlx_backend.resolve_num_layers(-1, 12) == 12
    assert mlx_backend.resolve_num_layers(2, 12) == 2


def test_training_args_count_iterations_and_accumulation(tmp_path: Path) -> None:
    config = _config(tmp_path, batch_size=2, gradient_accumulation_steps=4, save_steps=25, logging_steps=1,
                     eval_samples=10, epochs=2.0)
    assert mlx_iterations(config, samples=10) == 10  # ceil(10 rows * 2 epochs / batch 2)
    args = mlx_backend.training_args(config, iters=10, adapter_file=tmp_path / "adapters.safetensors")
    assert args == {"batch_size": 2, "iters": 10, "val_batches": 5, "steps_per_report": 4, "steps_per_eval": 100,
                    "steps_per_save": 100, "max_seq_length": 512,
                    "adapter_file": str(tmp_path / "adapters.safetensors"), "grad_checkpoint": True,
                    "grad_accumulation_steps": 4}
    config.params.max_steps = 3
    assert mlx_iterations(config, samples=10) == 12  # optimizer steps x accumulation


def test_schedule_and_optimizer_mapping(tmp_path: Path) -> None:
    config = _config(tmp_path, gradient_accumulation_steps=2, warmup_ratio=0.1, learning_rate=1e-4)
    assert mlx_backend.schedule_config(config, iters=200) == {"name": "cosine_decay", "arguments": [1e-4, 90, 0.0],
                                                               "warmup": 10}
    config.params.scheduler = "constant"
    config.params.warmup_ratio = 0.0
    assert mlx_backend.schedule_config(config, iters=200) is None
    assert mlx_backend.optimizer_name(config) == "adamw"
    config.params.optimizer = "sgd"
    assert mlx_backend.optimizer_name(config) == "sgd"


def test_adapter_config_has_the_fields_fuse_needs(tmp_path: Path) -> None:
    config = _config(tmp_path)
    data = mlx_backend.adapter_config(config, num_layers=4, lora_params={"rank": 8, "scale": 2.0, "dropout": 0.1},
                                      iters=12, source="/models/tiny")
    assert data["fine_tune_type"] == "lora" and data["num_layers"] == 4
    assert data["lora_parameters"]["scale"] == 2.0 and data["model"] == "/models/tiny"
    json.dumps(data)


def test_checkpoint_steps_include_the_resume_offset(tmp_path: Path) -> None:
    assert mlx_backend.checkpoint_step(tmp_path / "mlx" / "0000100_adapters.safetensors") == 100
    assert mlx_backend.checkpoint_step(tmp_path / "resume-0000100" / "0000050_adapters.safetensors") == 150
    assert mlx_backend.checkpoint_step(tmp_path / "adapters.safetensors") is None


def test_dataset_records_are_uniform() -> None:
    rows = [{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}]},
            {"text": "Plain document."}]
    template = SimpleNamespace(has_chat_template=True)
    assert not mlx_backend.use_chat_format(rows, template)  # mixed rows
    assert mlx_backend.dataset_records(rows, chat=False) == [{"text": "user: Hi\nassistant: Yo"},
                                                            {"text": "Plain document."}]
    chat_rows = rows[:1]
    assert mlx_backend.use_chat_format(chat_rows, template)
    assert not mlx_backend.use_chat_format(chat_rows, SimpleNamespace(chat_template=None))
    assert mlx_backend.dataset_records(chat_rows, chat=True) == [{"messages": chat_rows[0]["messages"]}]


def test_stoppable_batches_end_training_but_never_evaluation() -> None:
    def base(dataset: Any = None, batch_size: int = 1, max_seq_length: int = 8, loop: bool = False, **_: Any) -> Any:
        index = 0
        while True:
            yield index
            index += 1
            if not loop and index >= 3:
                return

    stop = threading.Event()
    counter = [0]
    iterate = mlx_backend.stoppable_batches(base, stop, counter)
    training = iterate(dataset=None, batch_size=1, max_seq_length=8, loop=True)
    assert [next(training), next(training)] == [0, 1]
    stop.set()
    assert list(training) == []
    assert counter == [2]
    assert list(iterate(dataset=None, batch_size=1, max_seq_length=8)) == [0, 1, 2]  # eval ignores Stop


def test_filter_kwargs_respects_signatures() -> None:
    def train(model: Any, optimizer: Any, args: Any = None) -> None:
        return None

    assert mlx_backend.filter_kwargs(train, {"model": 1, "optimizer": 2, "tokenizer": 3}) == {"model": 1, "optimizer": 2}


# ------------------------------------------------- installed mlx-lm (Apple)


@apple_only
def test_installed_mlx_lm_accepts_the_built_arguments(tmp_path: Path) -> None:
    from mlx_lm.tuner.trainer import TrainingArgs, train
    from mlx_lm.tuner.utils import build_schedule

    config = _config(tmp_path, batch_size=2, gradient_accumulation_steps=2, warmup_ratio=0.1)
    values = mlx_backend.training_args(config, iters=20, adapter_file=tmp_path / "adapters.safetensors")
    filtered = mlx_backend.filter_kwargs(TrainingArgs, values)
    assert filtered == values  # every argument is known to this mlx-lm
    args = TrainingArgs(**filtered)
    assert args.grad_accumulation_steps == 2 and args.iters == 20
    schedule = build_schedule(mlx_backend.schedule_config(config, iters=20))
    assert callable(schedule)
    accepted = mlx_backend.filter_kwargs(train, {"model": 1, "optimizer": 2, "train_dataset": 3, "val_dataset": 4,
                                                 "args": 5, "iterate_batches": 6, "training_callback": 7})
    assert set(accepted) == {"model", "optimizer", "train_dataset", "val_dataset", "args", "iterate_batches",
                             "training_callback"}


@apple_only
def test_stoppable_batches_wrap_the_real_iterator() -> None:
    from mlx_lm.tuner.trainer import iterate_batches

    class Tokens:
        def __init__(self) -> None:
            self.rows = [([1, 2, 3, 4], 0), ([5, 6, 7], 0), ([8, 9], 0), ([1, 1, 1, 1, 1], 0)]

        def __getitem__(self, index: int) -> Any:
            return self.rows[index]

        def __len__(self) -> int:
            return len(self.rows)

    stop = threading.Event()
    counter = [0]
    iterate = mlx_backend.stoppable_batches(iterate_batches, stop, counter)
    batches = iterate(dataset=Tokens(), batch_size=2, max_seq_length=16, loop=True)
    next(batches)
    next(batches)
    stop.set()
    assert list(batches) == [] and counter == [2]
