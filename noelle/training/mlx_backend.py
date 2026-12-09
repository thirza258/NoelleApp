"""MLX LoRA training on Apple Silicon (mlx-lm tuner), run inside the training worker.

``mlx_lm.lora.train_model`` is not called directly because it cannot be stopped between steps.
This module re-creates its setup (freeze, LoRA layers, ``adapter_config.json``, optimizer) and calls
``mlx_lm.tuner.trainer.train`` with a batch iterator that ends the loop when Stop is requested;
mlx-lm then still writes the final adapter. Progress, checkpoints and the manifest use the same
events and store as the Transformers backend. Argument builders are pure (no mlx import) so they
can be tested on any platform; everything that imports mlx runs only on Apple Silicon.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import inspect
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping

from noelle.storage import atomic
from noelle.training.config import (
    MLX_PLATFORM_MESSAGE,
    ConfigError,
    TrainingConfig,
    estimate_plan,
    mlx_iterations,
    mlx_supported,
)

ADAPTER_FILE = "adapters.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
_CHECKPOINT = re.compile(r"^(\d+)_adapters\.safetensors$")
_RESUME_DIR = re.compile(r"^resume-(\d+)$")
_OPTIMIZERS = {"auto": "adamw", "adamw": "adamw", "adamw_torch": "adamw", "adamw_hf": "adamw",
               "paged_adamw_8bit": "adamw", "adam": "adam", "sgd": "sgd", "adafactor": "adafactor"}

Emit = Callable[[dict[str, Any]], None]


def require_mlx_platform() -> None:
    """Raise the user-facing error when this machine cannot run MLX."""
    if not mlx_supported():
        raise ConfigError([MLX_PLATFORM_MESSAGE])


def mlx_dependency_report() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for name in ("mlx", "mlx-lm", "transformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
        except Exception:  # noqa: BLE001
            versions[name] = None
    missing = [name for name, version in versions.items() if not version]
    return {"versions": versions, "missing": missing, "apple_silicon": mlx_supported(),
            "compatible": not missing and mlx_supported()}


# ----------------------------------------------------------------- pure builders


def lora_parameters(config: TrainingConfig, keys: Iterable[str] | None = None) -> dict[str, Any]:
    """mlx-lm LoRA parameters. mlx-lm takes ``scale`` (not ``alpha``); PEFT's scaling is alpha / rank."""
    rank = max(int(config.lora.rank), 1)
    parameters: dict[str, Any] = {"rank": rank, "scale": float(config.lora.alpha) / rank,
                                  "dropout": float(config.lora.dropout)}
    keys = sorted(set(keys or ()))
    if keys:
        parameters["keys"] = keys
    return parameters


def lora_keys(module_names: Iterable[str], targets: Iterable[str]) -> list[str]:
    """Paths inside one transformer block whose last component is a requested LoRA target."""
    wanted = set(targets)
    return sorted({name for name in module_names if name and name.rsplit(".", 1)[-1] in wanted})


def resolve_num_layers(requested: int, available: int) -> int:
    if available <= 0:
        return max(requested, 1)
    if requested < 0 or requested > available:
        return available
    return requested


def optimizer_name(config: TrainingConfig) -> str:
    return _OPTIMIZERS.get(str(config.params.optimizer).lower(), "adamw")


def training_args(config: TrainingConfig, *, iters: int, adapter_file: str | Path) -> dict[str, Any]:
    """Keyword arguments for ``mlx_lm.tuner.trainer.TrainingArgs``.

    Steps in the recipe are optimizer steps; mlx-lm counts iterations (micro-batches), so report and
    save intervals are multiplied by the gradient accumulation.
    """
    grad = max(config.params.gradient_accumulation_steps, 1)
    batch = max(config.params.batch_size, 1)
    save_every = max(config.params.save_steps, 1) * grad
    eval_samples = config.params.eval_samples
    return {
        "batch_size": batch, "iters": max(int(iters), 1),
        "val_batches": max(int(math.ceil(eval_samples / batch)), 1) if eval_samples else 25,
        "steps_per_report": max(config.params.logging_steps, 1) * grad,
        "steps_per_eval": save_every, "steps_per_save": save_every,
        "max_seq_length": config.dataset.max_seq_length, "adapter_file": str(adapter_file),
        "grad_checkpoint": bool(config.params.gradient_checkpointing), "grad_accumulation_steps": grad,
    }


def schedule_config(config: TrainingConfig, iters: int) -> dict[str, Any] | None:
    """A ``mlx_lm.tuner.utils.build_schedule`` spec (``None`` means a constant learning rate)."""
    grad = max(config.params.gradient_accumulation_steps, 1)
    updates = max(int(iters) // grad, 1)
    warmup = int(round(updates * max(config.params.warmup_ratio, 0.0)))
    rate = float(config.params.learning_rate)
    scheduler = str(config.params.scheduler).lower()
    decay = max(updates - warmup, 1)
    if scheduler.startswith("cosine"):
        spec: dict[str, Any] = {"name": "cosine_decay", "arguments": [rate, decay, 0.0]}
    elif scheduler.startswith("linear"):
        spec = {"name": "linear_schedule", "arguments": [rate, 0.0, decay]}
    elif warmup:
        spec = {"name": "linear_schedule", "arguments": [rate, rate, 1]}
    else:
        return None
    if warmup:
        spec["warmup"] = warmup
    return spec


def adapter_config(config: TrainingConfig, *, num_layers: int, lora_params: Mapping[str, Any], iters: int,
                   source: str) -> dict[str, Any]:
    """``adapter_config.json`` as mlx-lm writes it: ``load(adapter_path=...)`` and fuse need
    ``fine_tune_type``, ``num_layers`` and ``lora_parameters``."""
    return {"model": source, "fine_tune_type": "lora", "num_layers": num_layers,
            "lora_parameters": dict(lora_params), "batch_size": max(config.params.batch_size, 1), "iters": iters,
            "learning_rate": config.params.learning_rate, "max_seq_length": config.dataset.max_seq_length,
            "grad_checkpoint": bool(config.params.gradient_checkpointing),
            "grad_accumulation_steps": max(config.params.gradient_accumulation_steps, 1),
            "mask_prompt": bool(config.mlx.mask_prompt), "seed": config.seed, "optimizer": optimizer_name(config),
            "trust_remote_code": bool(config.model.trust_remote_code)}


def checkpoint_step(path: str | Path) -> int | None:
    """Global iteration of an mlx-lm checkpoint file (resumed runs save under ``resume-<offset>``)."""
    path = Path(path)
    match = _CHECKPOINT.match(path.name)
    if not match:
        return None
    parent = _RESUME_DIR.match(path.parent.name)
    return int(match.group(1)) + (int(parent.group(1)) if parent else 0)


def has_chat_template(tokenizer: Any) -> bool:
    flag = getattr(tokenizer, "has_chat_template", None)
    if isinstance(flag, bool):
        return flag
    return bool(getattr(tokenizer, "chat_template", None))


def dataset_records(rows: list[dict[str, Any]], *, chat: bool) -> list[dict[str, Any]]:
    """Uniform mlx-lm rows: ``create_dataset`` picks the format from the first row only."""
    if chat:
        return [{"messages": row["messages"]} for row in rows]
    records: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row.get("messages"), list):
            text = "\n".join(f"{message.get('role')}: {message.get('content')}" for message in row["messages"])
        else:
            text = str(row.get("text") or "")
        records.append({"text": text})
    return records


def use_chat_format(rows: list[dict[str, Any]], tokenizer: Any) -> bool:
    return bool(rows) and has_chat_template(tokenizer) and all(isinstance(row.get("messages"), list) for row in rows)


def stoppable_batches(base: Callable[..., Any], stop_event: Any, counter: list[int]) -> Callable[..., Any]:
    """Wrap mlx-lm's ``iterate_batches``: the training loop (``loop=True``) ends when Stop is requested.

    Evaluation calls the same function without ``loop`` and is never cut short (a partial evaluation
    would report a NaN loss). ``counter[0]`` counts the training iterations that started.
    """

    def iterate(*args: Any, **kwargs: Any) -> Any:
        loop = bool(kwargs.get("loop", kwargs.get("train", False)))
        for batch in base(*args, **kwargs):
            if loop:
                if _stopped(stop_event):
                    return
                counter[0] += 1
            yield batch

    return iterate


def _stopped(stop_event: Any) -> bool:
    try:
        return bool(stop_event.is_set())
    except AttributeError:
        return False


def filter_kwargs(target: Any, values: Mapping[str, Any]) -> dict[str, Any]:
    if dataclasses.is_dataclass(target):
        names = {item.name for item in dataclasses.fields(target)}
    else:
        try:
            parameters = inspect.signature(target).parameters
        except (TypeError, ValueError):
            return dict(values)
        if any(param.kind is param.VAR_KEYWORD for param in parameters.values()):
            return dict(values)
        names = set(parameters)
    return {key: value for key, value in values.items() if key in names}


def resolve_source(config: TrainingConfig) -> str:
    """A local folder when possible: ``mlx_lm.load`` downloads from the Hub when given a repo id."""
    if config.model.local_path:
        return str(Path(config.model.local_path).expanduser())
    try:
        from noelle.runtime.hub_cache import cached_snapshot_path

        snapshot = cached_snapshot_path(config.model.id, config.model.revision)
        if snapshot is not None:
            return str(snapshot)
    except Exception:  # noqa: BLE001
        pass
    return config.model.id


def _is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "metal::malloc" in text or "insufficient memory" in text


# -------------------------------------------------------------------- runtime


def fuse_model(model: Any) -> None:
    """Merge LoRA layers into their base linear layers (as ``mlx_lm fuse`` does)."""
    from mlx.utils import tree_unflatten

    fused = [(name, module.fuse()) for name, module in model.named_modules() if hasattr(module, "fuse")]
    if fused:
        model.update_modules(tree_unflatten(fused))


def _load(source: str, config: TrainingConfig, *, adapter_path: str | None = None) -> tuple[Any, Any, dict]:
    from mlx_lm.utils import load

    trust = bool(config.model.trust_remote_code)
    kwargs = filter_kwargs(load, {"tokenizer_config": {"trust_remote_code": trust}, "return_config": True,
                                  "trust_remote_code": trust, "adapter_path": adapter_path})
    result = load(source, **kwargs)
    if isinstance(result, tuple) and len(result) == 3:
        return result[0], result[1], dict(result[2] or {})
    model, tokenizer = result[0], result[1]
    return model, tokenizer, {}


def _save(target: Path, source: str, model: Any, tokenizer: Any, model_config: dict) -> None:
    from mlx_lm.utils import save

    target.mkdir(parents=True, exist_ok=True)
    save(target, source, model, tokenizer, model_config, **filter_kwargs(save, {"donate_model": False}))


def fuse_mlx_adapter(base: str, adapter: str, output: str, *, trust_remote_code: bool = False) -> str:
    """Fuse an mlx-lm adapter folder into a full MLX model (``noelle train merge --backend mlx``)."""
    require_mlx_platform()
    config = TrainingConfig(name="fuse", output_name="fuse")
    config.model.trust_remote_code = trust_remote_code
    model, tokenizer, model_config = _load(base, config, adapter_path=str(adapter))
    fuse_model(model)
    _save(Path(output), base, model, tokenizer, model_config)
    return str(output)


def _make_optimizer(name: str, learning_rate: Any, weight_decay: float) -> Any:
    import mlx.optimizers as optim

    if name == "adam":
        return optim.Adam(learning_rate=learning_rate)
    if name == "sgd":
        return optim.SGD(learning_rate=learning_rate)
    if name == "adafactor":
        return optim.Adafactor(learning_rate=learning_rate)
    return optim.AdamW(learning_rate=learning_rate, weight_decay=float(weight_decay))


def run_mlx_training(config: TrainingConfig, run_id: str, store: Any, emit: Emit, stop_event: Any) -> dict[str, Any]:
    """Run one mlx-lm LoRA job. Emits the same JSON events as the Transformers backend."""
    from noelle.training.trainer import (
        TrainingDependencyError,
        _abort_if_stopped,
        _hardware_dict,
        _load_rows,
        _param_count,
        _prepare,
        _report_dict,
        _versions,
    )

    store.update(run_id, status="preparing", started_at=time.time())
    emit({"type": "training.started", "run_id": run_id, "mode": config.mode, "backend": "mlx"})
    if not mlx_supported():
        emit({"type": "training.error", "code": "MLX_UNSUPPORTED", "message": MLX_PLATFORM_MESSAGE})
        store.update(run_id, status="failed", error=MLX_PLATFORM_MESSAGE, finished_at=time.time())
        raise ConfigError([MLX_PLATFORM_MESSAGE])
    report = mlx_dependency_report()
    if report["missing"]:
        message = "MLX training needs: " + ", ".join(report["missing"])
        emit({"type": "training.error", "code": "DEPENDENCY_MISSING", "message": message,
              "missing": report["missing"], "versions": report["versions"]})
        store.update(run_id, status="failed", error=message, finished_at=time.time())
        raise TrainingDependencyError(report["missing"], report["versions"])

    source = resolve_source(config)
    hf_tokenizer = None
    try:  # token-accurate dataset statistics; estimates are used if the tokenizer cannot load
        from transformers import AutoTokenizer

        hf_tokenizer = AutoTokenizer.from_pretrained(config.model.tokenizer or source,
                                                     trust_remote_code=config.model.trust_remote_code)
    except Exception:  # noqa: BLE001
        hf_tokenizer = None
    emit({"type": "training.preparing", "stage": "tokenizer"})
    if _abort_if_stopped(stop_event, run_id, store, emit):
        return {"run_id": run_id, "status": "stopped"}

    config.dataset.prepared_dir = str(store.dataset_dir(run_id))
    prepared = _prepare(config, emit, tokenizer=hf_tokenizer)
    store.update(run_id, dataset_sha=prepared.report.sha256, status="preparing")
    train_rows = _load_rows(prepared.train_path)
    validation_rows = _load_rows(prepared.validation_path)
    if config.params.eval_samples:
        validation_rows = validation_rows[: config.params.eval_samples]
    batch = max(config.params.batch_size, 1)
    if len(train_rows) < batch:
        message = f"MLX needs at least {batch} training rows (the batch size); the training split has {len(train_rows)}."
        emit({"type": "training.error", "code": "EMPTY_DATASET", "message": message})
        store.update(run_id, status="failed", error=message, finished_at=time.time())
        raise ConfigError([message])
    if validation_rows and len(validation_rows) < batch:
        emit({"type": "training.warning",
              "message": "The validation split is smaller than the batch size; training without validation."})
        validation_rows = []

    from noelle.training.hardware import disk_problem, hardware_info

    hardware = hardware_info()
    plan = estimate_plan(config, hardware, param_count=_param_count(config), dataset_samples=len(train_rows),
                         dataset_avg_tokens=int(prepared.report.avg_tokens or 0))
    emit({"type": "training.plan", "plan": plan.to_dict()})
    disk = disk_problem(plan, hardware)
    if disk:
        emit({"type": "training.error", "code": "DISK_FULL", "message": disk, "plan": plan.to_dict()})
        store.update(run_id, status="failed", error=disk, finished_at=time.time())
        raise ConfigError([disk])
    if _abort_if_stopped(stop_event, run_id, store, emit):
        return {"run_id": run_id, "status": "stopped"}

    import mlx.core as mx
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.datasets import CacheDataset, create_dataset
    from mlx_lm.tuner.trainer import TrainingArgs, iterate_batches, train
    from mlx_lm.tuner.utils import build_schedule, linear_to_lora_layers

    emit({"type": "training.preparing", "stage": "model"})
    model, tokenizer, model_config = _load(source, config)
    chat = use_chat_format(train_rows + validation_rows, tokenizer)
    if config.mlx.mask_prompt and not chat:
        emit({"type": "training.warning",
              "message": "Prompt masking needs chat data and a chat template; training on the full text."})
    if not chat and any(isinstance(row.get("messages"), list) for row in train_rows):
        emit({"type": "training.warning",
              "message": "This tokenizer has no chat template; conversations are trained as plain text."})
    features = SimpleNamespace(mask_prompt=bool(config.mlx.mask_prompt and chat), prompt_feature="prompt",
                               completion_feature="completion", text_feature="text", chat_feature="messages")
    train_set = CacheDataset(create_dataset(dataset_records(train_rows, chat=chat), tokenizer, features))
    val_set = (CacheDataset(create_dataset(dataset_records(validation_rows, chat=chat), tokenizer, features))
               if validation_rows else None)

    mx.random.seed(config.seed)
    model.freeze()
    layers = list(getattr(model, "layers", []) or [])
    num_layers = resolve_num_layers(config.mlx.num_layers, len(layers))
    names = [name for name, _module in layers[-1].named_modules()] if layers else []
    keys = lora_keys(names, config.lora.target_modules)
    if not keys:
        emit({"type": "training.warning", "message": "None of the selected LoRA target modules exist in this model; "
                                                     "adapting every linear layer of the selected blocks."})
    lora_params = lora_parameters(config, keys)
    linear_to_lora_layers(model, num_layers, lora_params)

    offset = 0
    if config.resume_from:
        resume = Path(config.resume_from)
        if resume.is_file():
            model.load_weights(str(resume), strict=False)
            offset = checkpoint_step(resume) or 0
            emit({"type": "training.warning", "message": f"Resuming from iteration {offset}."})
        else:  # never restart from scratch silently
            message = (f"The checkpoint to resume from no longer exists: {resume}. "
                       "Start a new run to train from the beginning.")
            emit({"type": "training.error", "code": "CHECKPOINT_MISSING", "message": message})
            store.update(run_id, status="failed", error=message, finished_at=time.time())
            raise ConfigError([message])
    total_iters = mlx_iterations(config, len(train_rows))
    iters = max(total_iters - offset, 1)
    adapter_dir = store.checkpoints_dir(run_id) / (f"resume-{offset:07d}" if offset else "mlx")
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = adapter_dir / ADAPTER_FILE
    adapter_settings = adapter_config(config, num_layers=num_layers, lora_params=lora_params, iters=total_iters,
                                      source=source)
    atomic.atomic_write_text(adapter_dir / ADAPTER_CONFIG, json.dumps(adapter_settings, indent=2))
    args = TrainingArgs(**filter_kwargs(TrainingArgs, training_args(config, iters=iters, adapter_file=adapter_file)))
    schedule = schedule_config(config, iters)
    learning_rate = build_schedule(schedule) if schedule else config.params.learning_rate
    optimizer = _make_optimizer(optimizer_name(config), learning_rate, config.params.weight_decay)

    registered: set[str] = set()
    samples = len(train_rows)

    def register_checkpoints() -> None:
        for path in sorted(adapter_dir.glob("*_adapters.safetensors")):
            step = checkpoint_step(path)
            if step is None or str(path) in registered:
                continue
            registered.add(str(path))
            size = path.stat().st_size
            store.add_checkpoint(run_id, path, step=step, size_bytes=size)
            emit({"type": "training.checkpoint", "path": str(path), "step": step, "size_bytes": size})

    class ProgressCallback(TrainingCallback):
        last_val: float | None = None

        def on_train_loss_report(self, info: dict) -> None:
            step = offset + int(info.get("iteration") or 0)
            peak = info.get("peak_memory")
            payload = {"step": step, "total_steps": total_iters, "epoch": round(step * batch / max(samples, 1), 4),
                       "loss": info.get("train_loss"), "learning_rate": info.get("learning_rate"),
                       "tokens_per_second": info.get("tokens_per_second"),
                       "gpu_memory_mb": round(float(peak) * 1e9 / 1024 / 1024, 1) if peak else None}
            store.add_metric(run_id, payload)
            emit({"type": "training.progress", "run_id": run_id, **payload})
            register_checkpoints()

        def on_val_loss_report(self, info: dict) -> None:
            step = offset + int(info.get("iteration") or 0)
            value = info.get("val_loss")
            self.last_val = float(value) if isinstance(value, (int, float)) else None
            store.add_metric(run_id, {"step": step, "total_steps": total_iters, "eval_loss": self.last_val})
            emit({"type": "training.eval", "run_id": run_id, "step": step, "eval_loss": self.last_val})

    callback = ProgressCallback()
    counter = [0]
    store.update(run_id, status="training", pid=os.getpid())
    try:
        kwargs = {"model": model, "optimizer": optimizer, "train_dataset": train_set, "val_dataset": val_set,
                  "args": args, "iterate_batches": stoppable_batches(iterate_batches, stop_event, counter),
                  "training_callback": callback, "tokenizer": tokenizer}
        train(**filter_kwargs(train, kwargs))
    except Exception as exc:  # noqa: BLE001
        oom = _is_oom(exc)
        message = "MLX training ran out of memory." if oom else f"Training failed: {exc}"
        emit({"type": "training.error", "code": "OOM" if oom else "TRAINING_ERROR", "message": message,
              "detail": str(exc), "recommendations": (["Reduce sequence length", "Reduce batch size",
                                                       "Reduce layers to adapt", "Reduce LoRA rank"] if oom else []),
              "plan": plan.to_dict()})
        store.update(run_id, status="oom" if oom else "failed", error=message, finished_at=time.time())
        raise
    register_checkpoints()
    done = offset + counter[0]
    stopped = _stopped(stop_event) and counter[0] < iters
    if stopped and adapter_file.is_file():
        resume_point = adapter_dir / f"{counter[0]:07d}_adapters.safetensors"
        shutil.copy2(adapter_file, resume_point)
        register_checkpoints()
    output: str | None = None
    fused_path: str | None = None
    if not config.trial and adapter_file.is_file():
        final = store.final_dir(run_id)
        final.mkdir(parents=True, exist_ok=True)
        shutil.copy2(adapter_file, final / ADAPTER_FILE)
        atomic.atomic_write_text(final / ADAPTER_CONFIG, json.dumps(adapter_settings, indent=2))
        output = str(final)
        if config.mlx.fuse and not stopped:
            emit({"type": "training.preparing", "stage": "fuse"})
            try:
                fuse_model(model)
                target = store.run_dir(run_id) / "fused"
                _save(target, source, model, tokenizer, model_config)
                fused_path = str(target)
            except Exception as exc:  # noqa: BLE001 - the adapter is saved; fusing can be retried with merge
                emit({"type": "training.warning", "message": f"Could not fuse the adapter: {exc}"})
    evaluation = {"eval_loss": callback.last_val} if callback.last_val is not None else {}
    manifest = {
        "run_id": run_id, "status": "stopped" if stopped else "completed", "backend": "mlx",
        "config": config.to_dict(),
        "dataset": {"path": config.dataset.path, "sha256": prepared.report.sha256, "train_rows": len(train_rows),
                    "validation_rows": len(validation_rows), "report": _report_dict(prepared.report)},
        "plan": plan.to_dict(), "versions": {**_versions(), **report["versions"]},
        "hardware": _hardware_dict(hardware), "output": output, "fused_path": fused_path, "eval": evaluation,
        "iterations": done, "checkpoints": [str(item["path"]) for item in store.checkpoints(run_id)],
        "trial": config.trial, "finished_at": time.time(),
    }
    atomic.atomic_write_text(store.run_dir(run_id) / "manifest.json", json.dumps(manifest, indent=2, default=str))
    status = "stopped" if stopped else "completed"
    store.update(run_id, status=status, output_path=output, manifest_json=json.dumps(manifest, default=str),
                 finished_at=time.time())
    emit({"type": f"training.{status}", "run_id": run_id, "output_path": output, "manifest": manifest})
    return manifest
