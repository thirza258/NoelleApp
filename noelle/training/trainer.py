"""Training worker backend: dataset preparation, LoRA/QLoRA/full SFT and checkpoints.

Every heavy import happens inside this module's functions so the desktop shell and the
inference worker never import TRL, PEFT or bitsandbytes.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import inspect
import json
import logging
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from noelle import __version__
from noelle.storage import atomic
from noelle.training.config import ConfigError, TrainingConfig, mlx_supported
from noelle.training.dataset import PreparedDataset, prepare_dataset
from noelle.training.distributed import distributed_context, should_stop

log = logging.getLogger("noelle.training")

Emit = Callable[[dict[str, Any]], None]


def _configure_hub_kernels() -> None:
    """Keep training on native PyTorch ops unless the user explicitly opts in.

    transformers 5 enables Hub kernels whenever ``kernels`` is installed. SFTTrainer then
    fetches ``kernels-community/liger-kernels`` and imports triton, which has no Windows
    wheel, so training fails before the first step.
    """
    os.environ.setdefault("USE_HUB_KERNELS", "NO")


class TrainingDependencyError(RuntimeError):
    def __init__(self, missing: list[str], versions: Mapping[str, Any]) -> None:
        super().__init__("Training dependencies are missing: " + ", ".join(missing))
        self.missing = missing
        self.versions = versions


def dependency_report() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    missing: list[str] = []
    for distribution, module in (("torch", "torch"), ("transformers", "transformers"), ("datasets", "datasets"),
                                 ("accelerate", "accelerate"), ("peft", "peft"), ("trl", "trl")):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
            missing.append(distribution)
        except Exception:  # noqa: BLE001
            versions[distribution] = None
    try:
        bitsandbytes = importlib.util.find_spec("bitsandbytes") is not None
    except Exception:  # noqa: BLE001
        bitsandbytes = False
    versions["bitsandbytes"] = "installed" if bitsandbytes else None
    # MLX packages are reported for the MLX backend only; they never count as missing here.
    for distribution in ("mlx", "mlx-lm"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except Exception:  # noqa: BLE001 - not installed (or not Apple Silicon)
            versions[distribution] = None
    return {"versions": versions, "missing": missing, "bitsandbytes": bitsandbytes,
            "compatible": not missing, "apple_silicon": mlx_supported()}


def _versions() -> dict[str, Any]:
    report = dependency_report()
    data: dict[str, Any] = {**report["versions"], "python": platform.python_version(),
                            "platform": platform.platform(), "noelle": __version__}
    try:
        import torch

        data["cuda"] = getattr(torch.version, "cuda", None)
        data["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            data["gpu"] = torch.cuda.get_device_name(0)
            data["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    except Exception:  # noqa: BLE001
        pass
    return data


def _report_dict(report: Any) -> dict[str, Any]:
    """The manifest and worker events carry counts and hashes, never dataset samples."""
    data = report.to_dict()
    data.pop("preview", None)
    return data


def _prepare(config: TrainingConfig, emit: Emit, *, tokenizer: Any = None) -> PreparedDataset:
    emit({"type": "training.preparing", "stage": "dataset"})
    output = Path(config.dataset.prepared_dir or Path(config.dataset.path).parent / ".noelle-prepared")
    prepared = prepare_dataset(config.dataset.path, output, tokenizer=tokenizer,
                               max_seq_length=config.dataset.max_seq_length,
                               validation_ratio=config.dataset.validation_ratio, dedupe=config.dataset.dedupe,
                               drop_invalid=config.dataset.drop_invalid, trim_long=config.dataset.trim_long,
                               seed=config.seed, mode=config.mode if config.is_preference else "sft",
                               max_prompt_length=config.preference.max_prompt_length)
    emit({"type": "training.dataset", "report": _report_dict(prepared.report)})
    return prepared


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _conversation_dataset(rows: list[dict[str, Any]]) -> Any:
    from datasets import Dataset

    if all(isinstance(row.get("messages"), list) for row in rows):
        return Dataset.from_list([{"messages": row["messages"]} for row in rows])
    if all(isinstance(row.get("text"), str) for row in rows):
        return Dataset.from_list([{"text": row["text"]} for row in rows])
    # Mixed chat and plain-text rows need one uniform column for SFTTrainer.
    flat: list[dict[str, str]] = []
    for row in rows:
        if isinstance(row.get("messages"), list):
            text = "\n".join(f"{message.get('role')}: {message.get('content')}" for message in row["messages"])
        else:
            text = str(row.get("text") or "")
        flat.append({"text": text})
    return Dataset.from_list(flat)


_LORA_FALLBACKS = ("c_attn", "c_proj", "q_proj", "k_proj", "v_proj", "o_proj", "query_key_value", "dense", "Wqkv")


def _lora_targets(model: Any, requested: list[str]) -> tuple[list[str], bool]:
    names = {name.rsplit(".", 1)[-1] for name, _module in model.named_modules()}
    selected = [name for name in requested if name in names]
    if selected:
        return selected, False
    # GPT-2, Falcon and some older architectures use different projection names.
    return [name for name in _LORA_FALLBACKS if name in names], True


def _require_dependencies(config: TrainingConfig, run_id: str, store: Any, emit: Emit) -> dict[str, Any]:
    report = dependency_report()
    required = ["torch", "transformers", "datasets", "accelerate", "peft", "trl"]
    missing = [name for name in required if not report["versions"].get(name)]
    if config.uses_qlora:
        if not report["bitsandbytes"]:
            emit({"type": "training.error", "code": "DEPENDENCY_MISSING",
                  "message": "QLoRA needs bitsandbytes with an NVIDIA CUDA GPU.",
                  "missing": ["bitsandbytes"], "versions": report["versions"]})
            store.update(run_id, status="failed", error="bitsandbytes is not installed.", finished_at=time.time())
            raise TrainingDependencyError(["bitsandbytes"], report["versions"])
    if missing:
        emit({"type": "training.error", "code": "DEPENDENCY_MISSING",
              "message": "Training dependencies are missing: " + ", ".join(missing),
              "missing": missing, "versions": report["versions"]})
        store.update(run_id, status="failed", error="Missing: " + ", ".join(missing), finished_at=time.time())
        raise TrainingDependencyError(missing, report["versions"])
    return report


def _stop_requested(stop_event: Any) -> bool:
    try:
        return bool(stop_event.is_set())
    except AttributeError:
        return False


def _abort_if_stopped(stop_event: Any, run_id: str, store: Any, emit: Emit) -> bool:
    if not _stop_requested(stop_event):
        return False
    store.update(run_id, status="stopped", finished_at=time.time())
    emit({"type": "training.stopped", "run_id": run_id})
    return True


def _param_count(config: TrainingConfig) -> int | None:
    try:
        from noelle.app.services.library_import import count_safetensors_params
        from noelle.runtime.hub_cache import cached_snapshot_path

        snapshot = (Path(config.model.local_path) if config.model.local_path
                    else cached_snapshot_path(config.model.id, config.model.revision))
        if snapshot is not None:
            return count_safetensors_params(Path(snapshot))
    except Exception:  # noqa: BLE001
        return None
    return None


def _final_evaluation(trainer: Any, run_id: str, emit: Emit) -> dict[str, Any]:
    """Validation loss after training (auto-tune ranks trials by it). Never fails a finished run."""
    try:
        metrics = trainer.evaluate()
    except Exception as exc:  # noqa: BLE001 - the trained model is already saved
        emit({"type": "training.warning", "message": f"Final evaluation was skipped: {exc}"})
        return {}
    result = {key: float(value) for key, value in (metrics or {}).items()
              if key.startswith("eval_") and isinstance(value, (int, float))}
    emit({"type": "training.eval", "run_id": run_id, "eval_loss": result.get("eval_loss"), "metrics": result})
    return result


def run_training(config: TrainingConfig, run_id: str, store: Any, emit: Emit,
                 stop_event: Any) -> dict[str, Any]:
    """Run one training job. Emits JSON-serialisable events; returns the final manifest."""
    _configure_hub_kernels()
    config.validate()
    if config.resume_from and not Path(config.resume_from).exists():
        # Never restart from scratch silently: resuming must continue the run the user chose.
        message = (f"The checkpoint to resume from no longer exists: {config.resume_from}. "
                   "Start a new run to train from the beginning.")
        emit({"type": "training.error", "code": "CHECKPOINT_MISSING", "message": message})
        store.update(run_id, status="failed", error=message, finished_at=time.time())
        raise ConfigError([message])
    if config.backend == "mlx":
        # MLX needs neither TRL nor datasets: dispatch before the Transformers dependency check.
        from noelle.training.mlx_backend import run_mlx_training

        return run_mlx_training(config, run_id, store, emit, stop_event)
    dist = distributed_context()
    store.update(run_id, status="preparing", started_at=time.time())
    emit({"type": "training.started", "run_id": run_id, "mode": config.mode})
    _require_dependencies(config, run_id, store, emit)

    # 1. Tokenizer is needed for token-accurate dataset statistics.
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # dependency_report should already have caught this
        emit({"type": "training.error", "code": "DEPENDENCY_MISSING",
              "message": "Training dependencies are not installed in this environment.",
              "detail": str(exc)})
        store.update(run_id, status="failed", error="Missing training dependencies.", finished_at=time.time())
        raise TrainingDependencyError(["transformers"], {}) from exc
    tokenizer_source = config.model.tokenizer or config.model.local_path or config.model.id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, revision=config.model.revision,
                                              trust_remote_code=config.model.trust_remote_code)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    emit({"type": "training.preparing", "stage": "tokenizer"})
    if not dist.distributed and _abort_if_stopped(stop_event, run_id, store, emit):
        return {"run_id": run_id, "status": "stopped"}

    # 2. Dataset pipeline (artifacts stay inside the run folder). DDP ranks other than 0 prepare
    #    their own identical copy (same seed) instead of racing on rank 0's files.
    dataset_dir = store.dataset_dir(run_id)
    config.dataset.prepared_dir = str(dataset_dir if dist.is_main else dataset_dir / f"rank-{dist.rank}")
    prepared = _prepare(config, emit, tokenizer=tokenizer)
    store.update(run_id, dataset_sha=prepared.report.sha256, status="preparing")
    if not dist.distributed and _abort_if_stopped(stop_event, run_id, store, emit):
        return {"run_id": run_id, "status": "stopped"}
    train_rows = _load_rows(prepared.train_path)
    validation_rows = _load_rows(prepared.validation_path)
    if config.params.eval_samples:
        validation_rows = validation_rows[: config.params.eval_samples]
    if not train_rows:
        emit({"type": "training.error", "code": "EMPTY_DATASET", "message": "The training split is empty."})
        store.update(run_id, status="failed", error="Empty training split.", finished_at=time.time())
        raise ConfigError(["The training split is empty."])
    samples = len(train_rows)
    avg_tokens = int(prepared.report.avg_tokens or 0)

    # 3. Hardware plan (recorded in the manifest).
    from noelle.training.hardware import hardware_info
    from noelle.training.config import estimate_plan as plan_fn

    hardware = hardware_info()
    plan = plan_fn(config, hardware, param_count=_param_count(config), dataset_samples=samples,
                   dataset_avg_tokens=avg_tokens)
    emit({"type": "training.plan", "plan": plan.to_dict()})
    from noelle.training.hardware import disk_problem

    disk = disk_problem(plan, hardware)
    if disk:
        emit({"type": "training.error", "code": "DISK_FULL", "message": disk, "plan": plan.to_dict()})
        store.update(run_id, status="failed", error=disk, finished_at=time.time())
        raise ConfigError([disk])
    if plan.risk == "UNSUPPORTED":
        emit({"type": "training.warning", "message": "The plan is estimated to exceed available memory.",
              "plan": plan.to_dict()})
    if not dist.distributed and _abort_if_stopped(stop_event, run_id, store, emit):
        return {"run_id": run_id, "status": "stopped"}

    # 4. Training dependencies were verified before any model or network access.

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainerCallback, TrainingArguments

    if config.uses_qlora and not torch.cuda.is_available():
        message = "QLoRA needs an NVIDIA CUDA GPU; bitsandbytes 4-bit training is not available here."
        emit({"type": "training.error", "code": "QLORA_DEVICE", "message": message})
        store.update(run_id, status="failed", error=message, finished_at=time.time())
        raise ConfigError([message])

    trl_classes: tuple[Any, Any] | None = None
    if config.is_preference:
        from noelle.training import preference

        try:
            trl_classes = preference.resolve_trl_classes(config.mode)
        except preference.PreferenceTrainerMissing as exc:
            versions = dependency_report()["versions"]
            message = f"{exc} Update TRL in the training environment."
            emit({"type": "training.error", "code": "DEPENDENCY_MISSING", "message": message, "missing": ["trl"],
                  "versions": versions})
            store.update(run_id, status="failed", error=message, finished_at=time.time())
            raise TrainingDependencyError(["trl"], versions) from exc

    source = config.model.local_path or config.model.id
    common: dict[str, Any] = {"trust_remote_code": config.model.trust_remote_code}
    if config.model.revision and not config.model.local_path:
        common["revision"] = config.model.revision
    dtype = torch.bfloat16 if plan.precision == "bf16" and torch.cuda.is_bf16_supported() else torch.float16
    if plan.precision == "nf4":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if plan.precision == "fp32":
        dtype = torch.float32
    if dist.distributed:
        # One full replica per rank on its own GPU; "auto" would shard every rank across all GPUs.
        device_map: Any = {"": dist.local_rank} if torch.cuda.is_available() else None
    else:
        device_map = "auto" if hardware.cuda else None
    model_kwargs: dict[str, Any] = {**common}
    if device_map is not None:
        model_kwargs["device_map"] = device_map
    if config.uses_qlora:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    else:
        model_kwargs["torch_dtype"] = dtype
    emit({"type": "training.preparing", "stage": "model"})
    model = AutoModelForCausalLM.from_pretrained(source, **model_kwargs)
    if config.uses_qlora:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=config.params.gradient_checkpointing)
    elif config.params.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    peft_config = None
    if config.uses_lora:
        targets, used_fallback = _lora_targets(model, config.lora.target_modules)
        if not targets:
            emit({"type": "training.error", "code": "LORA_TARGETS",
                  "message": "None of the selected LoRA target modules exist in this model."})
            raise ConfigError(["No matching LoRA target modules."])
        if used_fallback:
            emit({"type": "training.warning",
                  "message": "The model uses architecture-specific projection names; LoRA targets: "
                             + ", ".join(targets)})
        peft_config = LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha,
                                 lora_dropout=config.lora.dropout, target_modules=targets,
                                 fan_in_fan_out=any(type(module).__name__ == "Conv1D"
                                                    for name, module in model.named_modules()
                                                    if name.rsplit(".", 1)[-1] in targets),
                                 bias=config.lora.bias, task_type=config.lora.task_type)
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
        if config.params.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    ref_model = None
    if config.is_preference:
        if not config.uses_lora:
            # Adapters reuse the base with the adapter disabled; full weights need a frozen copy.
            emit({"type": "training.preparing", "stage": "reference model"})
            ref_model = preference.load_reference_model(AutoModelForCausalLM, source, model_kwargs)
        train_dataset, flattened = preference.build_preference_dataset(train_rows, config.mode, tokenizer)
        eval_dataset = (preference.build_preference_dataset(validation_rows, config.mode, tokenizer)[0]
                        if validation_rows else None)
        if flattened:
            emit({"type": "training.warning",
                  "message": "Chat-format pairs were rendered as plain text (mixed formats or no chat template)."})
    else:
        train_dataset = _conversation_dataset(train_rows)
        eval_dataset = _conversation_dataset(validation_rows) if validation_rows else None

    output_dir = str(store.run_dir(run_id))
    args_kwargs: dict[str, Any] = {
        "output_dir": output_dir, "num_train_epochs": config.params.epochs,
        "per_device_train_batch_size": config.params.batch_size,
        "per_device_eval_batch_size": config.params.batch_size,
        "gradient_accumulation_steps": config.params.gradient_accumulation_steps,
        "learning_rate": config.params.learning_rate,
        "weight_decay": config.params.weight_decay, "lr_scheduler_type": config.params.scheduler,
        "logging_steps": max(config.params.logging_steps, 1), "save_steps": max(config.params.save_steps, 1),
        "save_total_limit": max(config.params.save_total_limit, 1), "seed": config.seed,
        "report_to": [], "remove_unused_columns": False,
        "fp16": dtype == torch.float16, "bf16": dtype == torch.bfloat16,
        "gradient_checkpointing": config.params.gradient_checkpointing,
    }
    if config.params.max_steps > 0:
        args_kwargs["max_steps"] = config.params.max_steps
    if config.trial:
        args_kwargs["save_strategy"] = "no"  # trials are scored, never checkpointed (not even at max_steps)
    if dist.distributed:
        args_kwargs["ddp_find_unused_parameters"] = False
        if config.params.gradient_checkpointing:
            args_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    args_class = trl_classes[1] if trl_classes else TrainingArguments
    accepted = set(inspect.signature(args_class.__init__).parameters)
    if "warmup_ratio" in accepted:
        args_kwargs["warmup_ratio"] = config.params.warmup_ratio
    elif "warmup_steps" in accepted:
        # Transformers 5 removed warmup_ratio; approximate it from the expected step count.
        args_kwargs["warmup_steps"] = max(int(round(plan.expected_steps * config.params.warmup_ratio)), 0)
    args_kwargs = {key: value for key, value in args_kwargs.items() if key in accepted}
    optimizer = config.params.optimizer
    if optimizer == "auto":
        optimizer = "paged_adamw_8bit" if config.uses_qlora else "adamw_torch"
    args_kwargs["optim"] = optimizer
    training_args = None
    if trl_classes is None:
        try:
            training_args = TrainingArguments(**args_kwargs)
        except TypeError as exc:
            emit({"type": "training.error", "code": "TRAINING_ARGS",
                  "message": f"This Transformers version rejected a training argument: {exc}"})
            raise
        if hasattr(training_args, "max_length"):
            training_args.max_length = config.dataset.max_seq_length

    class ProgressCallback(TrainerCallback):
        stop_seen = False

        def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[no-untyped-def]
            logs = logs or {}
            payload = {"step": state.global_step, "total_steps": state.max_steps,
                       "epoch": state.epoch, "loss": logs.get("loss"),
                       "learning_rate": logs.get("learning_rate"),
                       "tokens_per_second": logs.get("train_tokens_per_second"),
                       "gpu_memory_mb": logs.get("gpu_memory_mb") or _gpu_memory_mb()}
            if isinstance(logs.get("eval_loss"), (int, float)):
                payload["eval_loss"] = logs["eval_loss"]
            if trl_classes is not None:
                payload.update(preference.reward_metrics(logs))
            store.add_metric(run_id, payload)
            emit({"type": "training.progress", "run_id": run_id, **payload})

        def on_step_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            # Every DDP rank calls this each step, so the all-reduce inside should_stop() is safe.
            if should_stop(stop_event, dist.world_size):
                control.should_training_stop = True
                control.should_save = not config.trial
                if not self.stop_seen:
                    self.stop_seen = True
                    emit({"type": "training.warning",
                          "message": "Stop requested; saving a checkpoint at the next step."})

        def on_save(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if folder.is_dir():
                size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
                store.add_checkpoint(run_id, folder, step=state.global_step, size_bytes=size)
                emit({"type": "training.checkpoint", "path": str(folder), "step": state.global_step,
                      "size_bytes": size})

    progress = ProgressCallback()
    if trl_classes is not None:
        try:
            trainer, dropped = preference.build_preference_trainer(
                trl_classes[0], trl_classes[1], config=config, model=model, ref_model=ref_model,
                args_kwargs=args_kwargs, train_dataset=train_dataset, eval_dataset=eval_dataset,
                tokenizer=tokenizer, callbacks=[progress])
        except (TypeError, ValueError) as exc:
            message = f"This TRL version rejected a {config.mode.upper()} argument: {exc}"
            emit({"type": "training.error", "code": "TRAINING_ARGS", "message": message})
            store.update(run_id, status="failed", error=message, finished_at=time.time())
            raise
        if dropped:
            emit({"type": "training.warning",
                  "message": "This TRL version ignores these options: " + ", ".join(dropped)})
    else:
        trainer = _build_sft_trainer(_sft_trainer_class(), model, training_args, train_dataset, eval_dataset, None,
                                     tokenizer, config.dataset.max_seq_length, lambda: progress)
    store.update(run_id, status="training", pid=os.getpid())
    resume = config.resume_from or None
    if resume and not Path(resume).exists():  # removed while the model loaded: fail, never restart silently
        message = (f"The checkpoint to resume from no longer exists: {resume}. "
                   "Start a new run to train from the beginning.")
        emit({"type": "training.error", "code": "CHECKPOINT_MISSING", "message": message})
        store.update(run_id, status="failed", error=message, finished_at=time.time())
        _release(model)
        raise ConfigError([message])
    try:
        trainer.train(resume_from_checkpoint=resume)
    except Exception as exc:  # noqa: BLE001
        oom = "out of memory" in str(exc).lower() or "cuda error: out of memory" in str(exc).lower()
        code = "OOM" if oom else "TRAINING_ERROR"
        message = ("Training ran out of GPU memory." if oom else f"Training failed: {exc}")
        recommendations = (["Reduce sequence length", "Reduce batch size", "Enable gradient checkpointing",
                            "Use QLoRA", "Reduce LoRA rank"] if oom else [])
        emit({"type": "training.error", "code": code, "message": message, "detail": str(exc),
              "recommendations": recommendations, "plan": plan.to_dict()})
        store.update(run_id, status="oom" if oom else "failed", error=message, finished_at=time.time())
        _release(model)
        raise
    stopped = progress.stop_seen or _stop_requested(stop_event)
    final = store.final_dir(run_id)
    output: str | None = None
    if not config.trial:  # auto-tune trials are scored, never kept
        final.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final))
        if dist.is_main:
            tokenizer.save_pretrained(str(final))
        output = str(final)
    evaluation = _final_evaluation(trainer, run_id, emit) if eval_dataset is not None and not stopped else {}
    manifest = {
        "run_id": run_id, "status": "stopped" if stopped else "completed", "backend": "transformers",
        "config": config.to_dict(),
        "dataset": {"path": config.dataset.path, "sha256": prepared.report.sha256,
                    "train_rows": len(train_rows), "validation_rows": len(validation_rows),
                    "report": _report_dict(prepared.report)},
        "plan": plan.to_dict(), "versions": _versions(), "hardware": _hardware_dict(hardware),
        "output": output, "checkpoints": [str(item["path"]) for item in store.checkpoints(run_id)],
        "eval": evaluation, "world_size": dist.world_size, "trial": config.trial, "finished_at": time.time(),
    }
    if dist.is_main:
        atomic.atomic_write_text(store.run_dir(run_id) / "manifest.json", json.dumps(manifest, indent=2, default=str))
    del ref_model
    if stopped:
        store.update(run_id, status="stopped", output_path=output,
                     manifest_json=json.dumps(manifest, default=str), finished_at=time.time())
        emit({"type": "training.stopped", "run_id": run_id, "output_path": output, "manifest": manifest})
        _release(model)
        return manifest
    store.update(run_id, status="completed", output_path=output, manifest_json=json.dumps(manifest, default=str),
                 finished_at=time.time())
    emit({"type": "training.completed", "run_id": run_id, "output_path": output, "manifest": manifest})
    _release(model)
    return manifest


def _sft_trainer_class() -> Any:
    from trl import SFTTrainer

    return SFTTrainer


def _build_sft_trainer(trainer_class: Any, model: Any, training_args: Any, train_dataset: Any,
                       eval_dataset: Any, peft_config: Any, tokenizer: Any, max_seq_length: int,
                       callback_class: Any) -> Any:
    """Bridge TRL API changes: SFTConfig (new) vs TrainingArguments + max_seq_length (older)."""
    common = {"model": model, "train_dataset": train_dataset, "eval_dataset": eval_dataset,
              "peft_config": peft_config, "callbacks": [callback_class()]}
    try:
        from trl import SFTConfig

        accepted = set(inspect.signature(SFTConfig.__init__).parameters)
        values = {key: value for key, value in vars(training_args).items()
                  if not key.startswith("_") and value is not None and key in accepted}
        values["max_length"] = max_seq_length
        return trainer_class(**common, args=SFTConfig(**values), processing_class=tokenizer)
    except Exception:  # noqa: BLE001 - older TRL or versions without SFTConfig
        pass
    accepted = set(inspect.signature(trainer_class.__init__).parameters)
    kwargs = {**common, "args": training_args}
    if "processing_class" in accepted:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in accepted:
        kwargs["tokenizer"] = tokenizer
    if "max_length" in accepted:
        kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in accepted:
        kwargs["max_seq_length"] = max_seq_length
    kwargs = {key: value for key, value in kwargs.items() if key in accepted}
    return trainer_class(**kwargs)


def _hardware_dict(hardware: Any) -> dict[str, Any]:
    return {"device": hardware.device, "gpu": hardware.gpu_name, "vram_total_bytes": hardware.vram_total_bytes,
            "vram_usable_bytes": hardware.vram_usable_bytes, "ram_total_bytes": hardware.ram_total_bytes}


def _gpu_memory_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


def _release(model: Any) -> None:
    try:
        del model
        import gc

        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def merge_adapter(base: str, adapter: str, output: str, *, trust_remote_code: bool = False) -> str:
    """Merge a LoRA adapter into a full checkpoint (used by the UI/CLI export action)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16,
                                                 trust_remote_code=trust_remote_code)
    merged = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(target))
    AutoTokenizer.from_pretrained(base, trust_remote_code=trust_remote_code).save_pretrained(str(target))
    return str(target)