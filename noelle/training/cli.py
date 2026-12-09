"""``noelle train`` CLI: prepare datasets, plan, run, auto-tune, synthesize and inspect local fine-tuning."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

from noelle.training.config import ConfigError, TrainingConfig, estimate_plan, mlx_supported, save_recipe
from noelle.training.dataset import analyze_dataset, prepare_dataset
from noelle.training.hardware import hardware_info
from noelle.training.store import TrainingStore
from noelle.storage import atomic

COMMANDS = ("run", "prepare", "plan", "merge", "synth", "autotune", "doctor", "list", "status")


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="train_command")

    run = sub.add_parser("run", help="start a training run from a recipe (YAML or JSON)")
    run.add_argument("--config", required=True)
    run.add_argument("--json", action="store_true", help="emit newline-delimited JSON events")
    run.add_argument("--resume", default=None, help="resume from a checkpoint directory")

    prepare = sub.add_parser("prepare", help="normalize, split and report a dataset")
    prepare.add_argument("--dataset", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--mode", choices=("sft", "dpo", "kto"), default="sft",
                         help="sft: chat/instruction/text rows; dpo: prompt/chosen/rejected; "
                              "kto: prompt/completion/label")
    prepare.add_argument("--max-seq-length", type=int, default=1024)
    prepare.add_argument("--max-prompt-length", type=int, default=512, help="DPO/KTO prompt length report limit")
    prepare.add_argument("--validation-ratio", type=float, default=0.1)
    prepare.add_argument("--no-dedupe", action="store_true")
    prepare.add_argument("--trim-long", action="store_true")
    prepare.add_argument("--json", action="store_true")

    plan = sub.add_parser("plan", help="estimate memory, time and risk for a recipe")
    plan.add_argument("--config", required=True)
    plan.add_argument("--json", action="store_true")

    merge = sub.add_parser("merge", help="merge a LoRA adapter into a full checkpoint")
    merge.add_argument("--base", required=True)
    merge.add_argument("--adapter", required=True)
    merge.add_argument("--output", required=True)
    merge.add_argument("--backend", choices=("transformers", "mlx"), default="transformers",
                       help="mlx fuses an mlx-lm adapter (Apple Silicon)")
    merge.add_argument("--trust-remote-code", action="store_true")

    synth = sub.add_parser("synth", help="generate a synthetic ChatML dataset from your documents")
    synth.add_argument("--input", "-i", nargs="+", required=True, help="TXT, Markdown, PDF or DOCX files (or folders)")
    synth.add_argument("--output", "-o", required=True, help="output JSONL (ChatML, for `noelle train prepare`)")
    synth.add_argument("--model", "-m", default=None, help="downloaded local text model used for generation")
    synth.add_argument("--device", default=None, help="device for the private local worker")
    synth.add_argument("--pairs-per-chunk", type=int, default=3)
    synth.add_argument("--chunk-tokens", type=int, default=512)
    synth.add_argument("--max-chunks", type=int, default=0, help="0 = every chunk")
    synth.add_argument("--max-new-tokens", type=int, default=768)
    synth.add_argument("--temperature", type=float, default=0.7)
    synth.add_argument("--dpo", action="store_true", help="also write DPO preference pairs to <output>.dpo.jsonl")
    synth.add_argument("--language", default=None, help="drop samples in another language (en, id, es, fr, de, pt, it, nl)")
    synth.add_argument("--system-prompt", default=None, help="system message added to every sample")
    synth.add_argument("--min-answer-chars", type=int, default=20)
    synth.add_argument("--max-answer-chars", type=int, default=4000)
    synth.add_argument("--cloud", default=None, metavar="PROVIDER",
                       help="generate with a cloud provider (openai, openrouter) instead; needs --allow-cloud")
    synth.add_argument("--cloud-model", default=None)
    synth.add_argument("--allow-cloud", action="store_true",
                       help="consent to sending document excerpts to the cloud provider")
    synth.add_argument("--json", action="store_true")

    autotune = sub.add_parser("autotune", help="rank short trial runs (learning rate x LoRA rank), then confirm "
                                               "the full run")
    autotune.add_argument("--config", required=True)
    autotune.add_argument("--learning-rates", default="5e-5,1e-4,2e-4")
    autotune.add_argument("--ranks", default="8,16", help="LoRA ranks (ignored for full fine-tuning)")
    autotune.add_argument("--steps", type=int, default=30, help="optimizer steps per trial")
    autotune.add_argument("--eval-samples", type=int, default=64, help="validation rows each trial is scored on")
    autotune.add_argument("--save-winner", default=None, help="path for the winning recipe (YAML)")
    autotune.add_argument("--json", action="store_true")

    listing = sub.add_parser("list", help="list recent training runs")
    listing.add_argument("--limit", type=int, default=20)
    listing.add_argument("--json", action="store_true")

    status = sub.add_parser("status", help="show one training run")
    status.add_argument("run_id")
    status.add_argument("--json", action="store_true")

    doctor = sub.add_parser("doctor", help="check that the training packages are installed")
    doctor.add_argument("--json", action="store_true")


def _human_event(event: dict[str, Any]) -> str | None:
    kind = event.get("type")
    if kind == "training.progress":
        loss = event.get("loss")
        return (f"step {event.get('step') or 0}/{event.get('total_steps') or '?'}"
                + (f"  loss {loss:.4f}" if isinstance(loss, (int, float)) else ""))
    if kind == "training.checkpoint":
        return f"checkpoint saved: {event.get('path')}"
    if kind == "training.dataset":
        report = event.get("report") or {}
        return f"dataset: {report.get('train', 0)} train / {report.get('validation', 0)} validation rows"
    if kind == "training.eval":
        loss = event.get("eval_loss")
        return f"validation loss {loss:.4f}" if isinstance(loss, (int, float)) else None
    if kind == "training.error":
        return f"error: {event.get('message')}"
    if kind == "training.completed":
        return f"completed: {event.get('output_path')}"
    if kind == "training.warning":
        return f"warning: {event.get('message')}"
    return None


def _print_plan(plan: Any) -> None:
    adapter = f" · {plan.adapter}" if getattr(plan, "adapter", "") and plan.adapter != plan.mode else ""
    print(f"Mode: {plan.mode}{adapter} ({plan.precision}) · backend {getattr(plan, 'backend', 'transformers')}")
    print(f"Risk: {plan.risk}")
    print(f"Effective batch: {plan.effective_batch} · expected steps: {plan.expected_steps}")
    if getattr(plan, "num_gpus", 1) > 1:
        total = plan.total_vram_bytes or 0
        print(f"GPUs: {plan.num_gpus} (DDP) · {total / 1e9:.1f} GB VRAM across all GPUs")
    if plan.estimated_vram_bytes:
        print(f"Estimated VRAM: {plan.estimated_vram_bytes / 1e9:.1f} GB" + (" per GPU" if plan.num_gpus > 1 else ""))
    if getattr(plan, "reference_model_bytes", 0):
        print(f"Reference model: {plan.reference_model_bytes / 1e9:.1f} GB (frozen copy)")
    print(f"Estimated RAM: {plan.estimated_ram_bytes / 1e9:.1f} GB")
    print(f"Estimated disk: {plan.disk_bytes / 1e9:.1f} GB")
    print(f"Estimated time: {plan.estimated_seconds / 60:.0f} min")
    for note in plan.notes:
        print(f"  note: {note}")


def _install_stop(event: threading.Event, message: str, extra: Any = None) -> None:
    def request_stop(_signum: int, _frame: Any) -> None:
        event.set()
        if extra is not None:
            extra()
        print(message, file=sys.stderr)

    try:
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
    except ValueError:  # not the main thread (embedded use)
        pass


def _run_config(config: TrainingConfig, *, json_output: bool) -> int:
    store = TrainingStore()
    run = store.create(config)
    run_id = run["id"]
    atomic.atomic_write_text(store.config_path(run_id), json.dumps(config.to_dict(), indent=2, default=str))
    print(f"Training run {run_id}", file=sys.stderr if json_output else sys.stdout)
    stop_event = threading.Event()
    _install_stop(stop_event, "Stopping after the current step…")

    def emit(event: dict[str, Any]) -> None:
        if json_output:
            print(json.dumps(event, default=str), flush=True)
            return
        text = _human_event(event)
        if text:
            print(text, flush=True)

    from noelle.training.trainer import TrainingDependencyError, run_training

    def mark_failed(message: str) -> None:
        """The run row was created as 'preparing'; never leave it there when the worker never starts."""
        try:
            store.update(run_id, status="failed", error=message, finished_at=time.time())
        except Exception:  # noqa: BLE001 - reporting the original failure matters more
            pass

    started = time.monotonic()
    try:
        manifest = run_training(config, run_id, store, emit, stop_event)
    except TrainingDependencyError as exc:
        message = "Missing training dependencies: " + ", ".join(exc.missing)
        mark_failed(message)
        print(message, file=sys.stderr)
        return 2
    except ConfigError as exc:
        message = f"Invalid configuration: {exc}"
        mark_failed(message)
        print(message, file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the run is already recorded as failed
        mark_failed(f"Training failed: {exc}")
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    if not json_output:
        elapsed = time.monotonic() - started
        print(f"Done in {elapsed / 60:.1f} min · output: {manifest.get('output')}")
    return 0


def _run(args: argparse.Namespace) -> int:
    try:
        config = TrainingConfig.from_file(args.config)
        config.validate()
    except Exception as exc:  # noqa: BLE001 - hand-edited recipes are user input
        print(f"Invalid training configuration: {exc}", file=sys.stderr)
        return 2
    if args.resume:
        config.resume_from = str(args.resume)
    if config.world_size > 1:
        return _run_multi_gpu(config, json_output=args.json)
    return _run_config(config, json_output=args.json)


def _run_multi_gpu(config: TrainingConfig, *, json_output: bool) -> int:
    """DDP: one ``train-worker`` per GPU under ``accelerate launch``; rank 0 streams the events."""
    import subprocess

    from noelle.runtime.client import PACKAGE_PARENT
    from noelle.training.distributed import accelerate_command, multi_gpu_problem, select_gpu_ids

    problem = multi_gpu_problem(python=None if getattr(sys, "frozen", False) else sys.executable,
                                requested=config.world_size)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    store = TrainingStore()
    run_id = store.create(config)["id"]
    config_path = store.config_path(run_id)
    atomic.atomic_write_text(config_path, json.dumps(config.to_dict(), indent=2, default=str))
    command = accelerate_command(sys.executable, run_id, config_path,
                                 select_gpu_ids(config.world_size, config.params.gpu_ids))
    print(f"Training run {run_id} on {config.world_size} GPUs", file=sys.stderr if json_output else sys.stdout)
    environment = dict(os.environ)
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = PACKAGE_PARENT + (os.pathsep + existing if existing else "")
    environment["PYTHONUNBUFFERED"] = "1"
    stop_event = threading.Event()

    def write_marker() -> None:
        try:
            (store.run_dir(run_id) / "stop.requested").write_text("stop\n", encoding="utf-8")
        except OSError:
            pass

    _install_stop(stop_event, "Stopping after the current step…", write_marker)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, env=environment, text=True, encoding="utf-8",
                               errors="replace", stdin=subprocess.DEVNULL)
    assert process.stdout is not None
    for line in process.stdout:
        if json_output:
            print(line.rstrip(), flush=True)
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        text = _human_event(event) if isinstance(event, dict) else None
        if text:
            print(text, flush=True)
    return process.wait()


def _prepare(args: argparse.Namespace) -> int:
    try:
        report = analyze_dataset(args.dataset, max_seq_length=args.max_seq_length,
                                 validation_ratio=args.validation_ratio, mode=args.mode,
                                 max_prompt_length=args.max_prompt_length)
        prepared = prepare_dataset(args.dataset, args.output, max_seq_length=args.max_seq_length,
                                   validation_ratio=args.validation_ratio, dedupe=not args.no_dedupe,
                                   trim_long=args.trim_long, mode=args.mode, max_prompt_length=args.max_prompt_length)
    except Exception as exc:  # noqa: BLE001 - malformed datasets are user input
        print(f"Could not prepare the dataset: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(prepared.to_dict(), indent=2, default=str))
        return 0
    print(f"Rows: {report.rows} · valid: {report.valid} · invalid: {report.invalid} · "
          f"duplicates: {report.duplicates}")
    print(f"Tokens: avg {report.avg_tokens:.1f} · max {report.max_tokens} · "
          f"over limit: {report.very_long}")
    if report.preference:
        stats = report.preference
        if args.mode == "kto":
            print(f"Examples: {stats.get('examples', 0)} · desirable {stats.get('desirable', 0)} · "
                  f"undesirable {stats.get('undesirable', 0)}")
        else:
            print(f"Pairs: {stats.get('examples', 0)} · identical pairs: {stats.get('identical_pairs', 0)} · "
                  f"long prompts: {stats.get('long_prompts', 0)}")
    for warning in report.warnings:
        print(f"  warning: {warning}")
    print(f"Split: {prepared.report.train} train / {prepared.report.validation} validation")
    print(f"Prepared: {prepared.train_path} and {prepared.validation_path}")
    return 0


def _plan(args: argparse.Namespace) -> int:
    try:
        config = TrainingConfig.from_file(args.config)
        config.validate()
        report = analyze_dataset(config.dataset.path, max_seq_length=config.dataset.max_seq_length,
                                 validation_ratio=config.dataset.validation_ratio,
                                 mode=config.mode if config.is_preference else "sft",
                                 max_prompt_length=config.preference.max_prompt_length)
    except Exception as exc:  # noqa: BLE001 - invalid recipes/datasets are user input
        print(f"Could not plan this run: {exc}", file=sys.stderr)
        return 2
    hardware = hardware_info()
    plan = estimate_plan(config, hardware, dataset_samples=report.training_examples,
                         dataset_avg_tokens=int(report.avg_tokens))
    if args.json:
        print(json.dumps({"plan": plan.to_dict(), "dataset": report.to_dict(),
                          "hardware": {"device": hardware.device, "gpu": hardware.gpu_name,
                                       "vram_total_bytes": hardware.vram_total_bytes,
                                       "ram_total_bytes": hardware.ram_total_bytes,
                                       "gpu_count": hardware.gpu_count}}, indent=2, default=str))
        return 0
    _print_plan(plan)
    return 1 if plan.risk == "UNSUPPORTED" else 0


def _merge(args: argparse.Namespace) -> int:
    try:
        if args.backend == "mlx":
            from noelle.training.mlx_backend import fuse_mlx_adapter

            output = fuse_mlx_adapter(args.base, args.adapter, args.output, trust_remote_code=args.trust_remote_code)
        else:
            from noelle.training.trainer import merge_adapter

            output = merge_adapter(args.base, args.adapter, args.output, trust_remote_code=args.trust_remote_code)
    except Exception as exc:  # noqa: BLE001 - CLI reports the failure and returns non-zero
        print(f"Merge failed: {exc}", file=sys.stderr)
        return 1
    print(output)
    return 0


def _synth_model_payload(name: str) -> dict[str, Any]:
    from noelle.app.services.model_registry import get_registry, remote_code_trusted
    from noelle.config import get_settings
    from noelle.runtime.hub_cache import cached_snapshot_path
    from noelle.training.synth import SynthError

    registry = get_registry()
    record = registry.find_by_api_name(name) or registry.get_model(name)
    if record is not None and record.exists_on_disk():
        return record.worker_payload(get_settings())
    if cached_snapshot_path(name) is not None:
        return {"model_id": name, "task": "text-generation", "precision": "auto",
                "trust_remote_code": remote_code_trusted(get_settings(), name)}
    raise SynthError(f"'{name}' is not downloaded. Download it in Noelle first (or with `noelle download`).")


def _synth(args: argparse.Namespace) -> int:
    from noelle.training.synth import (
        CloudConsentError,
        CloudGenerator,
        SynthError,
        SynthOptions,
        WorkerGenerator,
        generate_dataset,
    )

    options = SynthOptions(pairs_per_chunk=args.pairs_per_chunk, chunk_tokens=args.chunk_tokens,
                           max_chunks=args.max_chunks, max_new_tokens=args.max_new_tokens,
                           temperature=args.temperature, preference_pairs=args.dpo, language=args.language,
                           system_prompt=args.system_prompt, min_answer_chars=args.min_answer_chars,
                           max_answer_chars=args.max_answer_chars)
    worker = None
    try:
        options.validate()
        if args.cloud:
            from noelle.config import get_settings

            generator: Any = CloudGenerator(args.cloud, args.cloud_model, allow_cloud=args.allow_cloud,
                                            local_only=bool(get_settings().get("privacy.local_only")))
        else:
            if not args.model:
                print("Choose --model (a downloaded local text model), or --cloud PROVIDER with --allow-cloud.",
                      file=sys.stderr)
                return 2
            payload = _synth_model_payload(args.model)
            from noelle.runtime.client import spawn_worker

            print("Starting a private local model worker…", file=sys.stderr)
            worker = spawn_worker(parent_pid=os.getpid(), device=args.device)
            generator = WorkerGenerator(payload, endpoint=worker.endpoint, token=worker.token)
    except CloudConsentError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (SynthError, OSError, RuntimeError, TimeoutError) as exc:
        print(f"Could not start generation: {exc}", file=sys.stderr)
        if worker is not None:
            worker.stop()
        return 1
    cancel = threading.Event()
    _install_stop(cancel, "Cancelling after the current generation…", generator.cancel)

    def progress(update: dict[str, Any]) -> None:
        if not args.json:
            print(f"chunk {update['chunk']}/{update['chunks']} · accepted {update['accepted']} · "
                  f"pairs {update['pairs']} · rejected {update['rejected']}", file=sys.stderr, flush=True)

    try:
        report = generate_dataset(args.input, args.output, generator, options, on_progress=progress,
                                  cancel_event=cancel)
    except SynthError as exc:
        print(f"Synthetic data generation failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if worker is not None:
            worker.stop()
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"Accepted {report.accepted} sample(s) from {report.processed_chunks}/{report.chunks} chunk(s) of "
              f"{report.documents} document(s)." + (" Cancelled." if report.cancelled else ""))
        if report.rejected:
            print("Filtered: " + ", ".join(f"{reason} {count}" for reason, count in sorted(report.rejected.items())))
        for error in report.errors:
            print(f"  note: {error}")
        if report.output_path:
            print(f"Dataset: {report.output_path}")
        if report.pairs_path:
            print(f"DPO pairs: {report.pairs_path}")
    return 0 if report.accepted else 1


def _autotune(args: argparse.Namespace) -> int:
    from noelle.training.autotune import (
        AutotuneError,
        Autotuner,
        AutotuneSpec,
        SubprocessTrialRunner,
        parse_floats,
        parse_ints,
        winning_config,
    )

    try:
        config = TrainingConfig.from_file(args.config)
        config.validate()
        spec = AutotuneSpec(learning_rates=parse_floats(args.learning_rates), lora_ranks=parse_ints(args.ranks),
                            max_steps=args.steps, eval_samples=args.eval_samples)
        if config.world_size > 1:
            raise AutotuneError(["Auto-tune trials run on one GPU; set training.num_gpus to 1 in the recipe."])
        store = TrainingStore()

        def on_event(trial: Any, event: dict[str, Any]) -> None:
            text = _human_event(event)
            if text and not args.json:
                print(f"[trial {trial.index}] {text}", file=sys.stderr, flush=True)

        tuner = Autotuner(config, spec, SubprocessTrialRunner(store, on_event=on_event))
    except (AutotuneError, ConfigError, ValueError, OSError) as exc:
        print(f"Could not start auto-tune: {exc}", file=sys.stderr)
        return 2
    cancel = threading.Event()
    _install_stop(cancel, "Stopping the current trial; no further trials will start…")
    if not args.json:
        print(f"Auto-tune: {len(tuner.trials)} trial(s) of {spec.max_steps} step(s), scored on up to "
              f"{spec.eval_samples} validation row(s).")
    ranking = tuner.run(cancel_event=cancel, on_trial=lambda trial: None if args.json else print(
        f"trial {trial.index}/{len(tuner.trials)} {trial.label}: {trial.status}", flush=True))
    best = tuner.best()
    winner_path: Path | None = None
    if best is not None:
        source = Path(args.config)
        winner_path = Path(args.save_winner) if args.save_winner else source.with_name(f"{source.stem}.autotuned.yaml")
        save_recipe(winning_config(config, best), winner_path)
    if args.json:
        print(json.dumps({"ranking": [trial.to_dict() for trial in ranking],
                          "best": best.to_dict() if best else None,
                          "winner_recipe": str(winner_path) if winner_path else None,
                          "cancelled": tuner.cancelled}, indent=2))
    else:
        print("Ranking (lower validation loss is better):")
        for position, trial in enumerate(ranking, start=1):
            loss = trial.eval_loss if trial.eval_loss is not None else trial.train_loss
            metric = "val" if trial.eval_loss is not None else "train"
            score = f"{metric} loss {loss:.4f}" if loss is not None else trial.error or "no loss"
            print(f"  {position}. {trial.label:<24} {trial.status:<10} {score}")
    if best is None or winner_path is None:
        print("No trial finished with a usable loss; nothing to launch.", file=sys.stderr)
        return 1
    print(f"Winning recipe saved to {winner_path}", file=sys.stderr if args.json else sys.stdout)
    if cancel.is_set() or args.json or not sys.stdin.isatty():
        # Never launch without a person confirming it.
        print(f"Start the full run with: noelle train run --config {winner_path}",
              file=sys.stderr if args.json else sys.stdout)
        return 0
    try:
        answer = input(f"Start the full run with {best.label} now? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        print(f"Not started. Run it later with: noelle train run --config {winner_path}")
        return 0
    return int(tuner.launch_full_run(lambda winner: _run_config(winner, json_output=False), confirmed=True))


def _list(args: argparse.Namespace) -> int:
    runs = TrainingStore().list(args.limit)
    if args.json:
        print(json.dumps(runs, indent=2, default=str))
        return 0
    if not runs:
        print("No training runs yet.")
        return 0
    for run in runs:
        step = f"{run.get('step') or 0}/{run.get('total_steps') or '?'}"
        loss = run.get("loss")
        loss_text = f" loss={loss:.4f}" if isinstance(loss, (int, float)) else ""
        print(f"{run['id']}  {run['status']:<10} {run['mode']:<8} step {step}{loss_text}")
    return 0


def _doctor(args: argparse.Namespace) -> int:
    import importlib

    from noelle.training.distributed import list_cuda_gpus
    from noelle.training.trainer import dependency_report

    report = dependency_report()
    load_errors: dict[str, str] = {}
    for name in ("torch", "transformers", "datasets", "accelerate", "peft", "trl"):
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - report the exact import problem
            load_errors[name] = str(exc)
    report["load_errors"] = load_errors
    compatible = report["compatible"] and not load_errors
    report["compatible"] = compatible
    versions = report["versions"]
    mlx_versions = {name: versions.get(name) for name in ("mlx", "mlx-lm")}
    report["mlx"] = {"apple_silicon": mlx_supported(), "versions": mlx_versions,
                     "ready": mlx_supported() and all(mlx_versions.values())}
    report["cuda_gpus"] = len(list_cuda_gpus())
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    elif compatible:
        listed = ", ".join(f"{name} {version}" for name, version in versions.items()
                           if version and name not in ("mlx", "mlx-lm"))
        print(f"Training packages are ready: {listed}")
        if not report["bitsandbytes"]:
            print("bitsandbytes is not installed; LoRA and full fine-tuning are available, QLoRA is not.")
    else:
        problems = list(report["missing"]) + [f"{name} ({error})" for name, error in load_errors.items()
                                             if name not in report["missing"]]
        print("Training packages are not usable: " + ", ".join(problems), file=sys.stderr)
        print("Create an environment with the training profile, or install them for this Python.",
              file=sys.stderr)
    if not args.json:
        if report["mlx"]["ready"]:
            print(f"MLX backend: ready (mlx {mlx_versions['mlx']}, mlx-lm {mlx_versions['mlx-lm']}).")
        elif mlx_supported():
            print("MLX backend: install mlx and mlx-lm (the mlx profile) to train LoRA adapters with MLX.")
        if report["cuda_gpus"] > 1:
            print(f"CUDA GPUs: {report['cuda_gpus']} (multi-GPU DDP available).")
    return 0 if compatible else 1


def _status(args: argparse.Namespace) -> int:
    store = TrainingStore()
    run = store.get(args.run_id)
    if run is None:
        print(f"Training run not found: {args.run_id}", file=sys.stderr)
        return 1
    if args.json:
        payload = {**run, "checkpoints": store.checkpoints(args.run_id),
                   "metrics": store.metrics(args.run_id, limit=500)}
        print(json.dumps(payload, indent=2, default=str))
        return 0
    print(f"Run: {run['id']}")
    print(f"Status: {run['status']}  Mode: {run['mode']}  Model: {run.get('model_id')}")
    print(f"Step: {run.get('step') or 0}/{run.get('total_steps') or '?'}  Loss: {run.get('loss')}")
    evaluation = (run.get("manifest") or {}).get("eval") or {}
    if isinstance(evaluation, dict) and evaluation.get("eval_loss") is not None:
        print(f"Validation loss: {evaluation['eval_loss']}")
    if run.get("error"):
        print(f"Error: {run['error']}")
    if run.get("output_path"):
        print(f"Output: {run['output_path']}")
    for checkpoint in store.checkpoints(args.run_id):
        print(f"  checkpoint {checkpoint.get('step')}: {checkpoint['path']}")
    return 0


def main(args: argparse.Namespace) -> int:
    command = getattr(args, "train_command", None)
    handlers = {"run": _run, "prepare": _prepare, "plan": _plan, "merge": _merge, "synth": _synth,
                "autotune": _autotune, "doctor": _doctor, "list": _list, "status": _status}
    handler = handlers.get(command or "")
    if handler is None:
        print("Usage: noelle train {" + ",".join(COMMANDS) + "}", file=sys.stderr)
        return 1
    return handler(args)
