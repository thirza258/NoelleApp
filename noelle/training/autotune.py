"""Auto-tune: a short, confirmed hyper-parameter search. It is not an autonomous agent.

Auto-tune runs a small grid of trial runs one after another (learning rate x LoRA rank), each for
a few optimizer steps and evaluated on a small validation split. It ranks them by validation loss
and proposes the winning configuration. The full run never starts on its own: launching it needs
an explicit confirmation from the user (a dialog in the app, a prompt in the terminal).

Trials are ordinary training runs marked ``trial: true``. They respect the single-active-run rule,
can be stopped like any run, and are never saved as models or registered in the library.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from noelle.storage import atomic
from noelle.training.config import ConfigError, TrainingConfig

MAX_TRIALS = 12
DEFAULT_LEARNING_RATES = (5e-5, 1e-4, 2e-4)
DEFAULT_RANKS = (8, 16)


class AutotuneError(ConfigError):
    """Invalid search, nothing to rank, or a launch without confirmation."""


def parse_floats(text: str | Iterable[Any]) -> list[float]:
    items = text.split(",") if isinstance(text, str) else list(text)
    values: list[float] = []
    for item in items:
        item = str(item).strip()
        if item:
            values.append(float(item))
    return values


def parse_ints(text: str | Iterable[Any]) -> list[int]:
    items = text.split(",") if isinstance(text, str) else list(text)
    values: list[int] = []
    for item in items:
        item = str(item).strip()
        if item:
            values.append(int(item))
    return values


@dataclass
class AutotuneSpec:
    learning_rates: list[float] = field(default_factory=lambda: list(DEFAULT_LEARNING_RATES))
    lora_ranks: list[int] = field(default_factory=lambda: list(DEFAULT_RANKS))
    max_steps: int = 30  # optimizer steps per trial
    eval_samples: int = 64  # validation rows each trial is scored on
    validation_ratio: float = 0.1  # minimum validation split for trials

    def trial_count(self, config: TrainingConfig) -> int:
        ranks = len(self.lora_ranks) if config.uses_lora else 1
        return len(self.learning_rates) * max(ranks, 1)

    def validate(self, config: TrainingConfig) -> None:
        problems: list[str] = []
        if not self.learning_rates:
            problems.append("Give at least one learning rate to try.")
        if any(not math.isfinite(rate) or rate <= 0 or rate > 1e-1 for rate in self.learning_rates):
            problems.append("Learning rates must be greater than 0 and at most 0.1.")
        if config.uses_lora:
            if not self.lora_ranks:
                problems.append("Give at least one LoRA rank to try.")
            if any(rank < 1 or rank > 512 for rank in self.lora_ranks):
                problems.append("LoRA ranks must be between 1 and 512.")
        if self.max_steps < 1:
            problems.append("Each trial needs at least one training step.")
        if self.eval_samples < 1:
            problems.append("Each trial needs at least one validation sample.")
        if not 0.0 < self.validation_ratio <= 0.5:
            problems.append("The trial validation split must be in (0, 0.5].")
        count = self.trial_count(config)
        if count > MAX_TRIALS:
            problems.append(f"{count} trials requested; auto-tune runs at most {MAX_TRIALS}.")
        if problems:
            raise AutotuneError(problems)


@dataclass
class Trial:
    index: int
    learning_rate: float
    lora_rank: int | None
    config: TrainingConfig
    run_id: str | None = None
    status: str = "pending"  # pending | running | completed | failed | stopped | oom | cancelled
    eval_loss: float | None = None
    train_loss: float | None = None
    error: str | None = None

    @property
    def label(self) -> str:
        text = f"lr {self.learning_rate:.1e}"
        return text + (f" · rank {self.lora_rank}" if self.lora_rank else "")

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "learning_rate": self.learning_rate, "lora_rank": self.lora_rank,
                "run_id": self.run_id, "status": self.status, "eval_loss": self.eval_loss,
                "train_loss": self.train_loss, "error": self.error, "label": self.label}


@dataclass
class TrialOutcome:
    status: str
    eval_loss: float | None = None
    train_loss: float | None = None
    run_id: str | None = None
    error: str | None = None


TrialRunner = Callable[[Trial, "threading.Event | None"], TrialOutcome]


def _copy(config: TrainingConfig) -> TrainingConfig:
    return TrainingConfig.from_dict(config.to_dict())


def build_trials(base: TrainingConfig, spec: AutotuneSpec) -> list[Trial]:
    """Expand the grid into short trial configurations (same data split for a fair comparison)."""
    spec.validate(base)
    ranks: list[int | None] = list(spec.lora_ranks) if base.uses_lora else [None]
    combos = [(rate, rank) for rate in spec.learning_rates for rank in ranks]
    trials: list[Trial] = []
    for index, (rate, rank) in enumerate(combos, start=1):
        config = _copy(base)
        config.trial = True
        config.resume_from = None
        config.params.learning_rate = float(rate)
        if rank is not None:
            # Keep the adapter's scaling (alpha / rank) fixed so only capacity changes.
            config.lora.alpha = max(int(round(rank * base.lora.alpha / max(base.lora.rank, 1))), 1)
            config.lora.rank = int(rank)
        config.params.max_steps = spec.max_steps
        config.params.eval_samples = spec.eval_samples
        config.params.save_steps = spec.max_steps + 1  # no intermediate checkpoints
        config.params.save_total_limit = 1
        config.params.logging_steps = 1
        config.dataset.validation_ratio = max(config.dataset.validation_ratio, spec.validation_ratio)
        config.name = f"{base.name} (trial {index}/{len(combos)})"
        config.output_name = f"{base.output_name[:70]}-trial{index}"
        trials.append(Trial(index, float(rate), int(rank) if rank is not None else None, config))
    return trials


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def rank_trials(trials: Iterable[Trial]) -> list[Trial]:
    """Completed trials by validation loss, then by training loss; failed/NaN trials last."""

    def key(trial: Trial) -> tuple[int, float, int]:
        completed = trial.status == "completed"
        eval_loss = _finite(trial.eval_loss)
        train_loss = _finite(trial.train_loss)
        if completed and eval_loss is not None:
            return 0, eval_loss, trial.index
        if completed and train_loss is not None:
            return 1, train_loss, trial.index
        return 2, math.inf, trial.index

    return sorted(trials, key=key)


def best_trial(trials: Iterable[Trial]) -> Trial | None:
    ranked = rank_trials(trials)
    if not ranked:
        return None
    top = ranked[0]
    usable = top.status == "completed" and (_finite(top.eval_loss) is not None or _finite(top.train_loss) is not None)
    return top if usable else None


def winning_config(base: TrainingConfig, trial: Trial) -> TrainingConfig:
    """The base recipe (epochs, checkpoints, data) with the winner's learning rate and rank."""
    config = _copy(base)
    config.trial = False
    config.resume_from = None
    config.params.learning_rate = trial.learning_rate
    if trial.lora_rank is not None:
        config.lora.rank = trial.lora_rank
        config.lora.alpha = trial.config.lora.alpha
    return config


def apply_outcome(trial: Trial, outcome: TrialOutcome) -> None:
    trial.status = outcome.status
    trial.eval_loss = _finite(outcome.eval_loss)
    trial.train_loss = _finite(outcome.train_loss)
    trial.run_id = outcome.run_id or trial.run_id
    trial.error = outcome.error


class Autotuner:
    """Sequential driver used by the CLI and tests (the app drives trials through the manager)."""

    def __init__(self, base: TrainingConfig, spec: AutotuneSpec, runner: TrialRunner) -> None:
        self.base = base
        self.spec = spec
        self.runner = runner
        self.trials = build_trials(base, spec)
        self.cancelled = False

    def run(self, *, cancel_event: threading.Event | None = None,
            on_trial: Callable[[Trial], None] | None = None) -> list[Trial]:
        for trial in self.trials:
            if cancel_event is not None and cancel_event.is_set():
                self.cancelled = True
                trial.status = "cancelled"
                continue
            trial.status = "running"
            if on_trial:
                on_trial(trial)
            try:
                apply_outcome(trial, self.runner(trial, cancel_event))
            except Exception as exc:  # noqa: BLE001 - one broken trial must not end the search
                trial.status = "failed"
                trial.error = str(exc)
            if on_trial:
                on_trial(trial)
        return self.ranking()

    def ranking(self) -> list[Trial]:
        return rank_trials(self.trials)

    def best(self) -> Trial | None:
        return best_trial(self.trials)

    def launch_full_run(self, launcher: Callable[[TrainingConfig], Any], *, confirmed: bool) -> Any:
        """Start the full run with the winning configuration; refuses without explicit confirmation."""
        if not confirmed:
            raise AutotuneError(["Confirm the winning configuration before starting the full run."])
        best = self.best()
        if best is None:
            raise AutotuneError(["No trial finished with a usable loss; nothing to launch."])
        return launcher(winning_config(self.base, best))


def outcome_from_run(run: dict[str, Any] | None, *, eval_loss: float | None = None) -> TrialOutcome:
    """Read a finished trial run record (status, final losses) from the training store."""
    if run is None:
        return TrialOutcome("failed", error="The trial run record is missing.")
    manifest = run.get("manifest") or {}
    evaluation = manifest.get("eval") if isinstance(manifest.get("eval"), dict) else {}
    value = eval_loss if eval_loss is not None else evaluation.get("eval_loss")
    return TrialOutcome(str(run.get("status") or "failed"), eval_loss=_finite(value),
                        train_loss=_finite(run.get("loss")), run_id=run.get("id"), error=run.get("error"))


class SubprocessTrialRunner:
    """Runs each trial in its own ``noelle train-worker`` process, so GPU memory is freed in between."""

    def __init__(self, store: Any, *, python: str | None = None,
                 on_event: Callable[[Trial, dict[str, Any]], None] | None = None) -> None:
        self.store = store
        self.python = python
        self.on_event = on_event

    def command(self, run_id: str, config_path: str) -> list[str]:
        from noelle.runtime.client import worker_command

        prefix = [self.python, "-m", "noelle"] if self.python else worker_command()
        return prefix + ["train-worker", "--run-id", run_id, "--config", config_path]

    def __call__(self, trial: Trial, cancel_event: threading.Event | None) -> TrialOutcome:
        from noelle.runtime.client import PACKAGE_PARENT

        run = self.store.create(trial.config)
        run_id = run["id"]
        trial.run_id = run_id
        config_path = self.store.config_path(run_id)
        atomic.atomic_write_text(config_path, json.dumps(trial.config.to_dict(), indent=2, default=str))
        environment = dict(os.environ)
        existing = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = PACKAGE_PARENT + (os.pathsep + existing if existing else "")
        environment["PYTHONUNBUFFERED"] = "1"
        environment["NOELLE_TRAINING_WORKER"] = "1"
        log_path = self.store.log_path(run_id)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        eval_loss: float | None = None
        with log_path.open("a", encoding="utf-8") as log_file:
            process = subprocess.Popen(self.command(run_id, str(config_path)), stdout=subprocess.PIPE,
                                       stderr=log_file, stdin=subprocess.DEVNULL, env=environment, text=True,
                                       encoding="utf-8", errors="replace")
            finished = threading.Event()

            def watch_cancel() -> None:
                while not finished.wait(0.5):
                    if cancel_event is not None and cancel_event.is_set():
                        try:
                            (self.store.run_dir(run_id) / "stop.requested").write_text("stop\n", encoding="utf-8")
                        except OSError:
                            process.terminate()
                        return

            threading.Thread(target=watch_cancel, name="autotune-cancel", daemon=True).start()
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if event.get("type") == "training.eval":
                        eval_loss = _finite(event.get("eval_loss"))
                    if self.on_event:
                        self.on_event(trial, event)
                process.wait()
            finally:
                finished.set()
        run = self.store.get(run_id)
        if run is not None and run.get("status") not in ("completed", "failed", "oom", "stopped"):
            self.store.update(run_id, status="failed", error=f"Training worker exited (code {process.returncode}).")
            run = self.store.get(run_id)
        return outcome_from_run(run, eval_loss=eval_loss)
