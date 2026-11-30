"""Auto-tune: grid, ranking by validation loss, and no full run without explicit confirmation."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtCore import QObject, Signal

from noelle.training.autotune import (
    AutotuneError,
    Autotuner,
    AutotuneSpec,
    Trial,
    TrialOutcome,
    build_trials,
    outcome_from_run,
    rank_trials,
)
from noelle.training.config import DatasetConfig, LoRAConfig, ModelConfig, TrainingConfig, TrainingParams
from noelle.training.store import TrainingStore

LOSSES = {(5e-5, 8): 1.9, (5e-5, 16): 1.7, (1e-4, 8): 1.4, (1e-4, 16): 1.2, (2e-4, 8): float("nan"),
          (2e-4, 16): 1.3}


def _base(tmp_path: Path) -> TrainingConfig:
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("\n".join(json.dumps({"instruction": f"Q{i}", "output": f"A{i}"}) for i in range(20)) + "\n",
                       encoding="utf-8")
    return TrainingConfig(name="Support bot", output_name="support-bot", mode="lora", model=ModelConfig(id="org/m"),
                          dataset=DatasetConfig(path=str(dataset), validation_ratio=0.05),
                          lora=LoRAConfig(rank=16, alpha=32), params=TrainingParams(epochs=3.0, save_steps=50))


class FakeRunner:
    def __init__(self) -> None:
        self.trials: list[Trial] = []

    def __call__(self, trial: Trial, cancel_event: threading.Event | None) -> TrialOutcome:
        self.trials.append(trial)
        if (trial.learning_rate, trial.lora_rank) == (5e-5, 8):
            return TrialOutcome("failed", error="CUDA error", run_id=f"run-{trial.index}")
        return TrialOutcome("completed", eval_loss=LOSSES[(trial.learning_rate, trial.lora_rank)], train_loss=2.0,
                            run_id=f"run-{trial.index}")


def test_trial_grid_is_short_and_scored(tmp_path: Path) -> None:
    base = _base(tmp_path)
    trials = build_trials(base, AutotuneSpec(max_steps=12, eval_samples=16))
    assert [(t.learning_rate, t.lora_rank) for t in trials] == list(LOSSES)
    for trial in trials:
        config = trial.config
        config.validate()
        assert config.trial and config.params.max_steps == 12 and config.params.eval_samples == 16
        assert config.params.save_steps == 13 and config.dataset.validation_ratio == 0.1
        assert config.lora.alpha == config.lora.rank * 2  # alpha/rank scaling kept
        assert config.output_name.startswith("support-bot-trial")
    assert base.params.max_steps == 0 and not base.trial  # the base recipe is untouched
    full = TrainingConfig.from_dict({**base.to_dict(), "mode": "full"})
    assert [t.lora_rank for t in build_trials(full, AutotuneSpec(learning_rates=[1e-5, 2e-5]))] == [None, None]


def test_spec_validation_caps_the_grid(tmp_path: Path) -> None:
    with pytest.raises(AutotuneError, match="at most 12"):
        build_trials(_base(tmp_path), AutotuneSpec(learning_rates=[1e-5, 2e-5, 5e-5, 1e-4, 2e-4],
                                                   lora_ranks=[4, 8, 16]))
    with pytest.raises(AutotuneError, match="Learning rates"):
        build_trials(_base(tmp_path), AutotuneSpec(learning_rates=[0.0]))


def test_ranking_and_confirmation_gate(tmp_path: Path) -> None:
    base = _base(tmp_path)
    runner = FakeRunner()
    launched: list[TrainingConfig] = []
    tuner = Autotuner(base, AutotuneSpec(), runner)
    ranking = tuner.run()
    assert len(runner.trials) == 6 and launched == []  # trials only; nothing else started
    assert [(t.learning_rate, t.lora_rank) for t in ranking] == [(1e-4, 16), (2e-4, 16), (1e-4, 8), (5e-5, 16),
                                                                 (2e-4, 8), (5e-5, 8)]
    assert ranking[-1].status == "failed" and math.isnan(LOSSES[(2e-4, 8)]) and ranking[-2].eval_loss is None
    with pytest.raises(AutotuneError, match="Confirm"):
        tuner.launch_full_run(launched.append, confirmed=False)
    assert launched == []
    tuner.launch_full_run(launched.append, confirmed=True)
    assert len(launched) == 1
    winner = launched[0]
    assert (winner.params.learning_rate, winner.lora.rank, winner.lora.alpha) == (1e-4, 16, 32)
    assert not winner.trial and winner.params.max_steps == 0 and winner.params.epochs == 3.0
    assert winner.params.save_steps == 50 and winner.output_name == "support-bot"


def test_cancel_marks_remaining_trials(tmp_path: Path) -> None:
    cancel = threading.Event()

    def runner(trial: Trial, event: threading.Event | None) -> TrialOutcome:
        cancel.set()
        return TrialOutcome("stopped", train_loss=2.5)

    tuner = Autotuner(_base(tmp_path), AutotuneSpec(learning_rates=[1e-4, 2e-4], lora_ranks=[8]), runner)
    ranking = tuner.run(cancel_event=cancel)
    assert tuner.cancelled and [t.status for t in tuner.trials] == ["stopped", "cancelled"]
    assert tuner.best() is None and rank_trials(ranking)[0].status == "stopped"
    with pytest.raises(AutotuneError, match="usable loss"):
        tuner.launch_full_run(lambda _c: None, confirmed=True)


def test_outcome_from_run_reads_the_manifest() -> None:
    outcome = outcome_from_run({"id": "r", "status": "completed", "loss": 1.5, "manifest": {"eval": {"eval_loss": 1.1}}})
    assert (outcome.status, outcome.eval_loss, outcome.train_loss, outcome.run_id) == ("completed", 1.1, 1.5, "r")
    assert outcome_from_run(None).status == "failed"


# ---------------------------------------------------------- app session


class FakeManager(QObject):
    job_finished = Signal(str, bool)
    job_updated = Signal(str)

    def __init__(self, store: TrainingStore) -> None:
        super().__init__()
        self.store = store
        self.started: list[TrainingConfig] = []
        self.active: set[str] = set()

    def has_active_run(self) -> bool:
        return bool(self.active)

    def is_active(self, run_id: str) -> bool:
        return run_id in self.active

    def start(self, config: TrainingConfig) -> str:
        if self.active:
            raise RuntimeError("Another training run is active.")
        run_id = self.store.create(config)["id"]
        self.started.append(config)
        self.active.add(run_id)
        return run_id

    def stop(self, run_id: str) -> None:
        self.finish(run_id, "stopped", None)

    def get(self, run_id: str) -> dict[str, Any] | None:
        return self.store.get(run_id)

    def finish(self, run_id: str, status: str, eval_loss: float | None) -> None:
        self.store.update(run_id, status=status, loss=2.0,
                          manifest_json=json.dumps({"eval": {"eval_loss": eval_loss} if eval_loss else {}}))
        self.job_finished.emit(run_id, status == "completed")  # the process is still exiting here
        self.active.discard(run_id)
        self.job_updated.emit(run_id)  # emitted once the process is gone


def test_session_runs_trials_one_at_a_time_and_waits_for_confirmation(qtbot: Any, tmp_path: Path) -> None:
    from noelle.training.manager import AutotuneSession

    store = TrainingStore(tmp_path / "training.db")
    manager = FakeManager(store)
    session = AutotuneSession(manager, _base(tmp_path), AutotuneSpec(learning_rates=[1e-4, 2e-4], lora_ranks=[8]))
    finished: list[bool] = []
    session.finished.connect(finished.append)
    session.start()
    assert len(manager.started) == 1 and session.running
    for loss in (0.9, 0.7):
        manager.finish(session.current.run_id, "completed", loss)
    assert finished == [True] and not session.running
    assert len(manager.started) == 2 and all(config.trial for config in manager.started)  # no full run yet
    assert [t.eval_loss for t in session.ranking()] == [0.7, 0.9]
    with pytest.raises(AutotuneError, match="Confirm"):
        session.launch_best(confirmed=False)
    assert len(manager.started) == 2
    session.launch_best(confirmed=True)
    assert len(manager.started) == 3
    full = manager.started[-1]
    assert not full.trial and full.params.learning_rate == 2e-4 and full.params.max_steps == 0
    session.dispose()


def test_session_respects_active_runs_and_cancel(qtbot: Any, tmp_path: Path) -> None:
    from noelle.training.manager import AutotuneSession

    store = TrainingStore(tmp_path / "training.db")
    manager = FakeManager(store)
    manager.active.add("someone-else")
    session = AutotuneSession(manager, _base(tmp_path), AutotuneSpec(learning_rates=[1e-4, 2e-4], lora_ranks=[8]))
    with pytest.raises(AutotuneError, match="Another training run"):
        session.start()
    manager.active.clear()
    finished: list[bool] = []
    session.finished.connect(finished.append)
    session.start()
    session.cancel()
    assert finished == [False] and len(manager.started) == 1
    assert [t.status for t in session.trials] == ["stopped", "cancelled"]


def test_trial_runs_are_never_registered(qtbot: Any, tmp_path: Path) -> None:
    from noelle.training.manager import TrainingManager

    store = TrainingStore(tmp_path / "training.db")
    registry = SimpleNamespace(added=[], add_adapter=lambda record: registry.added.append(record),
                               upsert_model=lambda record: registry.added.append(record))
    manager = TrainingManager(SimpleNamespace(get=lambda _k, default=None: default), registry, store=store)
    trial = build_trials(_base(tmp_path), AutotuneSpec(learning_rates=[1e-4], lora_ranks=[8]))[0]
    run = store.create(trial.config)
    output = store.final_dir(run["id"])
    output.mkdir(parents=True)
    manager._apply_event(run["id"], {"type": "training.completed", "output_path": str(output), "manifest": {}})
    assert registry.added == []
