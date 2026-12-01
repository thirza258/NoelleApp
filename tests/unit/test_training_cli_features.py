"""``noelle train`` CLI: preference prepare, synth consent, auto-tune confirmation and MLX merge."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pytest

from noelle.training import cli
from noelle.training import config as config_module
from noelle.training.autotune import SubprocessTrialRunner, TrialOutcome
from noelle.training.config import DatasetConfig, ModelConfig, TrainingConfig, save_recipe


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    cli.add_training_arguments(parser)
    return parser.parse_args(argv)


def test_prepare_kto_reports_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "kto.jsonl"
    data.write_text("\n".join(json.dumps(row) for row in [
        {"prompt": "p1", "completion": "c1", "label": True},
        {"prompt": "p2", "completion": "c2", "label": False},
        {"prompt": "p3", "completion": "c3", "label": "maybe"},
    ]) + "\n", encoding="utf-8")
    code = cli.main(_parse(["prepare", "--dataset", str(data), "--output", str(tmp_path / "out"), "--mode", "kto"]))
    output = capsys.readouterr().out
    assert code == 0
    assert "Rows: 3 · valid: 2 · invalid: 1" in output and "desirable 1 · undesirable 1" in output


def test_synth_refuses_cloud_without_consent(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    import noelle.providers.registry as registry

    monkeypatch.setattr(registry, "get_provider", lambda _p: (_ for _ in ()).throw(AssertionError("contacted")))
    doc = tmp_path / "doc.md"
    doc.write_text("Some text.", encoding="utf-8")
    code = cli.main(_parse(["synth", "-i", str(doc), "-o", str(tmp_path / "o.jsonl"), "--cloud", "openai"]))
    assert code == 2 and "Opt in explicitly" in capsys.readouterr().err
    assert not (tmp_path / "o.jsonl").exists()
    code = cli.main(_parse(["synth", "-i", str(doc), "-o", str(tmp_path / "o.jsonl")]))
    assert code == 2 and "--model" in capsys.readouterr().err


def test_run_config_marks_a_started_run_as_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    """A run row created as 'preparing' must not survive a crash before the trainer starts."""
    import noelle.training.trainer as trainer
    from noelle.training.store import TrainingStore

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("dataset vanished")

    monkeypatch.setattr(trainer, "run_training", boom)
    config = TrainingConfig(name="cli", output_name="broken-run", mode="lora", model=ModelConfig(id="org/m"),
                            dataset=DatasetConfig(path=str(tmp_path / "missing.jsonl")))
    assert cli._run_config(config, json_output=False) == 1
    (run,) = TrainingStore().list()
    assert run["status"] == "failed" and "dataset vanished" in (run["error"] or "")


def _recipe(tmp_path: Path) -> Path:
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps({"instruction": f"Q{i}", "output": f"A{i}"}) for i in range(10)) + "\n",
                    encoding="utf-8")
    config = TrainingConfig(name="cli", output_name="cli-run", mode="lora", model=ModelConfig(id="org/m"),
                            dataset=DatasetConfig(path=str(data)))
    return save_recipe(config, tmp_path / "recipe.yaml")


@pytest.mark.parametrize("tty, answer, launched", [(False, "y", 0), (True, "n", 0), (True, "y", 1)])
def test_autotune_launches_only_after_a_yes(tty: bool, answer: str, launched: int, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    losses = iter([1.5, 1.1, 1.3, 1.4])

    def fake_trial(self: Any, trial: Any, cancel_event: Any) -> TrialOutcome:
        return TrialOutcome("completed", eval_loss=next(losses), run_id=f"run-{trial.index}")

    runs: list[TrainingConfig] = []
    monkeypatch.setattr(SubprocessTrialRunner, "__call__", fake_trial)
    monkeypatch.setattr(cli, "_run_config", lambda config, json_output: runs.append(config) or 0)
    stdin = io.StringIO(answer + "\n")
    stdin.isatty = lambda: tty  # type: ignore[method-assign]
    monkeypatch.setattr("sys.stdin", stdin)
    recipe = _recipe(tmp_path)
    code = cli.main(_parse(["autotune", "--config", str(recipe), "--learning-rates", "1e-4,2e-4", "--ranks", "8,16",
                            "--steps", "5", "--eval-samples", "4"]))
    output = capsys.readouterr().out
    assert code == 0 and len(runs) == launched
    assert "1. lr 1.0e-04 · rank 16" in output
    winner = config_module.load_recipe(tmp_path / "recipe.autotuned.yaml")
    assert (winner.params.learning_rate, winner.lora.rank, winner.trial) == (1e-4, 16, False)
    if launched:
        assert runs[0].lora.rank == 16 and runs[0].params.max_steps == 0


def test_mlx_merge_is_refused_off_apple_silicon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(config_module.platform, "system", lambda: "Linux")
    code = cli.main(_parse(["merge", "--backend", "mlx", "--base", str(tmp_path), "--adapter", str(tmp_path),
                            "--output", str(tmp_path / "fused")]))
    assert code == 1 and "Apple Silicon" in capsys.readouterr().err


def test_usage_lists_new_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(argparse.Namespace(train_command=None)) == 1
    usage = capsys.readouterr().err
    assert "synth" in usage and "autotune" in usage
