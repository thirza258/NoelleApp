"""Training page: new modes, backend/GPU options, auto-tune confirmation and synthetic-data section."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from noelle.training.config import DatasetConfig, LoRAConfig, ModelConfig, TrainingConfig  # noqa: E402
from noelle.training.store import TrainingStore  # noqa: E402


class _Settings:
    def __init__(self, **values: Any) -> None:
        self.values = dict(values)

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.values[key] = value


class _Registry:
    def __init__(self) -> None:
        self.models: list[Any] = []

    def list_models(self, only_existing: bool = True) -> list[Any]:
        return []

    def add_adapter(self, record: Any) -> Any:
        return record

    def upsert_model(self, record: Any) -> Any:
        self.models.append(record)
        return record


def _page(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, apple: bool = False,
          **settings: Any) -> Any:
    from noelle.app.ui.pages import training_page
    from noelle.runtime.preflight import MemoryBudget
    from noelle.training.manager import TrainingManager

    monkeypatch.setattr(training_page, "mlx_supported", lambda: apple)
    store = TrainingStore(tmp_path / "training.db")
    registry = _Registry()
    manager = TrainingManager(SimpleNamespace(get=lambda _key, default=None: default), registry, store=store)

    class Hardware:
        gpu = SimpleNamespace(name="GPU", total_memory=24 * 10**9, kind="cuda")

        @staticmethod
        def memory_budget(headroom: float = 0.0) -> MemoryBudget:
            return MemoryBudget(24 * 10**9, headroom, 64 * 10**9, "cuda")

    ctx = SimpleNamespace(settings=_Settings(**settings), registry=registry, hardware=Hardware(), training=manager,
                          extras={}, toast=lambda *_a, **_k: None, open_settings=lambda: None,
                          navigate=lambda _page: None)
    page = training_page.TrainingPage(ctx)
    qtbot.addWidget(page)
    return page


def _dataset(tmp_path: Path) -> Path:
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps({"prompt": "Hi", "chosen": "Hello", "rejected": "No"}) + "\n", encoding="utf-8")
    return path


def test_page_offers_preference_modes_and_builds_their_config(qtbot: Any, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    page = _page(qtbot, tmp_path, monkeypatch)
    modes = [page.mode_combo.itemData(i) for i in range(page.mode_combo.count())]
    assert modes == ["lora", "qlora", "full", "continued_pretrain", "dpo", "kto"]
    assert not page.pref_beta.isEnabled()
    page.model_id.setText("org/model")
    page.dataset_path.setText(str(_dataset(tmp_path)))
    page.mode_combo.setCurrentIndex(modes.index("dpo"))
    assert page.pref_beta.isEnabled() and not page.kto_desirable.isEnabled()
    assert "chosen" in page.format_help.text()
    assert [page.pref_loss.itemData(i) for i in range(3)] == ["sigmoid", "hinge", "ipo"]
    page.pref_adapter.setCurrentIndex(page.pref_adapter.findData("full"))
    assert not page.lora_rank.isEnabled()
    page.pref_beta.setValue(0.25)
    config = page._config()
    config.validate()
    assert config.mode == "dpo" and config.preference.adapter == "full" and config.preference.beta == 0.25
    page._refresh_plan()
    assert "DPO (full)" in page.plan_risk.text()
    assert any("frozen reference copy" in note for note in page._plan.notes)

    page.mode_combo.setCurrentIndex(modes.index("kto"))
    assert page.kto_desirable.isEnabled() and page.batch_size.value() == 2
    assert page.pref_loss.itemData(0) == "kto" and "label" in page.format_help.text()
    page.shutdown()


def test_recipes_round_trip_through_the_form(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    page = _page(qtbot, tmp_path, monkeypatch)
    recipe = TrainingConfig(name="kto-run", output_name="kto-run", mode="kto", model=ModelConfig(id="org/model"),
                            dataset=DatasetConfig(path=str(_dataset(tmp_path))), lora=LoRAConfig(rank=8, alpha=16))
    recipe.params.batch_size = 4
    recipe.params.max_steps = 77
    recipe.params.eval_samples = 41
    recipe.params.seed = 7
    recipe.params.warmup_ratio = 0.11
    recipe.params.weight_decay = 0.013
    recipe.params.scheduler = "linear"
    recipe.params.optimizer = "adamw_torch"
    recipe.params.save_total_limit = 1
    recipe.params.logging_steps = 3
    recipe.params.gpu_ids = [1, 2]
    recipe.params.num_gpus = 2
    recipe.dataset.drop_invalid = False
    recipe.mlx.mask_prompt = True
    recipe.seed = 9
    recipe.preference.loss_type = "apo_zero_unpaired"
    recipe.preference.desirable_weight = 1.3
    recipe.preference.adapter = "qlora"
    page._populate_form(recipe)
    rebuilt = page._config()
    assert rebuilt.mode == "kto" and rebuilt.preference.loss_type == "apo_zero_unpaired"
    assert rebuilt.preference.desirable_weight == 1.3 and rebuilt.preference.adapter == "qlora"
    assert rebuilt.params.batch_size == 4 and rebuilt.lora.rank == 8
    # Values the form does not expose survive a load -> start round trip.
    assert (rebuilt.params.max_steps, rebuilt.params.eval_samples) == (77, 41)
    assert rebuilt.params.seed == 7 and rebuilt.params.warmup_ratio == 0.11
    assert rebuilt.params.scheduler == "linear" and rebuilt.params.optimizer == "adamw_torch"
    assert rebuilt.params.save_total_limit == 1 and rebuilt.params.logging_steps == 3
    assert rebuilt.params.gpu_ids == [1, 2] and rebuilt.dataset.drop_invalid is False
    assert rebuilt.mlx.mask_prompt is True and rebuilt.seed == 9 and rebuilt.name == "kto-run"
    page.shutdown()


def test_mlx_backend_only_on_apple_silicon(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    linux = _page(qtbot, tmp_path, monkeypatch, apple=False)
    assert [linux.backend_combo.itemData(i) for i in range(linux.backend_combo.count())] == ["transformers"]
    assert not linux.backend_combo.isEnabled()
    linux.shutdown()

    mac = _page(qtbot, tmp_path / "mac", monkeypatch, apple=True)
    assert mac.backend_combo.findData("mlx") == 1
    mac.backend_combo.setCurrentIndex(1)
    assert mac.mlx_layers.isEnabled() and mac.mlx_fuse.isEnabled() and not mac.precision.isEnabled()
    mac.mlx_layers.setValue(0)  # "All"
    mac.model_id.setText("org/model")
    mac.dataset_path.setText(str(_dataset(tmp_path)))
    config = mac._config()
    assert config.backend == "mlx" and config.mlx.num_layers == -1
    mac.mode_combo.setCurrentIndex(mac.mode_combo.findData("full"))
    assert mac.backend_combo.currentData() == "transformers"  # MLX trains LoRA only
    mac.shutdown()


def test_gpu_count_unlocks_multi_gpu_plans(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.training.distributed import CudaGpu

    page = _page(qtbot, tmp_path, monkeypatch)
    assert not page.num_gpus.isEnabled() and page._cuda_gpus is None  # never probed during construction
    page._gpus_detected([CudaGpu(0, "RTX", 24 * 2**30), CudaGpu(1, "RTX", 24 * 2**30)])
    assert page.num_gpus.isEnabled() and page.num_gpus.maximum() == 2
    page.model_id.setText("org/model")
    page.dataset_path.setText(str(_dataset(tmp_path)))
    page.num_gpus.setValue(2)
    assert page._config().world_size == 2
    assert page._plan is not None and page._plan.num_gpus == 2 and "per GPU × 2" in page.plan_risk.text()
    page.shutdown()


def test_autotune_full_run_needs_confirmation(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.ui.pages import training_page
    from PySide6.QtWidgets import QMessageBox

    page = _page(qtbot, tmp_path, monkeypatch)
    assert not page.autotune_launch_btn.isEnabled()
    launches: list[bool] = []
    best = SimpleNamespace(label="lr 1.0e-04 · rank 16", eval_loss=1.2, train_loss=1.5)
    page._autotune = SimpleNamespace(running=False, best=lambda: best, ranking=lambda: [], trials=[],
                                     launch_best=lambda *, confirmed: launches.append(confirmed) or "run-full",
                                     dispose=lambda: None)
    page._update_start_state()
    assert page.autotune_launch_btn.isEnabled()
    monkeypatch.setattr(training_page.QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    page._launch_autotune_best()
    assert launches == []
    monkeypatch.setattr(training_page.QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    page._launch_autotune_best()
    assert launches == [True]
    page.shutdown()


def test_synthetic_data_section_defaults_to_local(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.ui.pages import training_page
    from PySide6.QtWidgets import QMessageBox

    page = _page(qtbot, tmp_path, monkeypatch, **{"privacy.local_only": True})
    assert not page.synth_cloud.isChecked() and not page.synth_provider.isEnabled()
    asked: list[bool] = []
    monkeypatch.setattr(training_page.QMessageBox, "question",
                        lambda *a, **k: asked.append(True) or QMessageBox.StandardButton.Yes)
    page.synth_cloud.setChecked(True)  # Local only: refused without even asking
    assert not page.synth_cloud.isChecked() and asked == [] and "Local only" in page.synth_status.text()
    page.ctx.settings.set("privacy.local_only", False)
    page.synth_cloud.setChecked(True)
    assert page.synth_cloud.isChecked() and asked == [True] and page.synth_provider.isEnabled()
    page.synth_docs.addItem(str(tmp_path / "doc.md"))
    page.synth_output.setText(str(tmp_path / "out.jsonl"))
    page.synth_cloud.setChecked(False)
    page._start_synth()  # no model and no runtime: a clear message, nothing started
    assert "local text model" in page.synth_status.text() and page.synth_btn.isEnabled()
    page.shutdown()


def test_run_actions_follow_adapter_and_backend(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    page = _page(qtbot, tmp_path, monkeypatch)
    store = page.manager.store
    config = TrainingConfig(name="dpo-lora", output_name="dpo-lora", mode="dpo", model=ModelConfig(id="org/m"),
                            dataset=DatasetConfig(path=str(_dataset(tmp_path))))
    run = store.create(config)
    output = store.final_dir(run["id"])
    output.mkdir(parents=True)
    store.update(run["id"], status="completed", output_path=str(output))
    page.refresh_runs(select=run["id"])
    assert page.merge_btn.isEnabled() and not page.eval_btn.isEnabled()

    mlx = TrainingConfig.from_dict({**config.to_dict(), "name": "mlx-run", "mode": "lora", "backend": "mlx"})
    mlx_run = store.create(mlx)
    mlx_output = store.final_dir(mlx_run["id"])
    mlx_output.mkdir(parents=True)
    store.update(mlx_run["id"], status="completed", output_path=str(mlx_output))
    page.refresh_runs(select=mlx_run["id"])
    assert "MLX" in page.run_list.currentItem().text()
    assert page.merge_btn.isEnabled() and not page.eval_btn.isEnabled()
    assert "MLX" in page.merge_btn.toolTip()
    page.shutdown()
