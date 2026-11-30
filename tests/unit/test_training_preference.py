"""DPO/KTO: config validation, dataset normalization, TRL trainer selection and plan memory."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from noelle.training.config import (
    ConfigError,
    DatasetConfig,
    HardwareInfo,
    ModelConfig,
    PreferenceConfig,
    TrainingConfig,
    TrainingParams,
    estimate_plan,
    missing_packages,
)
from noelle.training.dataset import analyze_dataset, normalize_preference_row, prepare_dataset
from noelle.training import preference


def _write(path: Path, rows: list[Any]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _config(tmp_path: Path, mode: str = "dpo", **preference_changes: Any) -> TrainingConfig:
    dataset = _write(tmp_path / "pairs.jsonl", [{"prompt": "Hi", "chosen": "Hello!", "rejected": "Go away."}])
    config = TrainingConfig(name="pref", output_name="pref-run", mode=mode, model=ModelConfig(id="org/tiny"),
                            dataset=DatasetConfig(path=str(dataset)),
                            params=TrainingParams(batch_size=2 if mode == "kto" else 1))
    for key, value in preference_changes.items():
        setattr(config.preference, key, value)
    return config


# ------------------------------------------------------------------- config


def test_preference_modes_validate_and_roundtrip(tmp_path: Path) -> None:
    config = _config(tmp_path, "dpo", beta=0.2, loss_type="ipo", max_prompt_length=256, adapter="lora")
    config.validate()
    assert config.is_preference and config.uses_lora and not config.uses_qlora
    restored = TrainingConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored.mode == "dpo"
    assert restored.preference == PreferenceConfig(adapter="lora", beta=0.2, loss_type="ipo", max_prompt_length=256)
    kto = _config(tmp_path, "kto", desirable_weight=1.5)
    kto.validate()
    assert kto.preference.resolved_loss("kto") == "kto"


def test_old_recipes_load_with_preference_defaults() -> None:
    config = TrainingConfig.from_dict({"name": "x", "mode": "lora", "model": {"id": "m"}, "dataset": {"path": "d"}})
    assert config.backend == "transformers" and config.trial is False
    assert config.preference == PreferenceConfig()
    assert config.params.num_gpus == 1 and config.params.max_steps == 0


@pytest.mark.parametrize("changes, expected", [
    ({"beta": 0.0}, "beta"),
    ({"loss_type": "kto"}, "Loss type 'kto' is not available for DPO"),
    ({"adapter": "prefix"}, "LoRA, QLoRA or full"),
    ({"max_prompt_length": 4096}, "Max prompt length"),
])
def test_dpo_validation_rejects_bad_values(tmp_path: Path, changes: dict[str, Any], expected: str) -> None:
    config = _config(tmp_path, "dpo", **changes)
    with pytest.raises(ConfigError) as info:
        config.validate()
    assert expected in str(info.value)


def test_kto_needs_batch_of_two_and_positive_weights(tmp_path: Path) -> None:
    config = _config(tmp_path, "kto", undesirable_weight=0.0)
    config.params.batch_size = 1
    with pytest.raises(ConfigError) as info:
        config.validate()
    text = str(info.value)
    assert "batch size of at least 2" in text
    assert "weights must be greater than zero" in text
    config.preference.loss_type = "apo_zero_unpaired"
    config.preference.undesirable_weight = 1.0
    config.validate()  # the KL batch requirement applies to the "kto" loss only


def test_missing_packages_follow_the_adapter(tmp_path: Path) -> None:
    config = _config(tmp_path, "dpo", adapter="qlora")
    report = {"versions": {name: "1" for name in ("torch", "transformers", "datasets", "accelerate", "peft", "trl")},
              "bitsandbytes": False}
    assert missing_packages(report, config) == ["bitsandbytes"]
    config.preference.adapter = "lora"
    assert missing_packages(report, config) == []


# ------------------------------------------------------------------ dataset


def test_dpo_rows_normalize_standard_chat_and_implicit_prompts() -> None:
    examples, error, schema = normalize_preference_row({"prompt": " Q ", "chosen": "good", "rejected": "bad"}, "dpo")
    assert error is None and schema == "preference"
    assert examples == [{"prompt": "Q", "chosen": "good", "rejected": "bad"}]

    chat = {"prompt": [{"role": "system", "content": "Be nice"}, {"role": "user", "content": "Hi"}],
            "chosen": [{"role": "assistant", "content": "Hello"}], "rejected": "Bye"}
    examples, error, schema = normalize_preference_row(chat, "dpo")
    assert error is None and schema == "preference_chat"
    assert examples[0]["rejected"] == [{"role": "assistant", "content": "Bye"}]  # one format per row

    implicit = {"chosen": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}],
                "rejected": [{"from": "human", "value": "2+2?"}, {"from": "gpt", "value": "5"}]}
    examples, error, _schema = normalize_preference_row(implicit, "dpo")
    assert error is None
    assert examples[0]["prompt"] == [{"role": "user", "content": "2+2?"}]
    assert examples[0]["chosen"] == [{"role": "assistant", "content": "4"}]


@pytest.mark.parametrize("row, message", [
    ({"prompt": "Q", "chosen": "same", "rejected": "same"}, "identical"),
    ({"prompt": "Q", "chosen": "yes"}, "missing rejected"),
    ({"chosen": "a", "rejected": "b"}, "missing prompt"),
    ({"prompt": [{"role": "assistant", "content": "x"}], "chosen": "a", "rejected": "b"}, "no user turn"),
    ("not an object", "not an object"),
])
def test_invalid_dpo_rows_are_reported(row: Any, message: str) -> None:
    examples, error, _schema = normalize_preference_row(row, "dpo")
    assert examples == [] and message in str(error)


def test_kto_labels_and_paired_rows() -> None:
    for value, expected in ((True, True), ("false", False), (1, True), ("thumbs_down", False), ("Good", True)):
        examples, error, _schema = normalize_preference_row({"prompt": "p", "completion": "c", "label": value}, "kto")
        assert error is None and examples[0]["label"] is expected
    _examples, error, _schema = normalize_preference_row({"prompt": "p", "completion": "c", "label": "maybe"}, "kto")
    assert "label" in str(error)
    examples, error, schema = normalize_preference_row({"prompt": "p", "chosen": "a", "rejected": "b"}, "kto")
    assert error is None and schema == "unpaired_from_pairs"
    assert [(item["completion"], item["label"]) for item in examples] == [("a", True), ("b", False)]


def test_analyze_preference_dataset_counts_and_skips_invalid(tmp_path: Path) -> None:
    path = _write(tmp_path / "dpo.jsonl", [
        {"prompt": "Q1", "chosen": "A good answer", "rejected": "A bad answer"},
        {"prompt": "Q1", "chosen": "A good answer", "rejected": "A bad answer"},
        {"prompt": "Q2", "chosen": "same", "rejected": "same"},
        {"prompt": "Q3", "chosen": "only chosen"},
        {"prompt": [{"role": "user", "content": "Q4"}], "chosen": [{"role": "assistant", "content": "x"}],
         "rejected": [{"role": "assistant", "content": "y"}]},
    ])
    report = analyze_dataset(path, mode="dpo", validation_ratio=0.0)
    assert report.rows == 5 and report.valid == 2 and report.duplicates == 1 and report.invalid == 2
    assert report.preference["identical_pairs"] == 1 and report.preference["conversational"] == 1
    assert report.training_examples == 2 and report.train == 2
    assert any("missing rejected" in error for error in report.errors)
    assert "preview" not in json.dumps(report.preference)


def test_prepare_kto_requires_both_labels_and_reports_balance(tmp_path: Path) -> None:
    only_good = _write(tmp_path / "good.jsonl", [{"prompt": f"p{i}", "completion": "c", "label": True}
                                                for i in range(3)])
    with pytest.raises(ValueError, match="desirable"):
        prepare_dataset(only_good, tmp_path / "out1", mode="kto")
    report = analyze_dataset(only_good, mode="kto")
    assert any("both desirable" in error for error in report.errors)

    mixed = _write(tmp_path / "mixed.jsonl", [
        {"prompt": "p1", "completion": "c1", "label": True},
        {"prompt": "p2", "completion": "c2", "label": "bad"},
        {"prompt": "p3", "chosen": "a", "rejected": "b"},
    ])
    prepared = prepare_dataset(mixed, tmp_path / "out2", mode="kto", validation_ratio=0.0)
    rows = [json.loads(line) for line in prepared.train_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and {row["label"] for row in rows} == {True, False}
    assert all(set(row) == {"prompt", "completion", "label"} for row in rows)
    assert prepared.report.preference["desirable"] == 2 and prepared.report.preference["undesirable"] == 2


# ------------------------------------------------------------------ trainer


class _FakeConfig:
    def __init__(self, output_dir: str = "", learning_rate: float = 0.0, beta: float = 0.1, loss_type: str = "",
                 max_length: int = 0, max_prompt_length: int = 0, max_completion_length: int = 0,
                 desirable_weight: float = 1.0, undesirable_weight: float = 1.0, optim: str = "",
                 per_device_train_batch_size: int = 1) -> None:
        self.__dict__.update(locals())
        del self.__dict__["self"]


class _NarrowConfig:  # a TRL release without max_prompt_length/max_completion_length
    def __init__(self, output_dir: str = "", beta: float = 0.1, loss_type: str = "", max_length: int = 0) -> None:
        self.output_dir, self.beta, self.loss_type, self.max_length = output_dir, beta, loss_type, max_length


class _FakeTrainer:
    def __init__(self, model: Any = None, ref_model: Any = None, args: Any = None, train_dataset: Any = None,
                 eval_dataset: Any = None, processing_class: Any = None, callbacks: Any = None,
                 peft_config: Any = None) -> None:
        self.model, self.ref_model, self.args = model, ref_model, args
        self.train_dataset, self.eval_dataset = train_dataset, eval_dataset
        self.processing_class, self.callbacks, self.peft_config = processing_class, callbacks, peft_config


def _fake_trl(monkeypatch: pytest.MonkeyPatch, *, kto_location: str = "trl") -> None:
    trl = types.ModuleType("trl")
    trl.DPOTrainer, trl.DPOConfig = type("DPOTrainer", (_FakeTrainer,), {}), _FakeConfig
    monkeypatch.setitem(sys.modules, "trl", trl)
    if kto_location == "trl":
        trl.KTOTrainer, trl.KTOConfig = type("KTOTrainer", (_FakeTrainer,), {}), _FakeConfig
    else:
        experimental = types.ModuleType("trl.experimental")
        kto = types.ModuleType("trl.experimental.kto")
        kto.KTOTrainer, kto.KTOConfig = type("KTOTrainer", (_FakeTrainer,), {}), _FakeConfig
        monkeypatch.setitem(sys.modules, "trl.experimental", experimental)
        monkeypatch.setitem(sys.modules, "trl.experimental.kto", kto)


def test_dpo_selects_dpotrainer_with_preference_args_and_peft_reference(monkeypatch: pytest.MonkeyPatch,
                                                                       tmp_path: Path) -> None:
    _fake_trl(monkeypatch)
    trainer_class, config_class = preference.resolve_trl_classes("dpo")
    assert trainer_class.__name__ == "DPOTrainer"
    config = _config(tmp_path, "dpo", beta=0.3, loss_type="ipo", max_prompt_length=300)
    config.dataset.max_seq_length = 1024
    callback = object()
    trainer, dropped = preference.build_preference_trainer(
        trainer_class, config_class, config=config, model="peft-model", ref_model=None,
        args_kwargs={"output_dir": "/runs/x", "learning_rate": 5e-6, "optim": "adamw_torch", "unknown_arg": 1},
        train_dataset="train", eval_dataset=None, tokenizer="tok", callbacks=[callback])
    assert dropped == []
    assert trainer.ref_model is None  # PEFT: TRL uses the adapter-disabled base as the reference
    assert trainer.peft_config is None  # the model is already wrapped
    assert trainer.processing_class == "tok" and trainer.callbacks == [callback]
    args = trainer.args
    assert (args.beta, args.loss_type, args.max_length, args.max_prompt_length, args.max_completion_length) == \
        (0.3, "ipo", 1024, 300, 724)
    assert args.learning_rate == 5e-6 and args.output_dir == "/runs/x"
    assert not hasattr(args, "unknown_arg")


def test_kto_resolves_from_experimental_and_passes_weights(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_trl(monkeypatch, kto_location="experimental")
    trainer_class, config_class = preference.resolve_trl_classes("kto")
    assert trainer_class.__name__ == "KTOTrainer"
    config = _config(tmp_path, "kto", desirable_weight=1.33, undesirable_weight=0.8, adapter="full")
    reference = object()
    trainer, _dropped = preference.build_preference_trainer(
        trainer_class, config_class, config=config, model="model", ref_model=reference, args_kwargs={},
        train_dataset="t", eval_dataset="e", tokenizer="tok", callbacks=[])
    assert trainer.ref_model is reference
    assert (trainer.args.loss_type, trainer.args.desirable_weight, trainer.args.undesirable_weight) == ("kto", 1.33, 0.8)


def test_missing_trl_trainer_is_a_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    trl = types.ModuleType("trl")
    monkeypatch.setitem(sys.modules, "trl", trl)
    for name in ("trl.experimental", "trl.experimental.kto", "trl.trainer"):
        monkeypatch.setitem(sys.modules, name, None)  # import raises ImportError
    with pytest.raises(preference.PreferenceTrainerMissing) as info:
        preference.resolve_trl_classes("kto")
    assert info.value.kind == "KTO" and "trl" in info.value.tried


def test_older_trl_drops_unknown_preference_options(tmp_path: Path) -> None:
    config = _config(tmp_path, "dpo")
    args, dropped = preference.build_preference_config(_NarrowConfig, config, {"output_dir": "o"})
    assert dropped == ["max_prompt_length", "max_completion_length"]
    assert args.beta == 0.1 and args.loss_type == "sigmoid"


def test_full_weight_reference_model_is_frozen() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class Model:
        frozen = False
        evaluating = False

        @classmethod
        def from_pretrained(cls, source: str, **kwargs: Any) -> Model:
            calls.append((source, kwargs))
            return cls()

        def requires_grad_(self, flag: bool) -> Model:
            self.frozen = not flag
            return self

        def eval(self) -> Model:
            self.evaluating = True
            return self

    reference = preference.load_reference_model(Model, "/models/base", {"torch_dtype": "bf16", "device_map": "auto"})
    assert reference.frozen and reference.evaluating
    assert calls == [("/models/base", {"torch_dtype": "bf16", "device_map": "auto"})]


def test_preference_records_render_chat_without_template() -> None:
    rows = [{"prompt": [{"role": "user", "content": "Hi"}], "chosen": [{"role": "assistant", "content": "Hello"}],
             "rejected": [{"role": "assistant", "content": "Bye"}]}]
    records, flattened = preference.preference_records(rows, "dpo", types.SimpleNamespace(chat_template=None))
    assert flattened and records == [{"prompt": "user: Hi\nassistant: ", "chosen": "Hello", "rejected": "Bye"}]
    records, flattened = preference.preference_records(rows, "dpo", types.SimpleNamespace(chat_template="{{x}}"))
    assert not flattened and records[0]["prompt"] == rows[0]["prompt"]
    kto, _ = preference.preference_records([{"prompt": "p", "completion": "c", "label": 1}], "kto", None)
    assert kto == [{"prompt": "p", "completion": "c", "label": True}]


def test_reward_metrics_keep_numbers_only() -> None:
    logs = {"rewards/margins": 0.5, "rewards/accuracies": 0.75, "rewards/chosen": "x", "loss": 0.1}
    assert preference.reward_metrics(logs) == {"reward_margin": 0.5, "reward_accuracy": 0.75}


# --------------------------------------------------------------------- plan


def test_plan_adds_reference_memory_only_without_peft(tmp_path: Path) -> None:
    hardware = HardwareInfo(device="cuda", gpu_name="GPU", vram_total_bytes=80 * 10**9, vram_usable_bytes=72 * 10**9,
                            ram_total_bytes=128 * 10**9, gpu_count=1, gpu_memory=(80 * 10**9,))
    full = _config(tmp_path, "dpo", adapter="full")
    lora = _config(tmp_path, "dpo", adapter="lora")
    sft = TrainingConfig(name="s", output_name="s", mode="full", model=ModelConfig(id="m"),
                         dataset=DatasetConfig(path=full.dataset.path))
    kwargs = {"param_count": 1_000_000_000, "dataset_samples": 100, "dataset_avg_tokens": 200}
    full_plan = estimate_plan(full, hardware, **kwargs)
    lora_plan = estimate_plan(lora, hardware, **kwargs)
    sft_plan = estimate_plan(sft, hardware, **kwargs)
    assert full_plan.reference_model_bytes == 2_000_000_000  # bf16 copy, no optimizer state
    assert lora_plan.reference_model_bytes == 0
    assert full_plan.estimated_vram_bytes - sft_plan.estimated_vram_bytes > 2_000_000_000  # copy + 2x activations
    assert any("frozen reference copy" in note for note in full_plan.notes)
    assert any("adapter disabled" in note for note in lora_plan.notes)
    assert full_plan.adapter == "full" and lora_plan.adapter == "lora"


def test_auto_config_keeps_the_preference_objective(tmp_path: Path) -> None:
    hardware = HardwareInfo(device="cuda", vram_total_bytes=8 * 10**9, vram_usable_bytes=8 * 10**9)
    recommendation = estimate_plan(_config(tmp_path, "kto"), hardware, param_count=7_000_000_000).recommended
    assert recommendation["mode"] == "kto" and recommendation["adapter"] == "qlora"
    assert recommendation["batch_size"] == 2
