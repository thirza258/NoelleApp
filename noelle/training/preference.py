"""DPO and KTO helpers for the training worker.

TRL is imported lazily and every keyword is filtered against the installed signatures, the same
way the SFT path bridges Transformers 5 / TRL 1.x: options a TRL release does not know are
reported back to the caller (and surfaced as a warning) instead of crashing the run.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Iterable, Mapping

from noelle.training.config import TrainingConfig

# TRL keeps DPO in its top-level namespace; some 1.x layouts moved KTO under ``trl.experimental``.
_TRL_LOCATIONS = ("trl", "trl.experimental.{kind}", "trl.experimental", "trl.trainer")


class PreferenceTrainerMissing(ImportError):
    """The installed TRL exposes no ``{DPO,KTO}Trainer``/``Config`` pair."""

    def __init__(self, kind: str, tried: list[str]) -> None:
        super().__init__(f"The installed TRL has no {kind}Trainer (looked in: {', '.join(tried)}).")
        self.kind = kind
        self.tried = tried


def trainer_kind(mode: str) -> str:
    return "DPO" if mode == "dpo" else "KTO"


def resolve_trl_classes(mode: str) -> tuple[Any, Any]:
    """Return ``(TrainerClass, ConfigClass)`` for ``dpo``/``kto`` across TRL layouts."""
    kind = trainer_kind(mode)
    tried: list[str] = []
    for template in _TRL_LOCATIONS:
        name = template.format(kind=kind.lower())
        tried.append(name)
        try:
            module = importlib.import_module(name)
            trainer_class = getattr(module, f"{kind}Trainer", None)
            config_class = getattr(module, f"{kind}Config", None)
        except Exception:  # noqa: BLE001 - TRL lazy modules raise various errors for missing extras
            continue
        if trainer_class is not None and config_class is not None:
            return trainer_class, config_class
    raise PreferenceTrainerMissing(kind, tried)


def _accepted(callable_: Any) -> tuple[set[str], bool]:
    """Keyword names a constructor accepts, and whether it also takes ``**kwargs``."""
    try:
        parameters = inspect.signature(callable_).parameters
    except (TypeError, ValueError):
        return set(), True
    names = {name for name, param in parameters.items()
             if name != "self" and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)}
    return names, any(param.kind is param.VAR_KEYWORD for param in parameters.values())


def config_parameters(config_class: Any) -> set[str]:
    names, _var = _accepted(config_class.__init__)
    return names


def preference_overrides(config: TrainingConfig) -> dict[str, Any]:
    """DPOConfig/KTOConfig fields derived from the recipe."""
    preference = config.preference
    max_length = config.dataset.max_seq_length
    max_prompt = max(min(preference.max_prompt_length, max_length - 1), 1)
    values: dict[str, Any] = {
        "beta": preference.beta, "loss_type": preference.resolved_loss(config.mode), "max_length": max_length,
        "max_prompt_length": max_prompt, "max_completion_length": max(max_length - max_prompt, 1),
    }
    if config.mode == "kto":
        values["desirable_weight"] = preference.desirable_weight
        values["undesirable_weight"] = preference.undesirable_weight
    return values


def build_preference_config(config_class: Any, config: TrainingConfig,
                            args_kwargs: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Instantiate DPOConfig/KTOConfig from TrainingArguments-style kwargs plus preference options."""
    accepted = config_parameters(config_class)
    values = {key: value for key, value in args_kwargs.items() if key in accepted}
    dropped: list[str] = []
    for key, value in preference_overrides(config).items():
        if key in accepted:
            values[key] = value
        else:
            dropped.append(key)
    return config_class(**values), dropped


def build_preference_trainer(trainer_class: Any, config_class: Any, *, config: TrainingConfig, model: Any,
                             ref_model: Any, args_kwargs: Mapping[str, Any], train_dataset: Any, eval_dataset: Any,
                             tokenizer: Any, callbacks: Iterable[Any]) -> tuple[Any, list[str]]:
    """Create the DPO/KTO trainer; returns ``(trainer, dropped_option_names)``.

    ``model`` is already wrapped with PEFT when an adapter is trained, so no ``peft_config`` is passed
    (TRL 1.x rejects both) and ``ref_model`` stays ``None``: TRL then uses the base model with the
    adapter disabled as the reference. Full fine-tuning passes a frozen reference copy.
    """
    args, dropped = build_preference_config(config_class, config, args_kwargs)
    names, var_keyword = _accepted(trainer_class.__init__)
    kwargs: dict[str, Any] = {"model": model, "args": args, "train_dataset": train_dataset,
                              "eval_dataset": eval_dataset, "callbacks": list(callbacks)}
    if "ref_model" in names or var_keyword:
        kwargs["ref_model"] = ref_model
    elif ref_model is not None:
        dropped.append("ref_model")
    if "processing_class" in names:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in names:
        kwargs["tokenizer"] = tokenizer
    if not var_keyword:
        kwargs = {key: value for key, value in kwargs.items() if key in names}
    return trainer_class(**kwargs), dropped


def render_prompt(value: Any) -> str:
    if isinstance(value, str):
        return value
    lines = [f"{message.get('role')}: {message.get('content')}" for message in value or []]
    return "\n".join(lines) + "\nassistant: "


def render_completion(value: Any) -> str:
    if isinstance(value, str):
        return value
    return "\n".join(str(message.get("content") or "") for message in value or [])


def preference_records(rows: list[dict[str, Any]], mode: str, tokenizer: Any) -> tuple[list[dict[str, Any]], bool]:
    """Uniform DPO/KTO columns. Chat rows are rendered as text when formats are mixed or there is no
    chat template (base models); returns ``(records, rendered_as_text)``."""
    keys = ("prompt", "chosen", "rejected") if mode == "dpo" else ("prompt", "completion", "label")
    conversational = [isinstance(row.get("prompt"), list) for row in rows]
    template = bool(getattr(tokenizer, "chat_template", None))
    flatten = any(conversational) and (not all(conversational) or not template)
    records: list[dict[str, Any]] = []
    for row in rows:
        record: dict[str, Any] = {}
        for key in keys:
            value = row.get(key)
            if key == "label":
                value = bool(value)
            elif flatten:
                value = render_prompt(value) if key == "prompt" else render_completion(value)
            record[key] = value
        records.append(record)
    return records, flatten


def build_preference_dataset(rows: list[dict[str, Any]], mode: str, tokenizer: Any) -> tuple[Any, bool]:
    from datasets import Dataset

    records, flattened = preference_records(rows, mode, tokenizer)
    return Dataset.from_list(records), flattened


def load_reference_model(model_class: Any, source: str, model_kwargs: Mapping[str, Any]) -> Any:
    """A frozen copy of the base model for full-weight DPO/KTO (adapters reuse the base instead)."""
    reference = model_class.from_pretrained(source, **dict(model_kwargs))
    if hasattr(reference, "requires_grad_"):
        reference.requires_grad_(False)
    if hasattr(reference, "eval"):
        reference.eval()
    return reference


def reward_metrics(logs: Mapping[str, Any]) -> dict[str, Any]:
    """Numeric DPO/KTO log values worth charting (never samples)."""
    names = {"rewards/margins": "reward_margin", "rewards/accuracies": "reward_accuracy", "kl": "kl",
             "rewards/chosen": "reward_chosen", "rewards/rejected": "reward_rejected"}
    return {target: logs[source] for source, target in names.items() if isinstance(logs.get(source), (int, float))}
