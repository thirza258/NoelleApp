"""Training configuration, validation and hardware planning (pure Python)."""

from __future__ import annotations

import importlib.util
import json
import math
import platform
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

MODES = ("lora", "qlora", "full", "continued_pretrain", "dpo", "kto")
SFT_MODES = ("lora", "qlora", "full", "continued_pretrain")
PREFERENCE_MODES = ("dpo", "kto")
PREFERENCE_ADAPTERS = ("lora", "qlora", "full")
BACKENDS = ("transformers", "mlx")
DPO_LOSS_TYPES = ("sigmoid", "hinge", "ipo", "robust", "bco_pair", "sppo_hard", "nca_pair", "exo_pair", "aot",
                  "aot_pair", "apo_zero", "apo_down", "discopop", "sft")
KTO_LOSS_TYPES = ("kto", "apo_zero_unpaired")
DEFAULT_LOSS = {"dpo": "sigmoid", "kto": "kto"}
TRANSFORMERS_PACKAGES = ("torch", "transformers", "datasets", "accelerate", "peft", "trl")
MLX_PACKAGES = ("mlx", "mlx-lm", "transformers")
MAX_GPUS = 16
RISK_SAFE = "SAFE"
RISK_WARNING = "WARNING"
RISK_HIGH = "HIGH RISK"
RISK_UNSUPPORTED = "UNSUPPORTED"
DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MLX_PLATFORM_MESSAGE = ("MLX training needs an Apple Silicon Mac (M1 or newer); choose the Transformers backend "
                        "on this machine.")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


class ConfigError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def mlx_supported() -> bool:
    """MLX runs only on Apple Silicon (a native arm64 Python on macOS)."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def mlx_installed() -> bool:
    try:
        return importlib.util.find_spec("mlx_lm") is not None
    except (ImportError, ValueError):
        return False


def _int_list(value: Any) -> list[int]:
    if value is None or value == "":
        return []
    items = value.split(",") if isinstance(value, str) else value if isinstance(value, (list, tuple)) else [value]
    result: list[int] = []
    for item in items:
        try:
            result.append(int(str(item).strip()))
        except (TypeError, ValueError):
            continue
    return result


@dataclass
class ModelConfig:
    id: str
    revision: str | None = None
    local_path: str | None = None
    tokenizer: str | None = None
    trust_remote_code: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        return cls(id=str(data.get("id") or data.get("model") or ""), revision=data.get("revision") or None,
                   local_path=data.get("local_path") or None, tokenizer=data.get("tokenizer") or None,
                   trust_remote_code=bool(data.get("trust_remote_code", False)))


@dataclass
class DatasetConfig:
    path: str
    validation_ratio: float = 0.1
    max_seq_length: int = 1024
    dedupe: bool = True
    drop_invalid: bool = True
    trim_long: bool = False
    prepared_dir: str | None = None
    sha256: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetConfig:
        return cls(path=str(data.get("path") or ""), validation_ratio=float(data.get("validation_ratio", 0.1)),
                   max_seq_length=int(data.get("max_seq_length", 1024)), dedupe=bool(data.get("dedupe", True)),
                   drop_invalid=bool(data.get("drop_invalid", True)), trim_long=bool(data.get("trim_long", False)),
                   prepared_dir=data.get("prepared_dir") or None, sha256=data.get("sha256") or None)


@dataclass
class LoRAConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGETS))
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LoRAConfig:
        targets = data.get("target_modules")
        return cls(rank=int(data.get("rank", 16)), alpha=int(data.get("alpha", 32)),
                   dropout=float(data.get("dropout", 0.05)),
                   target_modules=[str(item) for item in targets] if isinstance(targets, list) else list(DEFAULT_TARGETS),
                   bias=str(data.get("bias", "none")), task_type=str(data.get("task_type", "CAUSAL_LM")))


@dataclass
class PreferenceConfig:
    """DPO/KTO options. ``adapter`` picks the weights the preference objective updates."""

    adapter: str = "lora"  # lora | qlora | full
    beta: float = 0.1
    loss_type: str = ""  # empty: the mode's default (sigmoid for DPO, kto for KTO)
    max_prompt_length: int = 512
    desirable_weight: float = 1.0  # KTO only
    undesirable_weight: float = 1.0  # KTO only

    def resolved_loss(self, mode: str) -> str:
        return self.loss_type or DEFAULT_LOSS.get(mode, "sigmoid")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreferenceConfig:
        return cls(adapter=str(data.get("adapter") or "lora").lower(), beta=float(data.get("beta", 0.1)),
                   loss_type=str(data.get("loss_type") or ""),
                   max_prompt_length=int(data.get("max_prompt_length", 512)),
                   desirable_weight=float(data.get("desirable_weight", 1.0)),
                   undesirable_weight=float(data.get("undesirable_weight", 1.0)))


@dataclass
class MLXConfig:
    """mlx-lm LoRA options (``backend: mlx``)."""

    num_layers: int = 16  # transformer blocks adapted from the top; -1 adapts every block
    fuse: bool = False  # also write a fused full model and register it in the library
    mask_prompt: bool = False  # train on assistant turns only (chat data with a chat template)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MLXConfig:
        return cls(num_layers=int(data.get("num_layers", 16)), fuse=bool(data.get("fuse", False)),
                   mask_prompt=bool(data.get("mask_prompt", False)))


@dataclass
class TrainingParams:
    epochs: float = 3.0
    learning_rate: float = 2e-4
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    scheduler: str = "cosine"
    optimizer: str = "auto"
    precision: str = "auto"  # auto | fp32 | fp16 | bf16 | nf4 | int8
    gradient_checkpointing: bool = True
    seed: int = 42
    save_steps: int = 100
    logging_steps: int = 1
    save_total_limit: int = 3
    max_steps: int = 0  # > 0 overrides epochs (optimizer steps); used by auto-tune trials
    eval_samples: int = 0  # cap on validation rows used for evaluation (0 = the whole split)
    num_gpus: int = 1  # > 1 launches DDP through `accelerate launch` (Transformers backend, CUDA)
    gpu_ids: list[int] = field(default_factory=list)  # explicit CUDA device indices (default: 0..num_gpus-1)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingParams:
        return cls(epochs=float(data.get("epochs", 3.0)), learning_rate=float(data.get("learning_rate", 2e-4)),
                   batch_size=int(data.get("batch_size", 1)),
                   gradient_accumulation_steps=int(data.get("gradient_accumulation_steps", 8)),
                   warmup_ratio=float(data.get("warmup_ratio", 0.03)),
                   weight_decay=float(data.get("weight_decay", 0.0)),
                   scheduler=str(data.get("scheduler", "cosine")), optimizer=str(data.get("optimizer", "auto")),
                   precision=str(data.get("precision", "auto")),
                   gradient_checkpointing=bool(data.get("gradient_checkpointing", True)),
                   seed=int(data.get("seed", 42)), save_steps=int(data.get("save_steps", 100)),
                   logging_steps=int(data.get("logging_steps", 1)),
                   save_total_limit=int(data.get("save_total_limit", 3)),
                   max_steps=int(data.get("max_steps", 0) or 0), eval_samples=int(data.get("eval_samples", 0) or 0),
                   num_gpus=int(data.get("num_gpus", 1) or 1), gpu_ids=_int_list(data.get("gpu_ids")))


@dataclass
class TrainingConfig:
    name: str
    output_name: str
    mode: str = "qlora"
    model: ModelConfig = field(default_factory=lambda: ModelConfig(id=""))
    dataset: DatasetConfig = field(default_factory=lambda: DatasetConfig(path=""))
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    params: TrainingParams = field(default_factory=TrainingParams)
    resume_from: str | None = None
    seed: int = 42
    backend: str = "transformers"  # transformers | mlx
    preference: PreferenceConfig = field(default_factory=PreferenceConfig)
    mlx: MLXConfig = field(default_factory=MLXConfig)
    trial: bool = False  # auto-tune trial: evaluated, never saved or registered in the library

    # ----------------------------------------------------------- derived
    @property
    def is_preference(self) -> bool:
        return self.mode in PREFERENCE_MODES

    @property
    def adapter_mode(self) -> str:
        """The weights being trained: lora | qlora | full | continued_pretrain."""
        return self.preference.adapter if self.is_preference else self.mode

    @property
    def uses_lora(self) -> bool:
        return self.adapter_mode in ("lora", "qlora")

    @property
    def uses_qlora(self) -> bool:
        return self.adapter_mode == "qlora"

    @property
    def world_size(self) -> int:
        """Training processes: one per GPU for DDP (Transformers backend only)."""
        if self.backend != "transformers":
            return 1
        return min(max(int(self.params.num_gpus or 1), 1), MAX_GPUS)

    @property
    def effective_batch(self) -> int:
        return max(self.params.batch_size * self.params.gradient_accumulation_steps * self.world_size, 1)

    def required_packages(self) -> list[str]:
        return list(MLX_PACKAGES if self.backend == "mlx" else TRANSFORMERS_PACKAGES)

    # ------------------------------------------------------------- serde
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingConfig:
        model = data.get("model") if isinstance(data.get("model"), Mapping) else {"id": data.get("model")}
        dataset = data.get("dataset") if isinstance(data.get("dataset"), Mapping) else {"path": data.get("dataset")}
        name = str(data.get("name") or data.get("output_name") or "training-run")

        def section(key: str) -> Mapping[str, Any]:
            value = data.get(key)
            return value if isinstance(value, Mapping) else {}

        return cls(
            name=name, output_name=str(data.get("output_name") or name), mode=str(data.get("mode") or "qlora").lower(),
            model=ModelConfig.from_dict(model or {}), dataset=DatasetConfig.from_dict(dataset or {}),
            lora=LoRAConfig.from_dict(section("lora")),
            params=TrainingParams.from_dict(data.get("training") if isinstance(data.get("training"), Mapping)
                                            else data.get("params") if isinstance(data.get("params"), Mapping) else {}),
            resume_from=data.get("resume_from") or None, seed=int(data.get("seed", 42)),
            backend=str(data.get("backend") or "transformers").lower(),
            preference=PreferenceConfig.from_dict(section("preference")), mlx=MLXConfig.from_dict(section("mlx")),
            trial=bool(data.get("trial", False)),
        )

    @classmethod
    def from_yaml(cls, text: str) -> TrainingConfig:
        import yaml

        data = yaml.safe_load(text)
        if not isinstance(data, Mapping):
            raise ConfigError(["Recipe must be a YAML/JSON object."])
        return cls.from_dict(data)

    @classmethod
    def from_file(cls, path: str | Path) -> TrainingConfig:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            return cls.from_yaml(text)
        return cls.from_dict(json.loads(text))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["effective_batch"] = self.effective_batch
        return data

    def to_yaml(self) -> str:
        import yaml

        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    # -------------------------------------------------------- validation
    def validate(self) -> None:
        problems: list[str] = []
        if not self.model.id and not self.model.local_path:
            problems.append("Choose a base model or local model folder.")
        if not self.dataset.path:
            problems.append("Choose a dataset file.")
        elif not Path(self.dataset.path).expanduser().is_file():
            problems.append(f"Dataset not found: {self.dataset.path}")
        if self.mode not in MODES:
            problems.append(f"Unknown training mode '{self.mode}'.")
        if self.backend not in BACKENDS:
            problems.append(f"Unknown training backend '{self.backend}'. Choose transformers or mlx.")
        if self.params.epochs <= 0:
            problems.append("Epochs must be greater than zero.")
        if self.params.learning_rate <= 0:
            problems.append("Learning rate must be greater than zero.")
        if self.params.batch_size < 1 or self.params.gradient_accumulation_steps < 1:
            problems.append("Batch size and gradient accumulation must be at least 1.")
        if self.params.max_steps < 0 or self.params.eval_samples < 0:
            problems.append("Max steps and evaluation samples cannot be negative.")
        if self.dataset.max_seq_length < 128:
            problems.append("Sequence length must be at least 128 tokens.")
        if self.is_preference:
            problems.extend(self._preference_problems())
        if self.uses_lora:
            if self.lora.rank < 1 or self.lora.rank > 512:
                problems.append("LoRA rank must be between 1 and 512.")
            if self.lora.alpha < 1:
                problems.append("LoRA alpha must be at least 1.")
            if not 0.0 <= self.lora.dropout < 1.0:
                problems.append("LoRA dropout must be in [0, 1).")
            if not self.lora.target_modules:
                problems.append("Choose at least one LoRA target module.")
        if self.backend == "mlx":
            problems.extend(self._mlx_problems())
        problems.extend(self._gpu_problems())
        if not _SAFE_NAME.fullmatch(self.output_name):
            problems.append("Output name may contain letters, digits, '.', '_' and '-' (max 80).")
        if problems:
            raise ConfigError(problems)

    def _preference_problems(self) -> list[str]:
        problems: list[str] = []
        preference = self.preference
        label = self.mode.upper()
        if preference.adapter not in PREFERENCE_ADAPTERS:
            problems.append(f"{label} trains LoRA, QLoRA or full weights; '{preference.adapter}' is not one of them.")
        if not 0.0 < preference.beta <= 10.0:
            problems.append(f"{label} beta must be greater than 0 and at most 10.")
        allowed = DPO_LOSS_TYPES if self.mode == "dpo" else KTO_LOSS_TYPES
        loss = preference.resolved_loss(self.mode)
        if loss not in allowed:
            problems.append(f"Loss type '{loss}' is not available for {label}. Choose one of: {', '.join(allowed)}.")
        if preference.max_prompt_length < 16 or preference.max_prompt_length >= self.dataset.max_seq_length:
            problems.append("Max prompt length must be at least 16 tokens and shorter than the sequence length.")
        if self.mode == "kto":
            if preference.desirable_weight <= 0 or preference.undesirable_weight <= 0:
                problems.append("KTO desirable and undesirable weights must be greater than zero.")
            if loss == "kto" and self.params.batch_size < 2:
                problems.append("KTO needs a per-device batch size of at least 2: its KL estimate uses the other "
                                "samples in the batch.")
        return problems

    def _mlx_problems(self) -> list[str]:
        problems: list[str] = []
        if self.mode != "lora":
            problems.append("The MLX backend trains LoRA adapters only; choose LoRA or the Transformers backend.")
        if self.mlx.num_layers == 0 or self.mlx.num_layers < -1:
            problems.append("MLX layers to adapt must be -1 (all) or at least 1.")
        if self.params.num_gpus > 1:
            problems.append("Multi-GPU training uses the Transformers backend; MLX trains on one Apple GPU.")
        if not mlx_supported():
            problems.append(MLX_PLATFORM_MESSAGE)
        return problems

    def _gpu_problems(self) -> list[str]:
        problems: list[str] = []
        count = self.params.num_gpus
        if count < 1 or count > MAX_GPUS:
            problems.append(f"GPUs must be between 1 and {MAX_GPUS}.")
        ids = self.params.gpu_ids
        if ids:
            if len(ids) != count:
                problems.append("List exactly one GPU index per selected GPU.")
            if len(set(ids)) != len(ids) or any(index < 0 for index in ids):
                problems.append("GPU indices must be unique non-negative numbers.")
        return problems


def missing_packages(report: Mapping[str, Any], config: TrainingConfig) -> list[str]:
    """Packages the configured backend still needs, from a dependency report."""
    versions = report.get("versions") or {}
    missing = [name for name in config.required_packages() if not versions.get(name)]
    if config.backend != "mlx" and config.uses_qlora and not report.get("bitsandbytes"):
        missing.append("bitsandbytes")
    return missing


@dataclass(frozen=True)
class HardwareInfo:
    device: str = "cpu"
    gpu_name: str = ""
    vram_total_bytes: int = 0
    vram_usable_bytes: int = 0
    ram_total_bytes: int = 0
    disk_free_bytes: int = 0
    gpu_count: int = 0  # CUDA GPUs visible to training
    gpu_memory: tuple[int, ...] = ()  # total bytes per CUDA GPU, by index

    @property
    def cuda(self) -> bool:
        return self.device == "cuda"


@dataclass
class TrainingPlan:
    mode: str
    precision: str
    quantization: str | None
    batch_size: int
    gradient_accumulation_steps: int
    max_seq_length: int
    estimated_vram_bytes: int | None  # per GPU
    estimated_ram_bytes: int
    disk_bytes: int
    risk: str
    expected_steps: int
    estimated_seconds: int
    notes: list[str] = field(default_factory=list)
    recommended: dict[str, Any] = field(default_factory=dict)
    num_gpus: int = 1
    total_vram_bytes: int | None = None  # all GPUs together
    reference_model_bytes: int = 0  # frozen DPO/KTO reference copy (full fine-tuning only)
    backend: str = "transformers"
    adapter: str = ""

    @property
    def effective_batch(self) -> int:
        return max(self.batch_size * self.gradient_accumulation_steps * max(self.num_gpus, 1), 1)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "effective_batch": self.effective_batch}


def _precision_for(mode: str, precision: str, device: str) -> tuple[str, str | None]:
    if mode == "qlora":
        return "nf4", "bitsandbytes-nf4"
    if mode == "full":
        if device == "cpu":
            return "fp32", None
        return (precision if precision in ("bf16", "fp16", "fp32") else "bf16"), None
    if device == "cuda":
        return (precision if precision in ("bf16", "fp16", "fp32") else "bf16"), None
    return "fp32", None


def _weights_per_param(mode: str, precision: str) -> float:
    if mode == "qlora":
        return 0.55  # 4-bit weights + quantization scales
    return 4.0 if precision == "fp32" else 2.0


def _throughput(params: int, mode: str, device: str) -> float:
    base = 4000.0 if params <= 1e9 else 1800.0 if params <= 2e9 else 600.0 if params <= 8e9 else 220.0
    if device == "cpu":
        base *= 0.03
    if mode == "qlora":
        base *= 0.8
    return max(base, 1.0)


def _usable_per_gpu(config: TrainingConfig, hardware: HardwareInfo) -> int:
    """Usable memory of the smallest selected GPU (DDP replicates the model on each one)."""
    usable = hardware.vram_usable_bytes or hardware.vram_total_bytes
    world = config.world_size
    if world <= 1 or not hardware.gpu_memory:
        return usable
    ids = config.params.gpu_ids or list(range(world))
    selected = [hardware.gpu_memory[index] for index in ids if 0 <= index < len(hardware.gpu_memory)]
    if not selected:
        return usable
    ratio = (hardware.vram_usable_bytes / hardware.vram_total_bytes
             if hardware.vram_total_bytes and hardware.vram_usable_bytes else 0.85)
    return int(min(selected) * min(ratio, 1.0))


def mlx_iterations(config: TrainingConfig, samples: int) -> int:
    """mlx-lm counts iterations (micro-batches); gradient accumulation spans several of them."""
    grad = max(config.params.gradient_accumulation_steps, 1)
    if config.params.max_steps > 0:
        return config.params.max_steps * grad
    batch = max(config.params.batch_size, 1)
    return max(int(math.ceil(max(samples, 1) * config.params.epochs / batch)), 1)


def estimate_plan(config: TrainingConfig, hardware: HardwareInfo, *, param_count: int | None = None,
                  dataset_samples: int = 0, dataset_avg_tokens: int = 0) -> TrainingPlan:
    params = max(int(param_count or 0), 0)
    weights_mode = config.adapter_mode
    mlx = config.backend == "mlx"
    world = config.world_size
    if mlx:
        precision, quantization = "native", None  # mlx-lm trains in the checkpoint's own dtype
    else:
        precision, quantization = _precision_for(weights_mode, config.params.precision, hardware.device)
    notes: list[str] = []
    if params == 0:
        notes.append("Parameter count is unknown; memory estimates use a conservative placeholder.")
        params = 1_000_000_000

    lora = config.uses_lora
    weight_bytes = params * _weights_per_param(weights_mode, precision)
    trainable_ratio = config.lora.rank / 64 if lora else 1.0
    trainable_params = max(params * min(trainable_ratio * 0.02, 0.05), 1) if lora else params
    if weights_mode == "full":
        optimizer_bytes = params * (12.0 if hardware.device != "cpu" else 16.0)
    else:
        optimizer_bytes = trainable_params * 16.0
    seq = config.dataset.max_seq_length
    hidden = max(int(math.sqrt(params / 12 / 32)), 512)
    activation_bytes = config.params.batch_size * seq * hidden * 32 * 4
    if config.params.gradient_checkpointing:
        activation_bytes *= 0.55
    reference_bytes = 0
    label = config.mode.upper()
    if config.is_preference:
        # DPO scores chosen and rejected answers; KTO scores the completion and a KL sample.
        activation_bytes *= 2
        if lora:
            notes.append(f"{label} with an adapter uses the base model with the adapter disabled as its reference: "
                         "no extra weights.")
        else:
            reference_bytes = int(weight_bytes)
            notes.append(f"{label} with full fine-tuning keeps a frozen reference copy of the model "
                         f"(+{reference_bytes / 1e9:.1f} GB, no optimizer state).")
    ddp_bytes = trainable_params * 4.0 if world > 1 else 0.0  # gradient buckets of each replica
    overhead = 1_000_000_000
    per_gpu = (int(weight_bytes + optimizer_bytes + activation_bytes + reference_bytes + ddp_bytes + overhead)
               if hardware.device != "cpu" else 0)
    ram = int((weight_bytes + reference_bytes) * 1.2 * world + (dataset_samples * dataset_avg_tokens * 4)
              + 512_000_000)
    disk = int(weight_bytes + config.params.save_total_limit * weight_bytes * 0.6 + 100_000_000)

    samples = max(dataset_samples, 1)
    if mlx:
        steps = mlx_iterations(config, samples)
        processed = steps * max(config.params.batch_size, 1)
    elif config.params.max_steps > 0:
        steps = config.params.max_steps
        processed = steps * config.effective_batch
    else:
        steps = max(int(math.ceil(samples / max(config.effective_batch, 1) * config.params.epochs)), 1)
        processed = samples * config.params.epochs
    total_tokens = processed * max(dataset_avg_tokens, 32)
    throughput = _throughput(params, weights_mode, hardware.device)
    if config.is_preference:
        throughput *= 0.4  # two sequences per sample plus a reference forward pass
    if mlx:
        throughput *= 0.6
    if world > 1:
        throughput *= world * 0.9  # DDP scaling efficiency
    seconds = int(total_tokens / max(throughput, 1.0))

    usable = _usable_per_gpu(config, hardware)
    if hardware.device == "cpu":
        risk = RISK_WARNING
        notes.append("CPU training is extremely slow; use a small model and a short dataset.")
    elif usable <= 0:
        risk = RISK_WARNING
        notes.append("GPU memory could not be measured.")
    elif per_gpu <= usable * 0.70:
        risk = RISK_SAFE
    elif per_gpu <= usable * 0.95:
        risk = RISK_WARNING
    elif per_gpu <= usable * 1.35:
        risk = RISK_HIGH
    else:
        risk = RISK_UNSUPPORTED
    if config.uses_qlora and not hardware.cuda:
        risk = RISK_HIGH
        notes.append("QLoRA uses bitsandbytes NF4 and requires an NVIDIA CUDA GPU.")
    if mlx:
        notes.append(f"MLX counts iterations (micro-batches of {max(config.params.batch_size, 1)}); memory is the "
                     "Mac's unified memory and assumes the checkpoint's native dtype.")
        if hardware.device != "mps":
            risk = RISK_UNSUPPORTED
            notes.append(MLX_PLATFORM_MESSAGE)
    if world > 1:
        notes.append(f"DDP across {world} GPUs keeps a full model replica on every GPU: per-GPU memory is unchanged "
                     f"and the effective batch is {world}x larger ({config.effective_batch}).")
        if not hardware.cuda:
            risk = RISK_UNSUPPORTED
            notes.append("Multi-GPU training needs NVIDIA CUDA GPUs.")
        elif hardware.gpu_count and hardware.gpu_count < world:
            risk = RISK_UNSUPPORTED
            notes.append(f"Only {hardware.gpu_count} CUDA GPU(s) detected; the recipe asks for {world}.")
    if weights_mode == "full" and risk in (RISK_SAFE, RISK_WARNING):
        notes.append("Full fine-tuning stores full optimizer states; keep a fallback checkpoint.")
    if config.mode == "continued_pretrain":
        notes.append("Continued pretraining is advanced: validate on held-out domain text and watch for forgetting.")

    recommended = auto_config(config, hardware, params, dataset_samples, dataset_avg_tokens)
    return TrainingPlan(config.mode, precision, quantization, config.params.batch_size,
                        config.params.gradient_accumulation_steps, seq, per_gpu or None, ram, disk, risk, steps,
                        seconds, notes, recommended, num_gpus=world,
                        total_vram_bytes=(per_gpu * world) if per_gpu else None,
                        reference_model_bytes=reference_bytes, backend=config.backend, adapter=weights_mode)


def auto_config(config: TrainingConfig, hardware: HardwareInfo, param_count: int,
                dataset_samples: int = 0, dataset_avg_tokens: int = 0) -> dict[str, Any]:
    """Recommend a conservative configuration for the current GPU."""
    usable = hardware.vram_usable_bytes or hardware.vram_total_bytes
    params = max(param_count, 1)
    if hardware.cuda and usable and usable < 12_000_000_000:
        weights = "qlora"
    elif hardware.cuda:
        weights = "lora" if params > 2_000_000_000 or not usable else "full"
    elif hardware.device == "mps":
        weights = "lora"
    else:
        weights = "lora"  # QLoRA is CUDA/bitsandbytes-only
    max_seq = 1024 if usable >= 8_000_000_000 else 512
    batch = 2 if config.mode == "kto" else 1
    grad = 16 if usable < 8_000_000_000 else 8
    target = config.dataset.max_seq_length
    note = (f"Reduce sequence length from {target} to {max_seq}." if target > max_seq
            else "Conservative configuration for this GPU.")
    approach: dict[str, Any] = {
        "max_seq_length": min(target, max_seq), "batch_size": batch, "gradient_accumulation_steps": grad,
        "precision": "bf16" if hardware.device == "cuda" else "fp32", "mode": weights, "backend": "transformers",
        "note": note,
    }
    if config.is_preference:
        # Keep the preference objective; pick the cheapest safe weights (a full copy doubles the weights).
        approach["mode"] = config.mode
        approach["adapter"] = "qlora" if weights == "qlora" else "lora"
    if hardware.device == "mps" and approach["mode"] == "lora" and mlx_supported() and mlx_installed():
        approach["backend"] = "mlx"
        approach["note"] = note + " MLX is usually the fastest LoRA backend on Apple Silicon."
    return approach


def load_recipe(path: str | Path) -> TrainingConfig:
    return TrainingConfig.from_file(path)


def save_recipe(config: TrainingConfig, path: str | Path) -> Path:
    path = Path(path)
    from noelle.storage import atomic

    atomic.atomic_write_text(path, config.to_yaml())  # never a half-written recipe
    return path
