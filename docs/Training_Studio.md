# Training Studio

Noelle can fine-tune a local text-generation model on your own data without sending the
dataset or the resulting model anywhere. Training runs in a dedicated child process so the
desktop shell and the inference worker stay responsive.

## Workflow

1. Open **Training** in the top navigation.
2. Under **New training run**, choose a base model from the library or a local folder.
3. Choose a dataset file. **Inspect** shows row counts, duplicates, token statistics and short
   previews; the preview is displayed locally only and is never written to logs or manifests.
4. Pick LoRA (default), QLoRA (4-bit, NVIDIA CUDA), full fine-tuning or continued pretraining.
5. Review the hardware plan. **Apply recommendation** uses a conservative configuration for the
   detected GPU. The plan reports estimated VRAM/RAM/disk, time, steps and a risk verdict.
6. **Start training**. The run appears under **Runs** with a loss chart, logs, checkpoints and a
   manifest. Stop saves a checkpoint after the current optimizer step; **Resume** continues from the
   latest checkpoint.
7. Completed full models are registered in the library and can be selected in **Evaluate**. LoRA
   adapters can be merged into a full checkpoint from the run page before evaluation.

Training uses the app's Python by default. To isolate packages, create an environment in
**Settings › Runtime environments** with the `training` profile (add `cuda-quant` for QLoRA) and
select it in the Training page.

## Dataset formats

| Format | Accepted rows |
| --- | --- |
| JSONL / JSON | ChatML (`messages`), ShareGPT (`conversations`), instruction/input/output, query/response, or `text` |
| CSV / Parquet | The same field names as columns |
| TXT / Markdown | Paragraphs become plain-text training samples |

Rows are normalized to ChatML messages or plain text. Invalid rows are reported and skipped,
duplicates are removed, and the data is shuffled with the configured seed before the train/validation
split. Empty training splits fail with a visible error.

## CLI

```bash
noelle train prepare --dataset data.jsonl --output prepared/
noelle train plan --config recipe.yaml
noelle train run --config recipe.yaml
noelle train doctor
noelle train list
noelle train status <run-id>
```

`--json` on `run`, `prepare`, `plan`, `list` and `status` emits machine-readable output. The training
worker itself is launched as `noelle train-worker --run-id <id> --config <path>` by the desktop app.

Recipes are YAML or JSON objects with `name`, `output_name`, `mode`, `model`, `dataset`, `lora`,
`training` and `seed` keys. **Save recipe** in the Training page writes one.

## Storage

Everything lives under the Noelle data root (`~/.noelle` by default):

- `training.db` — runs, metrics and checkpoint index
- `projects/training/<run-id>/` — config, prepared datasets, checkpoints, logs, final model, manifest
- `projects/training/<run-id>/exports/` — merged adapters

The manifest includes the dataset SHA-256, row counts, hardware, package versions and the exact
recipe. It never includes dataset samples.

## Privacy and safety

- Dataset inspection, planning, training and evaluation are local.
- No automatic upload to the Hugging Face Hub or any cloud service.
- API tokens are never stored in recipes, configs, logs or model metadata.
- Dataset samples are excluded from worker events, logs and manifests.
- The model's remote code is only enabled when you tick the trust option (or have trusted the
  repository in Settings).
- Only one training run is active at a time, to avoid competing for GPU memory.
- QLoRA requires an NVIDIA CUDA GPU and `bitsandbytes`; other hardware should use LoRA or full
  fine-tuning.

## Preference optimization (DPO and KTO)

Choose **DPO (preference pairs)** or **KTO (good/bad feedback)** as the training mode. Under
**Preference weights**, pick a LoRA adapter (default), a QLoRA adapter (CUDA only) or full weights. With an
adapter, the reference model is the base model with the adapter switched off, so no extra memory is used;
full weights keep a frozen copy of the model, and the plan includes that memory. Recipe keys:
`preference: {adapter, beta, loss_type, max_prompt_length, desirable_weight, undesirable_weight}`.

| Mode | Accepted rows |
| --- | --- |
| DPO | `prompt`, `chosen`, `rejected` as strings or chat message lists; chat pairs without `prompt` may share their opening turns |
| KTO | `prompt`, `completion`, `label` (true/false, good/bad, 1/0); a chosen/rejected pair becomes one good and one bad example |

Invalid rows, including identical chosen/rejected answers, are reported and skipped. KTO needs both good and
bad examples and a batch size of at least 2. `noelle train prepare --mode dpo|kto` normalizes and reports
these datasets.

## MLX on Apple Silicon

On Apple Silicon Macs, LoRA runs can use **Backend › MLX** (mlx-lm). Recipe keys: `backend: mlx` and
`mlx: {num_layers, fuse, mask_prompt}`. Adapters are saved in the run folder; **Fuse** (or **Merge adapter**
later) writes a full MLX model and adds it to the library. Stop saves an adapter checkpoint and Resume
continues from it. The MLX backend is not offered on other platforms.

## Synthetic data

**Dataset Studio › Synthetic data** and `noelle train synth -i docs/ -o data.jsonl -m <model>` turn TXT,
Markdown, PDF and DOCX documents into question/answer pairs with a local model. Pairs are filtered for length,
refusals and (optionally) language, and duplicates are removed. Output is ChatML JSONL for
`noelle train prepare`; `--dpo` also writes `<name>.dpo.jsonl`. A cloud provider is used only with
`--allow-cloud` or the consent dialog, and never while Local-only mode is on. Samples are never logged.

## Multi-GPU training (Linux, NVIDIA)

Set **GPUs** (or `training.num_gpus`, with optional `training.gpu_ids`) above 1 to train with DDP through
`accelerate launch`, one worker per GPU. Each GPU holds a full copy of the model: per-GPU memory matches
single-GPU training and the effective batch is N times larger; the plan shows both. Stop and Resume work as
for single-GPU runs. Not available on Windows, macOS, or packaged builds without a training environment.

## Auto-tune

Auto-tune is a confirmed grid search, not an autonomous agent. It runs up to 12 short trial runs one after
another (learning rate × LoRA rank, a few steps each, scored on a small validation split), ranks them by
validation loss and proposes the best settings. The full run starts only after you confirm — a dialog in
the app or a `[y/N]` answer to `noelle train autotune`; without a terminal the CLI only saves
`<recipe>.autotuned.yaml`. Trials follow the one-active-run rule, can be cancelled, and are never saved or
added to the library.

## Scope

Implemented: text-generation SFT (LoRA, QLoRA, full, continued pretraining), DPO and KTO, MLX LoRA on Apple
Silicon, synthetic dataset generation, single-machine multi-GPU DDP, and auto-tune.

Not implemented: FSDP/DeepSpeed sharding, multi-node training, multi-GPU on Windows/macOS or packaged builds
without a training environment, DPO/KTO/full/QLoRA on MLX, restoring optimizer state when resuming an MLX
run, and autonomous training agents.
