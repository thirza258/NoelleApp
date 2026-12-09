# Changelog

All notable changes to the Noelle Desktop AI Studio, CLI, local API, and ecosystem will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Online documentation and release notes are also available at [https://noelle.nevatal.id/docs/changelog/](https://noelle.nevatal.id/docs/changelog/).

---

## [1.7.0] - 2026-12-09

Stability and reliability release: a failed model, worker, provider or background task no longer takes the
app down or leaves it stuck. See [docs/STABILITY.md](docs/STABILITY.md).

### Added
- **Runtime supervision**: a crashed worker is restarted automatically with backoff (back to ready in a few seconds), a crash loop opens a restart circuit, a wedged worker is detected by heartbeat and restarted, start-up and per-request inactivity timeouts stop stuck work, and a lost socket reconnects to a live worker.
- **Task manager**: one registry for worker requests, background jobs, downloads, training and provider streams, with queued/initializing/running/completed/failed/cancelled states, duplicate prevention, concurrency limits, timeouts, cancellation and a history that reports operations interrupted by a crash or quit.
- **Unified error codes** (`NOELLE-<AREA>-NNN`) on every error, with a next step for each.
- **Diagnostics**: structured JSON logs with correlation ids and secret redaction, crash logs for native faults, a UI stall watchdog, resource and leak monitoring, low-disk warnings, and a diagnostics dialog (Ctrl+Shift+D or the status dot) with an exportable report.
- **Data integrity**: atomic writes for settings and state files, schema checks before any write, backups before migrations, quarantine of damaged databases and settings, transactional multi-step writes, a start-up integrity check, download disk reservation and a download queue restored after restart.
- **Provider resilience**: bounded retries that honour Retry-After, a per-provider circuit breaker, credential pre-flight, cancellation that closes the connection, and consent before any model or provider substitution.
- **Worker hardening**: scoped and targeted cancellation, queue limits (`BUSY`), duplicate request refusal, lane supervision and respawn, helper-process registry with orphan sweep, verified unload, model-file pre-flight, optional loaded-model limit, and slow-job warnings.
- `scripts/soak_test.py` for long-running load/generate/cancel/kill cycles with a memory-leak check.
- **Download for Ollama and LM Studio** (Storage › Ollama / LM Studio, or "For LM Studio…" on a GGUF model page). Ollama models (`llama3.2:3b`, `hf.co/<user>/<repo>:<quant>`) are pulled from the registry straight into Ollama's model folder, laid out like `ollama pull` (layers verified by SHA-256, manifest written last, shared layers reused); Ollama does not need to be running. LM Studio downloads save the chosen GGUF quant (all parts of a split model, plus an optional vision projector) to `<LM Studio models>/<publisher>/<repo>/`. Both use the normal download queue (pause, resume, cancel, disk checks, restored after restart) and are added to the library when they finish. `noelle download --source ollama <name>` does the same from the terminal.

### Changed
- `STOP_GENERATION` without a target now stops only the sender's own requests; use `{"target_id": "*", "scope": "all"}` to stop everything.
- Cloud fallbacks and model substitutions always ask first; `ModelRouter` fallback is off by default.
- A model that cannot fit next to pinned models is refused before loading ("Load anyway" overrides).
- "Find Ollama / LM Studio models" no longer lists vision projectors or the second and later parts of a split GGUF as separate models, and reads an Ollama model's quantization from its config.

### Fixed
- A crash in the Qt process teardown when the worker process was replaced or stopped.
- Damaged settings were silently replaced by defaults; a copy is now kept in `~/.noelle/backups` and the user is told.

---

## [1.6.2] - 2026-12-06

### Added
- **Enterprise UI foundation**: bundled Inter and JetBrains Mono (SIL OFL), a centralised design-token system, light/dark blue-neutral palettes, and a configurable interface scale (85–130 %), compact/comfortable density and reduced-motion preference.
- **Workstation shell**: menu bar, global toolbar with page search and active-model selector, grouped collapsible navigation, contextual inspector, notification history, dockable Workspace Explorer and Command Console, and five workspace profiles.
- **Visual regression suite**: opt-in screenshot baselines for Discover, Mission, Evaluate and Compare in both themes (`NOELLE_VISUAL=1`).

### Changed
- Redesigned Discover, Mission, Workspace, Evaluate, Compare, Storage, Training, Labs and Knowledge with compact page headers, dense tables, resizable panels and human-readable task tags on model cards.
- Settings is now a category sidebar (General, Appearance, Providers, Account, Security, Runtime, Environments, Storage, Grounding, Assistant, Components, About); language and update preferences live under General, privacy and routing under Security.
- Storage maintenance actions are consolidated into a Maintenance menu.

### Fixed
- Visible keyboard focus rings for buttons and tool buttons, and an opt-out for the Discover hero animation.

---

## [1.5.1] - 2026-12-01

### Fixed
- **Workflow consent**: dataset rows can no longer pre-approve cloud dispatch or clear a node's Local-only flag, and a remembered "allow for this run" answer no longer skips review of other cloud nodes in later batch cases.
- **Workflow validation**: unknown edge ports, duplicate node ids and unknown node types are rejected instead of silently running a different graph; the documented hand-written manifest shape now loads in the GUI too.
- **Workflow UI/state**: the inspector's prompt field writes the parameter each node reads, consent review time is excluded from run latency, graph replacement is blocked during a run, and stored output text reads back as text.
- **Runtime streaming**: stop sequences no longer leak into streamed output, stop lists cut at the earliest match, and VLM generation no longer crashes on a missing helper attribute.
- **API/tools**: `/v1/knowledge/query` forwards `retrieval_mode`, chat rejects non-JSON `n`/`stream` types, and the calculator returns a tool error for complex results.
- **Storage**: repository deletion honors the selected repository type, revision deletion is blocked during an active download, deletion warnings are shown, relocation refuses an ambiguous `HF_HUB_CACHE`, duplicate LM Studio roots are merged, an actively used precision keeps its repo active, and token-removal failures are reported.
- **Training/evaluation**: recipes keep hyperparameters the form does not expose, duplicate detection ignores row metadata, `dedupe=false` reports match the written rows, CLI failures mark the run failed, malformed evaluation fields raise dataset errors, JSON/numeric scoring is type- and locale-correct, currency ground truth is numeric in the Vision Lab, and TTS/STT generators honor English.

---

## [1.4.1] - 2026-11-28

### Fixed
- **Windows graceful stop**: Training runs now stop through a worker-polled marker file instead of `QProcess.terminate()` (a hard kill on Windows), so stopping after the current step still saves a checkpoint.
- **Early stop checks**: Dataset preparation, planning and tokenizer setup now abort cleanly when Stop is requested before the first optimizer step.
- **Actionable OOM errors**: Out-of-memory failures include the worker's batch/sequence/QLoRA recommendations in the run error.
- **CLI input errors**: Malformed recipes and datasets produce a clean message and exit code instead of a traceback.
- **Training preflight**: `noelle train doctor` verifies the packages can actually be imported, and release builds run it as a smoke test.
- **Concurrent runs**: The Start button reflects an active run and stale dataset inspections can no longer overwrite newer results.
- **Transformers 5 / TRL 1.x compatibility**: TrainingArguments kwargs are filtered against the installed signature (`warmup_ratio` → `warmup_steps` where removed), `SFTConfig` is built only from supported fields, and pre-wrapped PEFT models are no longer rejected by newer TRL.
- **GPT-2/Falcon LoRA targets**: When a model has no `q_proj`-style projections, LoRA targets fall back to architecture-specific names such as `c_attn`/`c_proj`, with a visible warning.

---

## [1.4.0] - 2026-11-28

### Added
- **Training Studio**: A dedicated page for local dataset preparation, hardware-aware planning and LoRA/QLoRA/full SFT fine-tuning, with a run dashboard, loss chart, checkpoints and manifests.
- **Dataset Studio**: Local JSONL/JSON/CSV/Parquet/TXT/Markdown normalization into ChatML or plain text, duplicate detection, validation split, token statistics and short previews. Dataset samples are never written to logs or manifests.
- **Hardware Planner**: VRAM/RAM/disk/time estimates with SAFE/WARNING/HIGH RISK/UNSUPPORTED verdicts, conservative recommendations and one-click application, including QLoRA guidance for CUDA GPUs.
- **Dedicated Training Worker**: Each run executes in its own process (`noelle train-worker`) with newline-delimited JSON progress, a persistent SQLite run store, checkpoints, graceful stop, resume and OOM recommendations.
- **Training Recipes and CLI**: Save/load YAML or JSON recipes; `noelle train run|prepare|plan|list|status` for headless workflows.
- **Training Environment Profile**: Isolated venv profile (`training`, plus `cuda-quant` for QLoRA) with dependency reporting, and optional per-run interpreter selection.
- **Library Integration**: Completed full models and LoRA adapters are registered in the local model registry; adapters can be merged into standalone checkpoints for inference and evaluation.
- **Evaluation Handoff**: Finished full models can be selected directly in the Evaluation Lab; merged adapters are registered as local models.

### Notes
- The MVP trains text-generation SFT models only. DPO/KTO, MLX training, synthetic dataset generation, multi-GPU/distributed training and autonomous training agents are intentionally out of scope for this release.
- Training and datasets stay local. Nothing is uploaded to Hugging Face or any other service; exporting a model is always an explicit user action.

---

## [1.2.0] - 2026-11-26

### Added
- **Model Runnability Rules**: Pure-Python runnability evaluation rules (`noelle/runtime/runnability.py`) executed across both desktop shell and worker daemon.
- **Worker Capability Advertising**: Worker `HELLO` handshake advertises `RUNTIME_CAPS` to keep UI capability detection in sync with installed accelerators and packages.
- **Discover "Runs in Noelle" Filter**: Instant filter on the Discover page to display only checkpoints verified to run on the host system.
- **Runnability Verdict Badges**: Detailed badges on model cards and headers indicating native execution, 4-bit requirements, CPU fallbacks, or unsupported architectures.
- **Typed Load Failure Codes**: Failures report explicit codes (`UNSUPPORTED`, `NEEDS_NEWER_RUNTIME`, `GATED`) rather than raw library errors, with local filesystem cache paths sanitized and scrubbed.
- **Gated Model Access**: Preflight authentication check via `HfApi.auth_check` before initiating downloads; terminal `GATED` status with direct "Open model page" action to request access or accept terms on Hugging Face.
- **UI Error Line**: Shared `ErrorLine` component that renders escaped, wrapped, selectable, and copyable error text with an immediate "Open logs" button.
- **UI Lifecycle Guard**: Toast notification lifecycle guards and bound download slots preventing UI crashes during rapid tab navigation.
- **Diagnostics Service**: New `noelle/app/services/diagnostics.py` service to package debug reports with device telemetry and log excerpts.
- **Agent Runtime Foundation**: Initial modules for autonomous agent runtime including `repository_analyzer.py`, `environment_planner.py`, and runtime adapter factory (`adapters/factory.py`).
- **v1.2 Core Services**: SQLite conversation store (`conversation_store.py`), privacy-preserving update checker (`update_checker.py`), external Ollama and LM Studio model discovery (`external_models.py`), multi-provider manager (`provider_manager.py`), cost ledger (`cost_ledger.py`), and intelligent model router (`model_router.py`).
- **Test Fixtures**: Checkpoint fixture matrix covering ASR, Diffusion, Embeddings, LLM text, Kokoro/OmniVoice TTS, and Vision model families.

---

## [1.1.1] - 2026-11-25

### Added
- **CUDA 13.2 Wheels**: Windows installers updated with PyTorch CUDA 13.2 wheels (`cu132`) for CPython 3.11–3.14.

### Changed
- **High-Precision Windows Telemetry**: Replaced `time.monotonic()` (~15.6 ms resolution) with `time.perf_counter()` for microsecond workflow node profiling on Windows.
- **Slim Linux Assets**: Maintained CPU-optimized packages on Linux to keep installer bundles under 2 GB.

---

## [1.1.0] - 2026-11-25

### Added
- **Hybrid Cloud + Local AI Workflow Studio**: Visual node-based workflow editor (`noelle/workflow/`) supporting LLM, Embedding, STT, TTS, Vision, and RAG pipelines.
- **Cycle Detection & Zero Egress**: Graph validation with cycle detection and strict Local-Only Zero Egress enforcement to prevent accidental network egress.
- **Unified Provider Engine**: Seamlessly switch between Local inference, OpenAI, and OpenRouter backends (`noelle/providers/`).
- **Real-Time Telemetry**: Real-time marginal cost calculation, VRAM profiling, and token pricing with OS keyring secret management.
- **Cost Accounting & Decision Advisor**: Built-in financial advisor (`noelle/services/cost_advisor.py`) calculating query break-even points, TCO, and capital expenditure ROI vs cloud APIs.
- **Adversarial Evaluation Labs**: Specialized evaluation generators for Indonesian currency/jargon TTS synthesis, STT Levenshtein WER/CER, and dense embedding retrieval benchmarks (`noelle/evaluation/generators/`), plus Audio A/B Lab and Embedding Lab.
- **CLI Workflow Tools**: Added `noelle workflow run`, `noelle workflow test-gen`, and `noelle workflow advisor` commands.

### Fixed
- **Atomic Settings Persistence**: Fsynced atomic configuration writes to eliminate settings truncation on unexpected shutdowns.
- **IPC Safety**: Bounded ZeroMQ message payloads to guard against buffer overruns.
- **Process Management**: Graceful teardown of child download processes.
- **Exception Logging**: Global logging for uncaught Qt/PySide6 exceptions.

---

## [1.0.1] - 2026-11-24

### Added
- **Documentation Web Portal**: 14 guides published on `noelle.nevatal.id` covering quickstart, installation, evaluation, RAG, API, MCP, and troubleshooting.
- **SourceForge Distribution**: Mirrors and automated installer links configured for Windows, macOS, and Linux.
- **AI Agent Discovery**: Added `.well-known/agent-card.json`, `.well-known/ai-catalog.json`, `api-catalog`, `llms.txt`, and WebMCP definitions.
- **Docker Deployment**: Containerized deployment configuration for the landing site and documentation with Nginx security rules.

### Security
- **DNS Rebinding Protection**: Local API server enforces `HostGuardMiddleware`, restricting requests to loopback hosts (`127.0.0.1`, `localhost`, `[::1]`).
- **Strict Content-Type**: Required `application/json` for API POST endpoints to force browser CORS preflight and block cross-site simple POST requests.

### Fixed
- **Windows Launcher**: Resolved UTF-8 / Unicode console encoding issues in `launcher.py` and `noelle.spec`.
- **Packaging Dependencies**: Standardized on CUDA 12.4 LTS for installers.

---

## [1.0.0] - 2026-11-23

### Added
- **PySide6 Native Desktop Shell**: Modern desktop interface with light, dark, and system themes. UI never imports `torch` directly.
- **Isolated ZeroMQ Worker**: Out-of-process inference daemon with single GPU lane, VRAM pre-flight checks, LRU cache eviction, and OOM isolation.
- **Hub Discover Browser**: Instant compatibility scoring (0–100 scale), modality filters, and search.
- **Model Workspace & Analysis**: Compatibility breakdown (memory, runtime, precision, context, trust) and runtime profiles (Balanced, Quality, Fast, Low memory, Max context).
- **Multi-Modal Playgrounds**: Built-in test playgrounds for Chat, Vision Q&A, Object Detection, Speech-to-Text (ASR), Speech Synthesis (TTS), Text-to-Image Diffusion, and Embeddings.
- **RAG Studio (Knowledge Canvas)**: Local document ingestion (PDF, DOCX, Markdown, code), vector embeddings, and `sqlite-vec` semantic search with retrieval accuracy evaluation.
- **Mission Mode**: High-level planner converting natural language goals into local AI stack recommendations.
- **Evaluation Lab**: 8 built-in datasets, deterministic local scoring, historical tracking, and regression gating via `noelle eval`.
- **Integrated llama.cpp / GGUF**: Automated binary downloading with SHA-256 verification and per-session random auth keys for `llama-server`.
- **Local OpenAI API Server**: OpenAI-compatible `/v1/chat/completions`, `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/images/generations`, and `/v1/models` at `http://127.0.0.1:8765/v1`.
- **Model Context Protocol (MCP)**: Native stdio MCP server (`noelle mcp`) for Claude Code, Cursor, and agent integrations.
- **Platform Packaging**: macOS `.pkg`/`.dmg`, Windows Inno Setup `.exe`, and Linux `.deb` installers.
