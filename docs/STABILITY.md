# Noelle stability and reliability

Guiding rule: **Noelle must remain usable when an AI model, worker, provider or background task fails.**
A failure should leave a recoverable state and a useful diagnostic record, never an application-wide crash.

This document describes the reliability design of the desktop app (PySide6), the model runtime worker
(ZeroMQ), the cloud providers and local data. Logging and diagnostics are covered in more depth in
[LOGGING.md](LOGGING.md).

---

## 1. Reliability boundary

```
 Desktop app (PySide6)        UI, navigation, presentation state, task view, supervisor of the worker
        │   ZeroMQ DEALER ⇄ ROUTER on 127.0.0.1, session token, protocol v1,
        │   timeouts, heartbeats, validation, reconnect
 Model runtime worker         model loading, inference, RAG, embeddings, vision, STT/TTS, quantization
        │   child processes registered and reaped (llama-server, voice bridges)
 External services            cloud providers (retry, circuit breaker, consent), Hugging Face, MCP
```

Each layer fails independently:

| Failure | What happens | Where |
|---|---|---|
| Worker crashes (segfault, OOM kill, `kill -9`) | Pending requests fail at once with `WORKER_CRASHED`; the desktop restarts the worker with backoff. The window stays open. | `noelle/app/ipc/runtime_client.py` |
| Worker hangs (no heartbeats) | State `unresponsive`; pending requests are stopped and failed; after `runtime.unresponsive_kill_s` the worker is killed and restarted. | same |
| Worker keeps crashing | After `runtime.max_restarts` crashes in `runtime.restart_window_s` the circuit opens (state `failed`, `NOELLE-RUNTIME-004`). A manual restart resets it. | same |
| Broken runtime environment / protocol mismatch | Reported once as a configuration error; no restart loop. | same |
| A job thread in the worker dies | The worker respawns its lane and fails only the orphaned job. | `noelle/runtime/worker_service.py` |
| Cloud provider outage / rate limit | Bounded retries before the first token, then a circuit breaker pauses that provider. | `noelle/providers/resilience.py` |
| Damaged settings or database | The file is set aside in `~/.noelle/backups/` and recreated; the user is told. | `noelle/config/settings.py`, `noelle/storage/` |
| UI thread stalls | Logged with a GUI-thread stack (`NOELLE-UI-002`). | `noelle/app/services/ui_watchdog.py` |

## 2. Runtime supervision

States reported by `RuntimeClient.state`:

```
stopped → starting → warming → ready
                 ↘ crashed → restarting → starting …        (automatic, with backoff)
 ready → unresponsive → (recovers → ready) | (killed → restarting)
 ready → reconnecting → ready                               (socket error, worker still alive)
 crashed ×N → failed                                         (circuit open; manual restart only)
```

- **Backoff**: `restart_backoff_s × 2^(n-1)`, capped at `restart_backoff_max_s`.
- **No automatic restart** after a user stop, during shutdown, after an initialisation error or a protocol
  mismatch. Failed requests are **never replayed**: the user decides whether to retry.
- **Start timeout**: a worker that is not ready within `runtime.start_timeout_s` is stopped (`NOELLE-RUNTIME-008`).
- **Orphans**: the worker registers its helper processes (pid, create time, command signature) and kills them
  on exit; at start-up both the desktop and the worker sweep helpers whose owner is gone. PID reuse is
  guarded by the create time and signature.
- `RuntimeClient.supervisor_status()` exposes the state, restarts, circuit, last crash, IPC counters and the
  worker's own health (`lane_alive`, `queue_depth`, `current`, …) to the diagnostics dialog and reports.

## 3. IPC rules

- **Versioning**: every frame carries `"v": 1`; a missing `v` means 1. Any other version is refused with
  `PROTOCOL_MISMATCH` (requests) or dropped and counted (events).
- **Authentication**: every request carries the per-session token, compared in constant time. The worker binds
  to loopback only.
- **Validation**: frames that are not JSON objects, have a non-string id, an empty event name or a non-object
  payload are dropped and counted (`ipc.invalid`). Duplicate terminal events, events for unknown or finished
  requests, and late tokens are ignored and counted (`ipc.late`).
- **Timeouts** are per command (`REQUEST_TIMEOUTS_S`, overridable with `runtime.request_timeouts`) and measure
  *inactivity*: the clock pauses while a job is queued in the worker or while the client is disconnected. A
  timed-out request is stopped in the worker (targeted `STOP_GENERATION`) and fails with `NOELLE-IPC-002`.
- **Cancellation**: `STOP_GENERATION` with a request id stops that request from any client; with no id it stops
  only the sender's own requests; `{"target_id": "*", "scope": "all"}` stops everything. Queued jobs are
  cancelled at once.
- **Backpressure**: the worker refuses work past `--max-queue` with `BUSY`; the desktop outbox is capped; the
  listener batches frames and adjacent tokens are coalesced before they reach the UI. ZeroMQ high-water marks
  stay unlimited on purpose: a ROUTER silently drops frames past its HWM, which would lose tokens.
- **Duplicates**: a second request with an active id is refused with `DUPLICATE_REQUEST`.

## 4. Task lifecycle

`noelle/tasks/` is the single task registry. States:

```
QUEUED → INITIALIZING → RUNNING → COMPLETED | FAILED | CANCELLED
                                   (INTERRUPTED: found unfinished at the next start)
```

- Transitions are monotonic; late or duplicate events after a terminal state are ignored.
- Every task has an id and a correlation id; worker requests use the request id as task id.
- `dedupe_key` refuses a second active copy of the same operation (`NOELLE-TASK-005`).
- Per-category concurrency limits (`tasks.limits`) queue extra runner tasks FIFO.
- `cancel()` asks the owner to stop and forces the `CANCELLED` state after `tasks.cancel_grace_s`; timeouts fail
  the task (`NOELLE-TASK-003`) and ask the owner to stop. Cleanup hooks run exactly once.
- History is kept in `~/.noelle/tasks.db` (written by a background thread, pruned after 30 days / 5000 rows).
  Tasks still active when Noelle closed or crashed are reported at the next start as `INTERRUPTED`.
- Worker requests, background jobs (`TaskRunner`), downloads, training runs and provider streams all report to
  the registry, so the UI can be rebuilt from it and nothing is left "busy" forever.

## 5. Resources

- Telemetry: RAM, VRAM/unified memory, CPU, disk (data root and HF cache), desktop RSS, worker RSS and its
  helpers. A low-disk warning fires below `hardware.low_disk_bytes` or `hardware.low_disk_fraction`.
- Leak heuristic: idle worker RSS after settling and desktop RSS growth over time
  (`diagnostics.leak_*`); warnings appear in the diagnostics dialog and logs.
- Model lifecycle: unload is measured (`freed_bytes`, memory before/after). `--max-loaded-models` evicts the
  least recently used unpinned model. A load that cannot fit next to pinned models is refused before it starts
  (`OOM` with `preflight: true`; "Load anyway" forces it).
- Pre-flight: model files are checked for missing shards, dangling links and partial blobs
  (`MODEL_INCOMPLETE`); quantization, downloads and training check free disk space first (`DISK_FULL`).
- OOM: recognised for CUDA, MPS and MLX; caches are flushed and `recovered` is reported honestly.

## 6. Providers

- Retries only for rate limits, overload, timeouts, network errors and 5xx, only before the first streamed
  token, within a time budget, honouring `Retry-After` (`providers.retry.*`).
- Circuit breaker per provider after repeated retryable failures (`providers.circuit.*`); authentication,
  quota and request errors do not count.
- Missing keys fail before any request; a key rejected with 401/403 fails fast until it changes or passes
  "Test connection". If the OS vault refuses a key it is used for this session only and the user is told.
- **No silent switching**: a different model or provider is used only after the user consents, naming the
  destination; `ModelRouter` fallback is off by default; metrics record every substitution.
- Cancelling a cloud stream closes its socket.

## 7. Data integrity

- Atomic writes (temp file, fsync, `os.replace`, directory fsync) for settings, manifests, training configs,
  component manifests and other state files. Stale `*.noelle-tmp` files are swept at start-up.
- SQLite databases: the schema version is checked **before** anything is written; data from a newer Noelle is
  refused untouched (`NOELLE-STORAGE-004`). Migrations take a backup first and run in a transaction.
  Real corruption is moved to `~/.noelle/backups/` and the database recreated (`NOELLE-STORAGE-003`); a locked,
  read-only or full database is never treated as corruption.
- Multi-step writes (chat messages, experiment results, workflow cases) are single transactions.
- Downloads reserve disk space for all running jobs, and the unfinished queue is restored as paused.
- A start-up integrity check (background thread) reports recoveries, schema problems, damage and low space.
- User data stays in `~/.noelle` (or `NOELLE_HOME`); upgrades never overwrite it.

## 8. Error codes

Wire codes (`OOM`, `TIMEOUT`, …) are unchanged; every error payload also carries `noelle_code`.
Missing hints are filled in from this table. Source: `noelle/error_codes.py`.

| Code | Meaning | Recoverable | What to do |
|---|---|---|---|
| `NOELLE-UI-001` | UI failure | yes | An unexpected error occurred in the desktop window. The error was logged; export a diagnostics report if it repeats. |
| `NOELLE-UI-002` | UI not responding | yes | The window stopped processing events for a while. Background work continues; this is logged for investigation. |
| `NOELLE-IPC-001` | Communication failure | yes | Noelle lost its connection to the model runtime. It reconnects or restarts the runtime automatically. |
| `NOELLE-IPC-002` | Request timed out | yes | The runtime did not answer in time. The request was stopped; try again or use a smaller model. |
| `NOELLE-IPC-003` | Protocol version mismatch | no | The runtime environment was built for a different Noelle version. Update or recreate it in Settings. |
| `NOELLE-IPC-004` | Invalid request or message | no | A malformed request or reply was rejected. This is a bug; please export a diagnostics report. |
| `NOELLE-IPC-005` | Runtime busy | yes | Too many requests are queued in the runtime. Wait for running jobs to finish, then try again. |
| `NOELLE-IPC-006` | Duplicate request | no | The same request was submitted twice; the second copy was refused. |
| `NOELLE-IPC-007` | Unauthorized connection | no | A process without the session token tried to use the runtime. The request was refused. |
| `NOELLE-RUNTIME-001` | Runtime initialization failure | no | The model runtime could not start. Check the runtime Python and installed extras in Settings. |
| `NOELLE-RUNTIME-002` | Runtime crashed | yes | The model runtime stopped unexpectedly. Noelle restarts it; try a smaller or 4-bit model if it repeats. |
| `NOELLE-RUNTIME-003` | Runtime not responding | yes | The model runtime stopped sending heartbeats. Noelle restarts it automatically. |
| `NOELLE-RUNTIME-004` | Runtime restart limit reached | no | The runtime crashed repeatedly, so automatic restarts were paused. Restart it manually from the status bar after checking the runtime log. |
| `NOELLE-RUNTIME-005` | Runtime dependency missing | no | A Python package the request needs is not installed in the runtime environment. |
| `NOELLE-RUNTIME-006` | Unsupported by this runtime | no | This model or task is not supported by the installed runtime. Choose another model or update the runtime. |
| `NOELLE-RUNTIME-007` | Internal runtime error | yes | The runtime hit an unexpected error. The details are in worker.log. |
| `NOELLE-RUNTIME-008` | Runtime start timed out | yes | The runtime did not become ready in time. Noelle stopped it; check worker.log for the cause. |
| `NOELLE-MODEL-001` | Model loading failure | no | The model could not be loaded. Check the model files, its precision and the runtime log. |
| `NOELLE-MODEL-002` | Model not found | no | The model is not downloaded or not loaded. Download it from Discover or pick another model. |
| `NOELLE-MODEL-003` | Remote code blocked | no | This model needs custom code from its repository. Trust the repository in Settings only if you trust its publisher. |
| `NOELLE-MODEL-004` | Model access denied | no | The model is gated. Accept its licence on Hugging Face and sign in with a token that has access. |
| `NOELLE-MODEL-005` | Model files incomplete | yes | Some model files are missing or damaged. Resume or repeat the download from Storage. |
| `NOELLE-GPU-001` | Out of memory | yes | The accelerator or system ran out of memory. Unload other models, reduce the context, or use a quantized model. |
| `NOELLE-GPU-002` | Model will not fit | yes | The memory estimate says this request cannot fit. Unload models or choose a smaller precision. |
| `NOELLE-PROVIDER-001` | External provider failure | yes | The cloud provider returned an error. Try again later or choose another provider. |
| `NOELLE-PROVIDER-002` | Provider authentication failure | no | The API key is missing, invalid or lacks access. Update it in Settings › Providers. |
| `NOELLE-PROVIDER-003` | Provider rate limit | yes | The provider is rate limiting requests. Noelle retried; wait a moment before trying again. |
| `NOELLE-PROVIDER-004` | Provider quota exceeded | no | The provider account reached its quota or billing limit. |
| `NOELLE-PROVIDER-005` | Provider unreachable | yes | Noelle could not reach the provider (network error or timeout). Check the internet connection. |
| `NOELLE-PROVIDER-006` | Provider temporarily disabled | yes | The provider failed repeatedly, so Noelle paused requests to it for a short cool-down. |
| `NOELLE-PROVIDER-007` | Cloud use not permitted | no | Local-only mode is on or consent was declined, so nothing was sent to the cloud. |
| `NOELLE-PROVIDER-008` | Provider model unavailable | no | The provider does not offer this model to your API key. Choose another model. |
| `NOELLE-PROVIDER-009` | Request rejected by provider | no | The provider rejected the request (too large or invalid). Shorten the input or change parameters. |
| `NOELLE-STORAGE-001` | Storage failure | yes | Noelle could not read or write its data. Check folder permissions and free disk space. |
| `NOELLE-STORAGE-002` | Disk full | yes | There is not enough free disk space. Free space or move the model cache in Settings › Storage. |
| `NOELLE-STORAGE-003` | Damaged data recovered | yes | A damaged file or database was set aside and replaced. A copy is kept in the backups folder. |
| `NOELLE-STORAGE-004` | Data from a newer Noelle | no | This data was written by a newer Noelle version. Update Noelle to use it; it was not modified. |
| `NOELLE-TASK-001` | Task execution failure | yes | The operation failed. The message above explains why; details are in the logs. |
| `NOELLE-TASK-002` | Task interrupted | yes | The operation was still running when Noelle closed or crashed. Start it again. |
| `NOELLE-TASK-003` | Task timed out | yes | The operation took longer than its time limit and was stopped. |
| `NOELLE-TASK-004` | Task cancelled | yes | The operation was cancelled. |
| `NOELLE-TASK-005` | Duplicate task refused | yes | The same operation is already running. Wait for it to finish or cancel it first. |

## 9. Settings

All keys are optional; the defaults are in `noelle/config/default_settings.json`.

| Key | Default | Meaning |
|---|---|---|
| `runtime.auto_restart` | `true` | Restart a crashed worker automatically |
| `runtime.max_restarts` / `runtime.restart_window_s` | 3 / 300 | Circuit breaker for restart loops |
| `runtime.restart_backoff_s` / `runtime.restart_backoff_max_s` | 1.0 / 30.0 | Restart backoff |
| `runtime.start_timeout_s` | 120 | Time for the worker to become ready |
| `runtime.heartbeat_timeout_s` | 20 | Silence before the worker counts as unresponsive |
| `runtime.unresponsive_kill_s` | 60 | Unresponsive time before the worker is killed and restarted |
| `runtime.reconnect_attempts` | 2 | Socket reconnects before a restart |
| `runtime.request_timeouts` | `{}` | Per-command inactivity timeouts, e.g. `{"GENERATE_STREAM": 600}` |
| `runtime.max_queue` / `runtime.max_loaded_models` / `runtime.slow_job_s` | worker defaults (64 / unlimited / 600) | Worker limits |
| `tasks.limits` / `tasks.cancel_grace_s` | built-in / 10 | Concurrency per category; forced-cancel grace |
| `providers.retry.*` | 3 attempts, 1 s base, 20 s cap, 60 s budget | Provider retries |
| `providers.circuit.failure_threshold` / `cooldown_s` | 5 / 60 | Provider circuit breaker (read at start) |
| `logging.max_bytes` / `backups` / `retention_days` / `json` | 2 MB / 3 / 14 / true | Log rotation and JSON logs |
| `hardware.disk_interval_s` / `low_disk_bytes` / `low_disk_fraction` | 30 / 5 GiB / 0.01 | Disk sampling and low-space warning |
| `diagnostics.ui_stall_threshold_s` | 2.0 | UI stall threshold |
| `diagnostics.resource_sample_interval_s`, `leak_idle_growth`, `leak_min_idle_points`, `app_leak_growth`, `app_leak_window_s` | 10, 0.15, 3, 0.5, 3600 | Resource history and leak heuristics |

## 10. Tests

| Roadmap scenario | Coverage |
|---|---|
| 1. Kill the Python worker | `tests/unit/test_runtime_supervisor.py` (fake worker: restart < 10 s, circuit, wedged worker, reconnect); `tests/integration/test_stability.py` (real worker killed mid-generation fails fast); `scripts/soak_test.py --kill-every N` |
| 2. Cancel model loading midway | `test_stability.py::test_cancelled_model_load_leaves_nothing_resident` |
| 3. Internet lost during cloud inference | `tests/unit/test_provider_resilience.py` (transport errors, retry budget, circuit breaker, cancel of a blocked socket read) |
| 4. Repeated load/unload | `scripts/soak_test.py` leak check; `test_stability.py::test_short_soak_cycles_cancels_and_concurrency` |
| 5. Many long tasks at once | soak `--concurrent`; `tests/unit/test_task_registry.py` (limits, races); `tests/unit/test_task_services.py` |
| 6. Disk full during download | `tests/unit/test_storage_services_reliability.py` (reservation, plan-time refusal); `tests/unit/test_atomic_writes.py` (ENOSPC mid-write, killed writer) |
| 7. Restart while a task runs | `test_task_registry.py` (INTERRUPTED recovery); download queue restored paused |
| 8. No CUDA / not enough VRAM | OOM injection (`tests/integration/test_worker_runtime.py`), pre-flight refusal and pinned-model tests (`tests/unit/test_stability_runtime.py`) |
| 9. Upgrade from older data | `tests/unit/test_storage_reliability.py` (legacy registry/chats upgrades, newer-schema refusal with byte-identical files) |
| 10. 12–24 h run | `scripts/soak_test.py --duration 86400 --kill-every 50 --report soak.json` |

Run them:

```bash
QT_QPA_PLATFORM=offscreen pytest tests/unit tests/e2e -m "not integration and not network and not perf"
pytest tests/integration -m integration          # needs the small models in the local HF cache
python scripts/soak_test.py --duration 600        # exit code 0 = passed
```

Unit and e2e tests get a temporary `HF_HUB_CACHE`, so they never write to the real Hugging Face cache.

### Measured on an Apple M2 Pro (16 GB, macOS, no CUDA), 2026-12-09

| Target | Result |
|---|---|
| UI recovery after a worker crash < 10 s | Real app, real worker, `SIGKILL` twice: back to `ready` in 2.45 s and 3.53 s |
| Dead worker noticed by a waiting request | < 5 s (integration test); about 0.5 s typical |
| No memory growth on repeated load/unload | 180 s soak, 167 cycles, 55 cancels, 4 kills: idle worker RSS 575.6 → 575.9 MB (+0.06 %) |
| No hung requests | 0 hangs in all soak runs |

### Not verified here

- The 24-hour soak (only minutes were run).
- CUDA paths, Windows and Linux (including `psutil.pid_exists` liveness on Windows), installers and upgrades.
- Real power loss (atomic writes rely on fsync), a disk actually filling during a download (simulated), and a
  real network outage (simulated with mock transports and a local socket server).
