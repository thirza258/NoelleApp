# Noelle logging and diagnostics

All logs live under the data root's `logs/` folder (`~/.noelle/logs` by default; set
`NOELLE_HOME` to move it). Files are size-capped and rotated, so a long session cannot fill the
disk. Every text line includes the timestamp, level, logger, process id and thread name; the
desktop, worker and API server also write the same records as JSON lines.

## Files

| File | Written by | Contents |
| --- | --- | --- |
| `app.log` | desktop shell | overview of everything at INFO and above |
| `app.jsonl` | desktop shell | the same records as JSON lines (schema below) |
| `errors.log` | desktop shell | every ERROR/CRITICAL record (quick triage) |
| `crash.log` | desktop shell | native crash dumps (faulthandler) and UI-stall stacks; one header per session |
| `worker-crash.log` | worker | native crash dumps of the runtime worker (written by the worker) |
| `ipc.log` | desktop shell | worker start/ready/crash/restart, request refusals, IPC failures |
| `downloads.log` | desktop shell | download queue, launches, retries, completion/failure |
| `download-child.log` | download child | per-file download, checksum verification, retries |
| `credentials.log` | desktop shell | OS credential-store operations (never the token) |
| `hub.log` | desktop shell | Hugging Face Hub metadata requests and failures |
| `storage.log` | desktop shell | registry changes, cache pruning, relocation |
| `models.log` | worker | model load/unload/eviction, memory estimates and timings |
| `worker.log` / `worker.jsonl` | worker | job queue, execution, cancellation, failures |
| `server.log` / `server.jsonl` | API server | startup/shutdown and server errors |
| `server-access.log` | API server | one line per HTTP request (no prompt/completion bodies) |
| `server-manager.log` | desktop shell | API server child supervision |
| `mcp.log` | MCP server | stdio tool calls and failures (protocol stays on stdout) |
| `web.log`, `rag.log`, `quantize.log` | worker | web search, retrieval, quantization |
| `tasks.log` | desktop shell | background UI task failures with tracebacks |
| `ui.log` | desktop shell | UI warnings, Qt framework messages, notebook lifecycle, UI stalls |
| `settings.log` | desktop shell | settings reload/save problems |
| `setup.log` | installer/import | Hugging Face token hand-over result (never the token) |
| `debug.log` | desktop shell | optional verbose copy (see below) |

## Structured logs (`*.jsonl`)

One JSON object per line. Every string field is redacted before it is written.

| Field | Always | Meaning |
| --- | --- | --- |
| `ts` | yes | ISO-8601 UTC timestamp with milliseconds, e.g. `2026-12-09T07:08:25.259Z` |
| `level` | yes | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `logger` | yes | logger name, e.g. `noelle.ipc` |
| `pid` | yes | process id |
| `thread` | yes | thread name |
| `msg` | yes | the formatted, redacted message |
| `proc` | yes | `desktop`, `worker` or `server` |
| `correlation_id` | when set | id shared by every record of one operation (see below) |
| `task_id` | when set | the task registry id of the operation |
| `noelle_code` | when set | `NOELLE-<AREA>-<NNN>` classification (see below) |
| `exc` | with an exception | redacted traceback text |
| `stack` | with `stack_info=True` | redacted stack text |

A record that cannot be formatted (wrong `%` arguments) becomes a `noelle.logging` ERROR line
instead of breaking logging. To pass fields explicitly: `log.error("...", extra={"noelle_code":
"NOELLE-IPC-001", "correlation_id": request_id})`.

## Correlation ids

`noelle.logging_setup` keeps the current correlation id and task id in context variables
(per thread and per asyncio task, so they never leak between threads):

```python
from noelle import logging_setup

with logging_setup.correlation(request_id, task_id=task.id):
    log.info("loading model")          # carries correlation_id / task_id

tokens = logging_setup.set_correlation("abc123")   # or set/reset explicitly
logging_setup.reset_correlation(tokens)
```

`correlation()` without an id keeps the enclosing one or generates a 12-character id. A filter on
every handler copies the ids onto each record (`extra=` values win). Text logs append
`[cid=… task=…]` to the first line only when an id is set; JSON logs carry them as fields. Worker
requests use the wire request id as correlation id, so desktop and worker lines can be matched.

## Crash and stall capture (desktop)

`logging_setup.install_desktop_hooks()` (idempotent) installs:

- `sys.excepthook` and `threading.excepthook`: CRITICAL record with `NOELLE-UI-001` and the thread
  name; the default stderr report still runs.
- `sys.unraisablehook`: WARNING for exceptions in `__del__`, finalizers and callbacks.
- `faulthandler` writing native crash dumps (segfaults, aborts) of all threads to `crash.log`.
  Each session appends a header with timestamp and pid; the file is rotated to `crash.log.1` above
  1 MB.
- A Qt message handler that routes Qt warnings/criticals to the `noelle.ui` logger (`ui.log`);
  more than 20 identical messages are suppressed.

The UI watchdog (`noelle.app.services.ui_watchdog.UiWatchdog`) ticks on the GUI thread every
250 ms. When the GUI thread has not ticked for more than 2 s (setting
`diagnostics.ui_stall_threshold_s`) it logs one WARNING with `NOELLE-UI-002` and the GUI thread's
Python stack (also appended to `crash.log`), and logs the total stall duration when the UI responds
again. Nothing is reported during shutdown. The worker writes its own `worker-crash.log`.

## Recent errors buffer

The desktop keeps its last 200 ERROR/CRITICAL records in memory
(`logging_setup.recent_errors(limit=50)`, newest first). Each item has `ts`, `level`, `logger`,
`message` (redacted), `noelle_code`, `correlation_id`, `task_id`, `exc_type`. The diagnostics
dialog and the diagnostics report show them.

## Rotation and retention

| Setting | Default | Meaning |
| --- | --- | --- |
| `logging.max_bytes` | `2000000` | size of `app.log`/`app.jsonl` (and worker/server main files) before rotation |
| `logging.backups` | `3` | rotated copies kept per main file (`app.log.1` … `app.log.3`) |
| `logging.retention_days` | `14` | rotated files (`*.log.N`, `*.jsonl.N`) older than this are deleted when logging is configured; `0` disables |
| `logging.json` | `true` | write the `*.jsonl` files |

Component files (`ipc.log`, `downloads.log`, …) keep 1 MB × 2 backups. Live files are never deleted
by retention.

## Verbosity

- Default: `app.log` and process logs at INFO; dedicated component files capture DEBUG detail.
- `NOELLE_LOG_LEVEL=DEBUG` raises the main file/process log to DEBUG.
- `NOELLE_LOG_DEBUG=1` additionally writes a complete `debug.log` for the desktop shell.
- Invalid values fall back to the default; logging never prevents startup. A file that cannot be
  opened is skipped.

## Security and redaction

Every text and JSON formatter passes messages, arguments and traceback text through
`noelle.runtime.errors.redact_secrets` before anything is written:

- Token-shaped values anywhere: Hugging Face `hf_…`, `sk-…`/`sk-or-…` keys, Google `AIza…` keys,
  `Bearer …` headers.
- Any value assigned to a credential-named key, in `key=value`, `key: value`, JSON and dict-repr
  form: key names containing `api_key`/`apikey`/`api-key` (so `x-api-key`, `OPENAI_API_KEY`),
  `access_token`, `refresh_token`, `secret`, `password`/`passwd`, `authorization`. The key and an
  auth scheme word are kept (`Authorization: Basic ****`, `"api_key": "****"`). Values such as
  `None`, `null`, `true` or an empty string are left alone.
- Ordinary text is not touched: model ids, sha256 digests, prose such as "the secret is safe" or
  "Missing API key".

Prompts and generated content are not logged by design. Code that would otherwise log user text
logs its size instead: `summarize_text(prompt)` → `"<text: 1234 chars>"`. The API access log
records only method, path, status and duration.

## Error codes

Failures carry a stable `noelle_code` (`NOELLE-<AREA>-<NNN>`) next to the subsystem's own code. The
full table, with titles, recoverability and user hints, is `CODES` in
[`noelle/error_codes.py`](../noelle/error_codes.py); every diagnostics report includes it as
`error_codes.json`. Codes used by the logging/diagnostics layer:

| Code | Logged when |
| --- | --- |
| `NOELLE-UI-001` | unhandled exception on the GUI thread or any desktop thread |
| `NOELLE-UI-002` | the GUI thread stopped processing events (stall) and when it recovers |
| `NOELLE-RUNTIME-002/003/004` | runtime crashed / not responding / restart limit reached |
| `NOELLE-STORAGE-002` | disk full |

## Resource monitoring

The status bar shows free space of the data folder (warning colour below 5 GB or 5 % free;
settings `hardware.low_disk_bytes`, `hardware.low_disk_fraction`). The hardware manager samples
this process's memory, the worker's memory and its helper processes (llama-server, the voice
bridge) every second and disk space every 30 s. The resource monitor keeps a bounded history and
logs a WARNING (`noelle.resources`) once when the worker's memory at idle points (no model loaded,
no task running) grows monotonically by more than 15 % across at least 3 idle points, or when the
desktop's memory grows by more than 50 % in an hour without a change in loaded models.

## Diagnostics

Click the runtime state in the status bar to open the diagnostics dialog: processes (desktop,
runtime, API server, training), active tasks (with Cancel), recent tasks, recent errors with hints,
resources and leak warnings, disk space, start-up integrity findings. It can export a diagnostics
report, open this folder, restart the runtime and copy a plain-text summary.

The diagnostics report (also Settings → About → Report a problem) is a zip saved to
`~/.noelle/projects/exports/` by default. It contains every `*.log` and `*.jsonl` file (last 2 MB
each, plus rotated `.1`/`.2` copies, capped at 50 MB in total), `crash.log`, `worker-crash.log`, the
3 most recent training run logs, `summary.json` (versions, process status, counts), `tasks.json`,
`errors.json`, `integrity.json`, `resources.json`, `error_codes.json` and redacted settings. Home
paths, the user name and e-mail addresses are replaced too. Nothing is uploaded; review the zip
before sharing it.
