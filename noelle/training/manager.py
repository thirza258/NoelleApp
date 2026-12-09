"""Desktop-side training orchestrator: one child process per run, JSON progress lines."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from noelle.config import Settings
from noelle.runtime.client import PACKAGE_PARENT, worker_command
from noelle.runtime.errors import redact_secrets
from noelle.storage import atomic
from noelle.training.autotune import (
    AutotuneError,
    AutotuneSpec,
    Trial,
    best_trial,
    build_trials,
    outcome_from_run,
    apply_outcome,
    rank_trials,
    winning_config,
)
from noelle.training.config import ConfigError, TrainingConfig
from noelle.training.distributed import accelerate_command, list_cuda_gpus, multi_gpu_problem, select_gpu_ids
from noelle.training.store import TrainingStore

log = logging.getLogger("noelle.training.manager")
LOG_MAX_BYTES = 5 * 1024 * 1024  # training.log rotates to training.log.1 past this size


def _alive(obj: Any) -> bool:
    try:
        import shiboken6

        return bool(shiboken6.isValid(obj))
    except Exception:  # noqa: BLE001 - shiboken is present with PySide6, but never assume
        return True

_DEPENDENCY_SCRIPT = """
import importlib.metadata as metadata, importlib.util as util, json
names = ["torch", "transformers", "datasets", "accelerate", "peft", "trl"]
versions = {}
for name in names:
    try:
        versions[name] = metadata.version(name)
    except Exception:
        versions[name] = None
missing = [name for name in names if not versions.get(name)]
bitsandbytes = util.find_spec("bitsandbytes") is not None
versions["bitsandbytes"] = "installed" if bitsandbytes else None
for name in ("mlx", "mlx-lm"):
    try:
        versions[name] = metadata.version(name)
    except Exception:
        versions[name] = None
import platform
apple = platform.system() == "Darwin" and platform.machine() == "arm64"
print(json.dumps({"versions": versions, "missing": missing, "bitsandbytes": bitsandbytes,
                  "compatible": not missing, "apple_silicon": apple}))
"""


def _format_event(event: dict[str, Any]) -> str:
    kind = str(event.get("type") or "")
    if kind == "training.progress":
        parts = [f"step {event.get('step') or 0}/{event.get('total_steps') or '?'}"]
        loss = event.get("loss")
        if isinstance(loss, (int, float)):
            parts.append(f"loss {loss:.4f}")
        if isinstance(event.get("learning_rate"), (int, float)):
            parts.append(f"lr {event['learning_rate']:.2e}")
        if isinstance(event.get("gpu_memory_mb"), (int, float)):
            parts.append(f"VRAM {event['gpu_memory_mb']:.0f} MB")
        return " · ".join(parts)
    if kind == "training.plan":
        plan = event.get("plan") or {}
        return (f"plan: {plan.get('risk')} · {plan.get('mode')} · {plan.get('precision')} · "
                f"{plan.get('expected_steps')} steps")
    if kind == "training.dataset":
        report = event.get("report") or {}
        return (f"dataset: {report.get('train', 0)} train / {report.get('validation', 0)} validation rows · "
                f"sha256 {(report.get('sha256') or '')[:12]}")
    if kind == "training.preparing":
        return f"preparing {event.get('stage') or 'training'}"
    if kind == "training.started":
        return f"training started ({event.get('mode') or 'sft'})"
    if kind == "training.checkpoint":
        return f"checkpoint saved: {event.get('path')}"
    if kind == "training.eval":
        loss = event.get("eval_loss")
        return f"validation loss {loss:.4f}" if isinstance(loss, (int, float)) else "validation finished"
    if kind == "training.completed":
        return f"completed: {event.get('output_path')}"
    if kind == "training.stopped":
        return f"stopped at a checkpoint: {event.get('output_path') or ''}".rstrip(": ")
    if kind in ("training.warning", "training.error"):
        return f"{kind.split('.')[-1]}: {event.get('message')}"
    return ""


def _require_checkpoint(checkpoint: dict[str, Any]) -> None:
    """Resuming from a checkpoint that was deleted would silently restart from scratch: refuse."""
    path = Path(str(checkpoint.get("path") or ""))
    if not str(checkpoint.get("path") or "") or not path.exists():
        raise ConfigError([f"The latest checkpoint of this run no longer exists ({path}). Start a new run to "
                           "train from the beginning."])


def _rotate_log(path: Path, max_bytes: int | None = None) -> None:
    """Keep one previous generation (``training.log.1``) once the log passes ``max_bytes``."""
    limit = LOG_MAX_BYTES if max_bytes is None else max_bytes
    try:
        if path.stat().st_size < limit:
            return
    except FileNotFoundError:
        return
    os.replace(path, path.with_name(path.name + ".1"))


def _dependency_report_for_python(python: str) -> dict[str, Any]:
    try:
        result = subprocess.run([python, "-c", _DEPENDENCY_SCRIPT], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=60,
                                stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"versions": {}, "missing": ["torch", "transformers", "datasets", "accelerate", "peft", "trl"],
                "bitsandbytes": False, "compatible": False, "error": str(exc)}
    if result.returncode != 0:
        return {"versions": {}, "missing": ["torch", "transformers", "datasets", "accelerate", "peft", "trl"],
                "bitsandbytes": False, "compatible": False,
                "error": (result.stderr or "The training interpreter could not run.").strip()[-400:]}
    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"versions": {}, "missing": [], "bitsandbytes": False, "compatible": False,
                "error": "The training interpreter returned an unreadable dependency report."}
    return payload if isinstance(payload, dict) else {"compatible": False, "missing": [], "versions": {}}


class TrainingManager(QObject):
    job_added = Signal(str)
    job_updated = Signal(str)
    job_finished = Signal(str, bool)
    log_line = Signal(str, str)

    def __init__(self, settings: Settings, registry: Any, store: TrainingStore | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.registry = registry
        self.store = store or TrainingStore()
        self._processes: dict[str, QProcess] = {}
        self._buffers: dict[str, str] = {}
        self._stderr: dict[str, list[str]] = {}
        self._python_usable: dict[str, bool] = {}
        self._reconcile()

    def _reconcile(self) -> None:
        """A run cannot outlive the shell's QProcess handles: mark leftovers resumable."""
        for run in self.store.list(500):
            if run.get("status") in ("queued", "preparing", "training", "stopping"):
                self.store.update(run["id"], status="interrupted",
                                  error="Noelle closed while this run was active. Resume from its last checkpoint.")

    # ------------------------------------------------------------------ API
    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.list(limit)

    def get(self, run_id: str) -> dict[str, Any] | None:
        return self.store.get(run_id)

    def active_runs(self) -> list[dict[str, Any]]:
        return [run for run in self.store.list(200) if run.get("id") in self._processes]

    def is_active(self, run_id: str) -> bool:
        return run_id in self._processes

    def has_active_run(self) -> bool:
        return bool(self._processes)

    def start(self, config: TrainingConfig, *, run_id: str | None = None, resume: bool = False) -> str:
        config.validate()
        if self._processes:
            raise ConfigError(["Another training run is active. Stop it before starting a new one."])
        self._check_launch(config)
        if resume and run_id:
            run = self.store.get(run_id)
            if run is None:
                raise ConfigError([f"Training run not found: {run_id}"])
            latest = self.store.latest_checkpoint(run_id)
            if latest is None:
                raise ConfigError(["No checkpoint is available to resume from."])
            _require_checkpoint(latest)
            config.resume_from = str(latest["path"])
        else:
            run = self.store.create(config)
            run_id = run["id"]
        path = self.store.config_path(run_id)
        atomic.atomic_write_text(path, json.dumps(config.to_dict(), indent=2, default=str))
        self.store.update(run_id, status="queued", error=None, finished_at=None, pid=None)
        process = self._spawn(run_id, path, config)
        self.job_added.emit(run_id)
        self._append_log(run_id, f"$ {process.program()} {' '.join(process.arguments())}")
        process.start()
        return run_id

    def stop(self, run_id: str, *, force: bool = False) -> None:
        process = self._processes.get(run_id)
        if process is not None:
            run = self.store.get(run_id) or {}
            if run.get("status") in ("completed", "failed", "oom", "stopped"):
                return
            self.store.update(run_id, status="stopping")
            if force:
                try:
                    process.kill()
                except RuntimeError:
                    pass
            else:
                # The worker polls this marker, so Stop is graceful on Windows too
                # (QProcess.terminate() is a hard TerminateProcess there).
                try:
                    (self.store.run_dir(run_id) / "stop.requested").write_text("stop\n", encoding="utf-8")
                except OSError:
                    try:
                        process.terminate()
                    except RuntimeError:
                        pass
            self.job_updated.emit(run_id)
            return
        self.store.update(run_id, status="stopped", finished_at=time.time())
        self.job_finished.emit(run_id, False)

    def resume(self, run_id: str) -> str:
        if self._processes:
            raise ConfigError(["Another training run is active. Stop it before resuming."])
        run = self.store.get(run_id)
        if run is None:
            raise ConfigError([f"Training run not found: {run_id}"])
        config = TrainingConfig.from_dict(run.get("config") or {})
        latest = self.store.latest_checkpoint(run_id)
        if latest is None:
            raise ConfigError(["No checkpoint is available to resume from."])
        _require_checkpoint(latest)
        self._check_launch(config)
        config.resume_from = str(latest["path"])
        self.store.update(run_id, status="queued", finished_at=None, error=None)
        config_path = self.store.config_path(run_id)
        atomic.atomic_write_text(config_path, json.dumps(config.to_dict(), indent=2, default=str))
        process = self._spawn(run_id, config_path, config)
        process.start()
        self.job_updated.emit(run_id)
        return run_id

    def logs(self, run_id: str) -> str:
        path = self.store.log_path(run_id)
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def checkpoints(self, run_id: str) -> list[dict[str, Any]]:
        return self.store.checkpoints(run_id)

    def metrics(self, run_id: str) -> list[dict[str, Any]]:
        return self.store.metrics(run_id)

    def merge(self, base: str, adapter: str, output: str, *, backend: str = "transformers") -> str:
        """Merge in a child process so the desktop shell never imports torch (or mlx)."""
        python = self.training_python()
        command = ([python, "-m", "noelle"] if python else worker_command()) + [
            "train", "merge", "--base", base, "--adapter", adapter, "--output", output]
        if backend == "mlx":
            command += ["--backend", "mlx"]
        environment = dict(os.environ)
        existing = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = PACKAGE_PARENT + (os.pathsep + existing if existing else "")
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                env=environment, stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "The merge process failed.").strip()
            raise RuntimeError(detail[-800:])
        return output

    def dependencies(self) -> dict[str, Any]:
        python = self.training_python()
        if python and os.path.realpath(python) != os.path.realpath(sys.executable):
            report = _dependency_report_for_python(python)
        else:
            from noelle.training.trainer import dependency_report

            report = dependency_report()
        report["cuda_gpus"] = len(list_cuda_gpus())  # nvidia-smi: never imports torch in the shell
        return report

    def _check_launch(self, config: TrainingConfig) -> None:
        """Refuse launches this machine cannot run before a run record is created."""
        if config.world_size > 1:
            problem = multi_gpu_problem(python=self.training_python(), requested=config.world_size)
            if problem:
                raise ConfigError([problem])

    def training_python(self) -> str | None:
        environment = self.settings.get("training.environment")
        if not environment:
            return None
        from noelle.runtime import environment_manager

        try:
            python = str(environment_manager.python_for(str(environment)))
        except Exception:  # noqa: BLE001 - fall back to the app interpreter with a visible warning
            return None
        if getattr(sys, "frozen", False) and not self._environment_has_noelle(python):
            # A packaged build keeps Noelle inside the executable; a plain venv cannot
            # import it. Use the bundled training stack instead of failing at startup.
            log.warning("Training environment '%s' cannot import Noelle; using the bundled runtime.", environment)
            return None
        return python

    def _environment_has_noelle(self, python: str) -> bool:
        cached = self._python_usable.get(python)
        if cached is not None:
            return cached
        environment = dict(os.environ)
        environment["PYTHONPATH"] = PACKAGE_PARENT
        try:
            result = subprocess.run([python, "-c", "import noelle"], capture_output=True, timeout=20,
                                    env=environment, stdin=subprocess.DEVNULL)
            usable = result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            usable = False
        self._python_usable[python] = usable
        return usable

    def shutdown(self) -> None:
        for run_id, process in list(self._processes.items()):
            try:
                (self.store.run_dir(run_id) / "stop.requested").write_text("stop\n", encoding="utf-8")
            except OSError:
                pass
            try:
                if process.state() != QProcess.ProcessState.NotRunning:
                    if not process.waitForFinished(5000):
                        process.terminate()
                        if not process.waitForFinished(2000):
                            process.kill()
                            process.waitForFinished(2000)
                if process.state() == QProcess.ProcessState.NotRunning:
                    self._processes.pop(run_id, None)
                    run = self.store.get(run_id) or {}
                    if run.get("status") in ("queued", "preparing", "training", "stopping"):
                        self.store.update(run_id, status="stopped", finished_at=time.time())
            except RuntimeError:
                pass

    # -------------------------------------------------------------- internal
    def _spawn(self, run_id: str, config_path: Path, config: TrainingConfig | None = None) -> QProcess:
        try:
            (self.store.run_dir(run_id) / "stop.requested").unlink(missing_ok=True)
        except OSError:
            pass
        process = QProcess(self)
        process.setProcessEnvironment(self._environment())
        command, args = self._command(run_id, config_path, config)
        process.setProgram(command)
        process.setArguments(args)
        process.readyReadStandardOutput.connect(lambda r=run_id: self._on_stdout(r))
        process.readyReadStandardError.connect(lambda r=run_id: self._on_stderr(r))
        process.finished.connect(lambda code, status, r=run_id: self._on_finished(r, code))
        process.errorOccurred.connect(lambda error, r=run_id: self._on_process_error(r, error))
        self._processes[run_id] = process
        self._buffers[run_id] = ""
        self._stderr[run_id] = []
        return process

    def _command(self, run_id: str, config_path: Path,
                 config: TrainingConfig | None = None) -> tuple[str, list[str]]:
        python = self.training_python()
        if config is not None and config.world_size > 1:
            # One worker per GPU (DDP); the launcher stays the single QProcess this manager tracks.
            gpu_ids = select_gpu_ids(config.world_size, config.params.gpu_ids)
            command = accelerate_command(python or sys.executable, run_id, config_path, gpu_ids)
            return command[0], command[1:]
        if python:
            # Use the environment's console interpreter directly (no pythonw swap).
            return python, ["-m", "noelle", "train-worker", "--run-id", run_id, "--config", str(config_path)]
        command = worker_command()
        return command[0], command[1:] + ["train-worker", "--run-id", run_id, "--config", str(config_path)]

    def _environment(self) -> QProcessEnvironment:
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        existing = env.value("PYTHONPATH")
        env.insert("PYTHONPATH", PACKAGE_PARENT + (os.pathsep + existing if existing else ""))
        env.insert("NOELLE_TRAINING_WORKER", "1")
        return env

    def _on_stdout(self, run_id: str) -> None:
        process = self._processes.get(run_id)
        if process is None:
            return
        try:
            chunk = bytes(process.readAllStandardOutput()).decode("utf-8", "replace")
        except RuntimeError:
            return
        buffer = self._buffers.get(run_id, "") + chunk
        lines = buffer.split("\n")
        self._buffers[run_id] = lines.pop()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                self._append_log(run_id, line)
                continue
            if isinstance(event, dict):
                self._append_log(run_id, _format_event(event) or line)
                self._apply_event(run_id, event)
            else:
                self._append_log(run_id, line)

    def _on_stderr(self, run_id: str) -> None:
        process = self._processes.get(run_id)
        if process is None:
            return
        try:
            text = bytes(process.readAllStandardError()).decode("utf-8", "replace")
        except RuntimeError:
            return
        for line in text.splitlines():
            if line.strip():
                self._stderr.setdefault(run_id, []).append(line.strip())
                self._append_log(run_id, line.strip())
                self.log_line.emit(run_id, line.strip())

    def _apply_event(self, run_id: str, event: dict[str, Any]) -> None:
        kind = str(event.get("type") or "")
        if kind == "training.progress":
            # The worker owns metric persistence; adding it here would duplicate every row.
            self.job_updated.emit(run_id)
        elif kind == "training.dataset":
            report = event.get("report") or {}
            self.store.update(run_id, dataset_sha=report.get("sha256"))
            self.job_updated.emit(run_id)
        elif kind == "training.checkpoint":
            # Persisted by the worker's TrainerCallback.
            self.job_updated.emit(run_id)
        elif kind == "training.warning":
            self._append_log(run_id, "WARNING: " + str(event.get("message") or ""))
            self.job_updated.emit(run_id)
        elif kind == "training.error":
            run = self.store.get(run_id) or {}
            if run.get("status") in ("completed", "failed", "oom", "stopped"):
                return
            message = str(event.get("message") or "Training failed.")
            recommendations = event.get("recommendations") or []
            if recommendations:
                message += " Recommended: " + "; ".join(str(item) for item in recommendations)
            self.store.update(run_id, status="oom" if event.get("code") == "OOM" else "failed",
                              error=message, finished_at=time.time())
            self.job_finished.emit(run_id, False)
        elif kind in ("training.stopped", "training.paused"):
            self.store.update(run_id, status="stopped", output_path=event.get("output_path"),
                              manifest_json=json.dumps(event.get("manifest") or {}, default=str),
                              finished_at=time.time())
            if event.get("output_path"):
                self._register_artifact(run_id)
            self.job_finished.emit(run_id, False)
        elif kind == "training.completed":
            self.store.update(run_id, status="completed", output_path=event.get("output_path"),
                              manifest_json=json.dumps(event.get("manifest") or {}, default=str),
                              finished_at=time.time())
            self._register_artifact(run_id)
            self.job_finished.emit(run_id, True)
        elif kind == "training.started":
            self.store.update(run_id, status="training", started_at=time.time())
            self.job_updated.emit(run_id)

    def _register_artifact(self, run_id: str) -> None:
        run = self.store.get(run_id)
        if run is None or not run.get("output_path"):
            return
        config = run.get("config") or {}
        model = config.get("model") if isinstance(config.get("model"), dict) else {}
        base = str(model.get("id") or "")
        parsed = TrainingConfig.from_dict({**config, "mode": config.get("mode") or run.get("mode") or "lora"})
        if parsed.trial:
            return  # auto-tune trials are scored, never added to the library
        if parsed.backend == "mlx":
            self._register_mlx_artifact(run, parsed, base)
            return
        output = Path(str(run["output_path"]))
        size = sum(item.stat().st_size for item in output.rglob("*") if item.is_file()) if output.exists() else 0
        try:
            if parsed.uses_lora:
                from noelle.app.services.model_registry import AdapterRecord

                adapter_id = f"{run.get('output_name') or 'adapter'}-{run_id[-6:]}"
                self.registry.add_adapter(AdapterRecord(adapter_id, base or None, str(output), size))
            else:
                from noelle.app.services.model_registry import ModelRecord

                repo_id = f"trained/{run.get('output_name') or run_id}"
                self.registry.upsert_model(ModelRecord(
                    repo_id=repo_id, pipeline_tag="text-generation", local_path=str(output), source="local",
                    base_model=base or None, size_bytes=size, engine="transformers",
                    metadata={"training_run": run_id, "mode": run.get("mode"), "base_model": base}))
        except Exception:  # noqa: BLE001 - training output must remain usable even if registration fails
            log.exception("Could not register training output for %s", run_id)
            self._append_log(run_id, "ERROR: training finished but could not be registered in the library.")

    def _register_mlx_artifact(self, run: dict[str, Any], config: TrainingConfig, base: str) -> None:
        """MLX adapters are not PEFT adapters: only a fused MLX model goes into the library."""
        run_id = str(run["id"])
        manifest = run.get("manifest") or {}
        fused = manifest.get("fused_path")
        if not fused or not Path(str(fused)).is_dir():
            self._append_log(run_id, "MLX adapter saved in the run folder. Use Merge adapter to fuse it into a "
                                     "full MLX model for the library.")
            return
        self.register_mlx_model(run_id, str(fused), config.output_name, base)

    def register_mlx_model(self, run_id: str, path: str, name: str, base: str) -> str | None:
        try:
            from noelle.app.services.model_registry import ModelRecord

            folder = Path(path)
            size = sum(item.stat().st_size for item in folder.rglob("*") if item.is_file()) if folder.exists() else 0
            repo_id = f"trained/{name}-mlx"
            self.registry.upsert_model(ModelRecord(
                repo_id=repo_id, pipeline_tag="text-generation", local_path=str(folder), source="local",
                base_model=base or None, size_bytes=size, engine="mlx", library_name="mlx",
                metadata={"training_run": run_id, "mode": "lora", "backend": "mlx", "base_model": base,
                          "merged": True}))
            return repo_id
        except Exception:  # noqa: BLE001 - the fused model stays on disk even if registration fails
            log.exception("Could not register the fused MLX model for %s", run_id)
            self._append_log(run_id, "ERROR: the fused MLX model could not be registered in the library.")
            return None

    def _on_finished(self, run_id: str, exit_code: int) -> None:
        process = self._processes.pop(run_id, None)
        self._buffers.pop(run_id, None)
        if process is not None and _alive(process):
            process.deleteLater()
        run = self.store.get(run_id)
        terminal = ("completed", "failed", "oom", "stopped")
        if run is not None and run.get("status") not in terminal:
            stopping = run.get("status") == "stopping"
            status = "stopped" if stopping or exit_code == 0 else "failed"
            self.store.update(run_id, status=status, finished_at=time.time(),
                              error=run.get("error") or (None if status == "stopped" else "Training worker exited."))
            self.job_finished.emit(run_id, status == "completed")
        self.job_updated.emit(run_id)

    def _on_process_error(self, run_id: str, error: QProcess.ProcessError) -> None:
        if error != QProcess.ProcessError.FailedToStart:
            return
        process = self._processes.pop(run_id, None)
        if process is not None and _alive(process):
            process.deleteLater()
        message = "The training worker could not start. Check the training environment settings."
        self.store.update(run_id, status="failed", error=message, finished_at=time.time())
        self._append_log(run_id, "ERROR: " + message)
        self.job_finished.emit(run_id, False)
        self.job_updated.emit(run_id)

    def _append_log(self, run_id: str, line: str) -> None:
        # Worker output can echo tokens or keys (an HF error, an environment dump): mask them
        # before they reach the file or the UI.
        line = redact_secrets(line)
        path = self.store.log_path(run_id)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            _rotate_log(path)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line.rstrip() + "\n")
        except OSError:
            pass
        self.log_line.emit(run_id, line)


class AutotuneSession(QObject):
    """Runs auto-tune trials one at a time through the TrainingManager (single active run rule).

    The session only ranks trials. The full run starts through ``launch_best(confirmed=True)``,
    which the page calls after the user confirmed the winning configuration in a dialog.
    """

    trial_started = Signal(int)
    trial_finished = Signal(int)
    finished = Signal(bool)  # True when every trial ran; False when cancelled or aborted
    failed = Signal(str)

    def __init__(self, manager: Any, base: TrainingConfig, spec: AutotuneSpec,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.manager = manager
        self.base = base
        self.spec = spec
        self.trials: list[Trial] = build_trials(base, spec)
        self._current: Trial | None = None
        self._cancelled = False
        self._running = False
        self._waiting = False
        manager.job_finished.connect(self._on_job_finished)
        manager.job_updated.connect(self._on_job_updated)

    @property
    def running(self) -> bool:
        return self._running

    @property
    def current(self) -> Trial | None:
        return self._current

    def start(self) -> None:
        if self.manager.has_active_run():
            raise AutotuneError(["Another training run is active. Stop it before auto-tune starts."])
        self._running = True
        self._cancelled = False
        self._next()

    def cancel(self) -> None:
        self._cancelled = True
        for trial in self.trials:
            if trial.status == "pending":
                trial.status = "cancelled"
        current = self._current
        if current is not None and current.run_id and self.manager.is_active(current.run_id):
            self.manager.stop(current.run_id)  # graceful: the trial stops at the next step
        elif not self._waiting:
            self._finish(False)

    def ranking(self) -> list[Trial]:
        return rank_trials(self.trials)

    def best(self) -> Trial | None:
        return best_trial(self.trials)

    def winning_config(self) -> TrainingConfig | None:
        best = self.best()
        return winning_config(self.base, best) if best is not None else None

    def launch_best(self, *, confirmed: bool) -> str:
        """Start the full run with the winning configuration; refuses without confirmation."""
        if not confirmed:
            raise AutotuneError(["Confirm the winning configuration before starting the full run."])
        if self._running:
            raise AutotuneError(["Auto-tune is still running."])
        config = self.winning_config()
        if config is None:
            raise AutotuneError(["No trial finished with a usable loss; nothing to launch."])
        return self.manager.start(config)

    def dispose(self) -> None:
        for signal, slot in ((self.manager.job_finished, self._on_job_finished),
                             (self.manager.job_updated, self._on_job_updated)):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    # -------------------------------------------------------------- internal
    def _next(self) -> None:
        if self._cancelled:
            self._finish(False)
            return
        trial = next((item for item in self.trials if item.status == "pending"), None)
        if trial is None:
            self._finish(True)
            return
        try:
            run_id = self.manager.start(trial.config)
        except Exception as exc:  # noqa: BLE001 - e.g. another run was started meanwhile
            trial.status = "failed"
            trial.error = str(exc)
            self.failed.emit(str(exc))
            self._finish(False)
            return
        trial.run_id = run_id
        trial.status = "running"
        self._current = trial
        self.trial_started.emit(trial.index)

    def _on_job_finished(self, run_id: str, _ok: bool) -> None:
        trial = self._current
        if trial is None or trial.run_id != run_id:
            return
        apply_outcome(trial, outcome_from_run(self.manager.get(run_id)))
        self._current = None
        self.trial_finished.emit(trial.index)
        self._maybe_next()

    def _on_job_updated(self, _run_id: str) -> None:
        if self._waiting:
            self._maybe_next()

    def _maybe_next(self) -> None:
        # The finished trial's process may still be exiting; the next trial waits for it.
        if self.manager.has_active_run():
            self._waiting = True
            return
        self._waiting = False
        self._next()

    def _finish(self, complete: bool) -> None:
        if not self._running:
            return
        self._running = False
        self._waiting = False
        self.finished.emit(complete)