"""Background model downloads, one ``noelle download`` child process per repository.

Pause and cancel terminate the child (files finished so far stay in the cache;
the hub writes each file to a temporary name and renames it atomically, so no
truncated shard is ever left in place). Resume restarts the child, which skips
completed files. Progress arrives as JSON lines on the child's stdout.

Before a child starts, and again when it reports its exact plan, the remaining bytes of
every running download plus this one are compared with the free space of the target
volume (keeping a margin); a download that cannot fit is refused with ``DISK_FULL``
instead of filling the disk. Unfinished downloads are written to
``<NOELLE_HOME>/runtime/downloads.json`` and come back as *paused* after a restart: no
network transfer starts without the user pressing Resume.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from noelle import paths
from noelle.config import Settings
from noelle.runtime.client import PACKAGE_PARENT, worker_command
from noelle.runtime.downloader import RepoFile, select_files
from noelle.storage import atomic

from noelle.app.i18n import tr
from noelle.app.services import hf_client
from noelle.app.services.model_registry import ModelRecord, ModelRegistry

MAX_CONCURRENT = 2
TERMINATE_GRACE_MS = 3000
DISK_MARGIN_BYTES = 1_000_000_000  # always leave this much free (or DISK_MARGIN_RATIO of the volume, if larger)
DISK_MARGIN_RATIO = 0.02
DISK_MARGIN_MAX_BYTES = 5_000_000_000  # 2% of a 2 TB disk would be 40 GB: never ask for more than this
QUEUE_FILE = "downloads.json"
QUEUE_VERSION = 1
_PERSISTED_STATUSES = ("queued", "planning", "downloading", "paused", "error")
_NOT_RESUMABLE = ("GATED", "NOT_FOUND")  # retrying cannot fix these: not worth restoring
_SUMMARY_FIELDS = ("pipeline_tag", "library_name", "architecture", "param_count", "license", "tags", "is_adapter",
                   "base_models", "weight_bytes")
log = logging.getLogger("noelle.downloads")


def queue_path() -> Path:
    """Unfinished downloads, restored as paused when Noelle starts again."""
    return paths.runtime_dir() / QUEUE_FILE


def _format_gb(value: int) -> str:
    return f"{value / 1e9:.2f} GB"


def _disk_usage(target: Path) -> tuple[int, int] | None:
    """(free, total) bytes of the volume holding ``target`` (its nearest existing parent)."""
    probe = target
    while not probe.exists():
        if probe.parent == probe:
            return None
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
    except OSError:
        return None
    return int(usage.free), int(usage.total)


def _summary_fields(summary: Any) -> dict[str, Any] | None:
    """What :meth:`DownloadManager._register` needs from a Hub summary, as plain JSON."""
    if summary is None:
        return None
    data: dict[str, Any] = {}
    for name in _SUMMARY_FIELDS:
        try:
            value = getattr(summary, name, None)
        except Exception:  # noqa: BLE001 - a property of an unusual summary must not stop persistence
            value = None
        if name in ("tags", "base_models"):
            value = [str(item) for item in (value or [])][:40]
        elif isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
            pass
        else:
            value = str(value)
        data[name] = value
    return data


def _text(value: Any, limit: int = 2000) -> str | None:
    """Coerce a JSON scalar to bounded text (never a list/dict repr)."""
    if isinstance(value, str):
        return value[:limit]
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _file_name(value: Any) -> str | None:
    """Repository paths come from the child as strings; anything else is malformed."""
    return value if isinstance(value, str) and value else None


def _positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number >= 0 else None


def _unsafe_repo_file(name: str) -> bool:
    """A repository file name that could leave its folder (absolute, drive, backslash or ``..``), on any OS."""
    return (not name or name.startswith(("/", "\\")) or "\\" in name or ":" in name
            or ".." in PurePosixPath(name).parts)


def _device(path: Path) -> int | None:
    """The volume a path is on (its nearest existing folder), to add up only downloads that share it."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return os.stat(probe).st_dev
    except OSError:
        return None


def _restored_target(repo_id: str, item: dict[str, Any]) -> tuple[str, str | None, str | None] | None:
    """(source, remote, local_dir) of a saved queue entry; entries without a source are Hub downloads."""
    source = item.get("source") or "hf"
    if source not in SOURCES:
        return None
    if source == "hf":
        return "hf", None, None
    remote = _text(item.get("remote"), 400)
    local_dir = _text(item.get("local_dir"), 4000)
    if not remote or not local_dir or not Path(local_dir).is_absolute():
        return None
    if source == "ollama":
        from noelle.runtime import ollama_pull

        try:
            ref = ollama_pull.parse_reference(remote)
        except ValueError:
            return None
        if repo_id != ollama_job_key(ref.display):
            return None
        return "ollama", ref.display, local_dir
    if remote.count("/") != 1 or ".." in remote or not repo_id.startswith(f"lmstudio:{remote}/"):
        return None
    return "lmstudio", remote, local_dir


def _parse_files(value: Any) -> dict[str, FileProgress]:
    files: dict[str, FileProgress] = {}
    if not isinstance(value, list):
        return files
    for item in value:
        if not isinstance(item, dict):
            continue
        name = _file_name(item.get("name"))
        if not name:
            continue
        size = _positive_int(item.get("size"))
        cached = item.get("cached") is True
        files[name] = FileProgress(name, size, cached=cached, done=cached, downloaded=(size or 0) if cached else 0)
    return files


@dataclass
class FileProgress:
    name: str
    size: int | None
    downloaded: int = 0
    done: bool = False
    cached: bool = False
    verified: bool | None = None


SOURCES = ("hf", "lmstudio", "ollama")


def lmstudio_job_key(repo_id: str, primary_file: str) -> str:
    """Queue key of an LM Studio download: one per chosen file, apart from the same repo's Hub download."""
    return f"lmstudio:{repo_id}/{primary_file}"


def ollama_job_key(reference: str) -> str:
    return f"ollama:{reference}"


@dataclass
class DownloadJob:
    repo_id: str  # the queue key: a Hub repo id, or lmstudio:<repo>/<file> / ollama:<name:tag>
    status: str = "queued"  # queued | planning | downloading | paused | done | error | cancelled
    source: str = "hf"  # hf (the Hugging Face cache) | lmstudio (LM Studio's folder) | ollama (Ollama's folder)
    remote: str | None = None  # what to fetch: the Hub repo (lmstudio) or the Ollama name (ollama)
    local_dir: str | None = None  # lmstudio: <root>/<publisher>/<repo>; ollama: Ollama's model folder
    revision: str | None = None
    include: list[str] | None = None
    exclude: list[str] | None = None
    files: dict[str, FileProgress] = field(default_factory=dict)
    total_bytes: int = 0
    download_bytes: int = 0
    speed_bps: float = 0.0
    error: str | None = None
    error_code: str | None = None
    error_url: str | None = None
    path: str | None = None
    commit: str | None = None
    retries: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    summary: Any = None  # hf_client.ModelSummary used to enrich the registry entry
    log: list[str] = field(default_factory=list)
    estimate_bytes: int = 0  # bytes still to fetch before the child reports its plan (0 = unknown)
    _last_bytes: int = 0
    _last_time: float = 0.0
    _finished_notified: bool = False

    @property
    def display_name(self) -> str:
        """What people see: the model, plus the app it is downloaded for."""
        if self.source == "ollama":
            return f"{self.remote or self.repo_id} (Ollama)"
        if self.source == "lmstudio":
            primary = (self.include or [""])[0]
            return f"{self.remote or self.repo_id} · {primary} (LM Studio)" if primary else \
                f"{self.remote or self.repo_id} (LM Studio)"
        return self.repo_id

    @property
    def fetch_id(self) -> str:
        """What the child process downloads."""
        return self.remote or self.repo_id

    @property
    def downloaded_bytes(self) -> int:
        return sum(f.downloaded if not f.done else (f.size or f.downloaded) for f in self.files.values()
                   if not f.cached)

    @property
    def fraction(self) -> float:
        if self.status == "done":
            return 1.0
        if not self.download_bytes:
            return 0.0
        return min(self.downloaded_bytes / self.download_bytes, 1.0)

    @property
    def eta_s(self) -> float | None:
        if self.speed_bps <= 0 or not self.download_bytes:
            return None
        return max(self.download_bytes - self.downloaded_bytes, 0) / self.speed_bps

    @property
    def active(self) -> bool:
        return self.status in ("queued", "planning", "downloading")


class DownloadManager(QObject):
    job_added = Signal(str)
    job_updated = Signal(str)
    job_finished = Signal(str, bool)

    def __init__(self, settings: Settings, registry: ModelRegistry, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.registry = registry
        self.jobs: dict[str, DownloadJob] = {}
        self._processes: dict[str, QProcess] = {}
        self._process_jobs: dict[str, DownloadJob] = {}
        self._buffers: dict[str, str] = {}
        self._intentional_stop: set[str] = set()
        self._persisted_key: Any = None
        self._restore()
        self._sweep_ollama_partials()
        for signal in (self.job_added, self.job_updated, self.job_finished):
            signal.connect(self._persist)

    # ----------------------------------------------------------------- API
    def job(self, repo_id: str) -> DownloadJob | None:
        return self.jobs.get(repo_id)

    def active_repos(self) -> set[str]:
        return {r for r, j in self.jobs.items() if j.active}

    def start(self, repo_id: str, *, summary: Any = None, include: list[str] | None = None,
              exclude: list[str] | None = None, revision: str | None = None, source: str = "hf",
              remote: str | None = None, local_dir: str | None = None, estimate_bytes: int = 0) -> DownloadJob:
        if source not in SOURCES:
            raise ValueError(f"unknown download source {source!r}")
        existing = self.jobs.get(repo_id)
        if existing is not None and existing.active:
            log.debug("download for %s is already active (%s)", repo_id, existing.status)
            return existing
        log.info("queued download of %s (source %s, revision %s)", remote or repo_id, source, revision or "main")
        job = DownloadJob(repo_id=repo_id, revision=revision, include=include, exclude=exclude,
                          summary=summary or (existing.summary if existing else None), source=source,
                          remote=remote, local_dir=local_dir, estimate_bytes=max(int(estimate_bytes or 0), 0))
        if existing is not None and include == existing.include and exclude == existing.exclude:
            job.estimate_bytes = self._remaining_bytes(existing) or job.estimate_bytes
        self.jobs[repo_id] = job
        self.job_added.emit(repo_id)
        self._pump()
        return job

    def pause(self, repo_id: str) -> None:
        log.info("pausing download of %s", repo_id)
        self._terminate(repo_id, "paused")

    def resume(self, repo_id: str) -> None:
        job = self.jobs.get(repo_id)
        if job is not None and job.error_code == "GATED":
            # Approval is granted on the Hub, not by retrying. UI offers "Open model page".
            log.info("refusing to resume gated download of %s; access was not approved", repo_id)
            return
        if job is not None and job.status in ("paused", "error", "cancelled"):
            log.info("resuming download of %s (was %s)", repo_id, job.status)
            self.start(repo_id, summary=job.summary, include=job.include, exclude=job.exclude, revision=job.revision,
                       source=job.source, remote=job.remote, local_dir=job.local_dir)

    def cancel(self, repo_id: str) -> None:
        log.info("cancelling download of %s", repo_id)
        job = self.jobs.get(repo_id)
        stoppable = job is not None and job.status not in ("done", "error", "cancelled")
        self._terminate(repo_id, "cancelled")
        if job is not None and stoppable and repo_id not in self._processes:
            self._discard_staged(job)  # nothing running: drop its partial files now

    def start_ollama(self, reference: str, *, estimate_bytes: int = 0) -> DownloadJob:
        """Download an Ollama model (``llama3.2:3b``, ``hf.co/user/repo:Q4_K_M``) into Ollama's folder.

        Raises ValueError for a name Noelle will not fetch."""
        from noelle.runtime import ollama_pull

        ref = ollama_pull.parse_reference(reference)
        root = self.ollama_dir()
        return self.start(ollama_job_key(ref.display), source="ollama", remote=ref.display, local_dir=str(root),
                          estimate_bytes=estimate_bytes)

    def start_lmstudio(self, repo_id: str, files: list[str], *, summary: Any = None) -> DownloadJob:
        """Download ``files`` of a Hub GGUF repository into LM Studio's folder (``<root>/<publisher>/<repo>``).

        ``files[0]`` is the model (its first part, for split files); the rest are its other parts and
        an optional vision projector."""
        if "/" not in repo_id or repo_id.count("/") != 1 or ".." in repo_id or repo_id.startswith("/"):
            raise ValueError(tr("download_manager.not_a_repo_id", "{repo} is not a Hugging Face repository id.",
                                repo=repr(repo_id)))
        names = [name for name in files if isinstance(name, str) and name.endswith(".gguf")]
        if not names or len(names) != len(files) or any(_unsafe_repo_file(name) for name in names):
            raise ValueError(tr("download_manager.choose_gguf_file", "Choose a .gguf file to download."))
        publisher, name = repo_id.split("/")
        folder = self.lmstudio_dir() / publisher / name
        sizes = {str(s.get("name")): s.get("size") for s in (getattr(summary, "siblings", None) or [])
                 if isinstance(s, dict)}
        estimate = sum(int(sizes.get(n) or 0) for n in names)
        return self.start(lmstudio_job_key(repo_id, names[0]), summary=summary, include=list(dict.fromkeys(names)),
                          source="lmstudio", remote=repo_id, local_dir=str(folder), estimate_bytes=estimate)

    def ollama_dir(self) -> Path:
        from noelle.app.services import external_models

        return external_models.ollama_root(self.settings.get("library.ollama_path") or None)

    def lmstudio_dir(self) -> Path:
        """LM Studio's model folder: the configured one, else the first that exists, else the default."""
        from noelle.app.services import external_models

        configured = self.settings.get("library.lmstudio_path")
        roots = external_models.lmstudio_roots(configured or None)
        if configured:
            return roots[0]
        return next((root for root in roots if root.is_dir()), roots[0])

    def _discard_staged(self, job: DownloadJob) -> None:
        """A cancelled Ollama download leaves no staged layers behind (Hub partials are pruned from Storage)."""
        if job.source != "ollama" or not job.remote or not job.local_dir:
            return
        from noelle.runtime import ollama_pull

        try:
            removed = ollama_pull.discard_partials(Path(job.local_dir), ollama_pull.parse_reference(job.remote))
        except (OSError, ValueError) as exc:
            log.warning("could not remove the partial files of %s: %s", job.display_name, exc)
            return
        if removed:
            log.info("removed %d partial file(s) of cancelled download %s", removed, job.display_name)

    def shutdown(self) -> None:
        # Downloads are resumable and every completed file is already in the cache, so a
        # hard stop is safe and keeps quitting fast (terminate was given a short chance).
        if self._processes:
            log.info("stopping %d download child process(es) for shutdown", len(self._processes))
        for repo_id in list(self._processes):
            self._terminate(repo_id, "paused", force=True)
        for process in list(self._processes.values()):
            try:
                if process.state() != QProcess.ProcessState.NotRunning:
                    process.waitForFinished(500)
            except RuntimeError:
                pass

    # ----------------------------------------------------------- internals
    def _terminate(self, repo_id: str, status: str, *, force: bool = False) -> None:
        """Signal the child without blocking the GUI thread; escalation happens on a timer."""
        job = self.jobs.get(repo_id)
        if job is None:
            return
        if job.status in ("done", "error", "cancelled"):
            # A late Pause/Cancel click must not rewrite a finished download or suppress its signal.
            return
        log.debug("terminating the download child for %s (target status %s, force=%s)", repo_id, status, force)
        process = self._processes.get(repo_id)
        running = False
        if process is not None:
            try:
                running = process.state() != QProcess.ProcessState.NotRunning
            except RuntimeError:  # already deleted by the QProcess own cleanup
                running = False
            if running:
                self._intentional_stop.add(repo_id)
                if force:
                    process.kill()
                else:
                    process.terminate()
                    QTimer.singleShot(TERMINATE_GRACE_MS, lambda p=process: self._kill_if_running(p))
        job.status = status
        job.speed_bps = 0.0
        job.finished_at = job.finished_at or time.time()
        self.job_updated.emit(repo_id)
        if process is None or not running:
            self._pump()

    @staticmethod
    def _kill_if_running(process: QProcess) -> None:
        try:
            if process.state() != QProcess.ProcessState.NotRunning:
                process.kill()
        except RuntimeError:
            pass  # the process finished and its wrapper was deleted before the timer fired

    def _pump(self) -> None:
        running = 0
        for process in self._processes.values():
            try:
                running += process.state() != QProcess.ProcessState.NotRunning
            except RuntimeError:  # the QProcess wrapper was deleted; it is not running any more
                continue
        for repo_id, job in list(self.jobs.items()):  # a refusal emits signals whose slots may add jobs
            if running >= MAX_CONCURRENT:
                break
            if job.status == "queued" and repo_id not in self._processes:
                if self._launch(job):
                    running += 1

    # ------------------------------------------------------- disk space
    def target_dir(self, job: DownloadJob) -> Path:
        """Where this job's bytes land: its ``local_dir`` folder, or the Hugging Face hub cache."""
        if job.local_dir:
            return Path(job.local_dir)
        if self.settings.get("storage.download_mode") == "local_dir":
            return paths.models_dir() / job.repo_id.replace("/", "__")
        hf_home = self.settings.get("storage.hf_home")
        return paths.hf_hub_cache(str(hf_home) if hf_home else None)

    def _remaining_bytes(self, job: DownloadJob) -> int:
        """Bytes this job still has to write (exact once planned, else an estimate; 0 = unknown)."""
        if job.status == "done":
            return 0
        if job.download_bytes:
            return max(job.download_bytes - job.downloaded_bytes, 0)
        if job.estimate_bytes:
            return job.estimate_bytes
        summary = job.summary
        siblings = getattr(summary, "siblings", None) or []
        try:
            files = [RepoFile(str(s["name"]), s.get("size"), None, None) for s in siblings
                     if isinstance(s, dict) and s.get("name")]
            total = sum(int(f.size or 0) for f in select_files(files, job.include, job.exclude))
        except (TypeError, ValueError, KeyError):
            total = 0
        if not total:
            weight = getattr(summary, "weight_bytes", None)
            total = int(weight) if isinstance(weight, int) and weight > 0 else 0
        if not total:
            return 0
        # Files already on disk are not fetched again (the child's plan is exact; this only avoids a
        # false refusal, e.g. downloading a model again after the registry was reset).
        return max(total - self._stored_bytes(job), 0)

    def _stored_bytes(self, job: DownloadJob) -> int:
        """Complete files of ``job.repo_id`` already in its destination (hub blobs or local folder)."""
        if job.source == "ollama":
            return 0  # layers are shared between models: the child's plan has the exact figure
        if job.source == "lmstudio":
            total = 0
            for name in job.include or []:
                try:
                    total += (Path(job.local_dir or "") / name).stat().st_size
                except OSError:
                    continue
            return total
        target = self.target_dir(job)
        if self.settings.get("storage.download_mode") != "local_dir":
            target = target / ("models--" + job.repo_id.replace("/", "--")) / "blobs"
        total = 0
        for root, dirs, names in os.walk(target):
            dirs[:] = [d for d in dirs if d != ".cache"]  # huggingface_hub's local_dir metadata
            for name in names:
                if name.endswith(".incomplete"):
                    continue
                try:
                    total += os.stat(os.path.join(root, name)).st_size
                except OSError:
                    continue
        return total

    def disk_problem(self, job: DownloadJob) -> str | None:
        """Why ``job`` cannot fit next to the running downloads (None when it fits or is unknown)."""
        needed = self._remaining_bytes(job)
        if needed <= 0:
            return None  # size unknown: the child checks its exact plan itself
        target = self.target_dir(job)
        device = _device(target)
        others = sum(self._remaining_bytes(other) for repo_id, other in self.jobs.items()
                     if other is not job and other.active and repo_id in self._processes
                     and _device(self.target_dir(other)) == device)
        usage = _disk_usage(target)
        if usage is None:
            return None
        free, total = usage
        margin = min(max(DISK_MARGIN_BYTES, int(total * DISK_MARGIN_RATIO)), DISK_MARGIN_MAX_BYTES)
        if needed + others + margin <= free:
            return None
        if others:
            return tr("download_manager.disk_space_with_running",
                      "Not enough disk space to download {name}: it needs about {needed} plus {running} for downloads "
                      "already running, and Noelle keeps {margin} free, but only {free} is free on {target}. Free "
                      "some space, then press Resume.", name=job.display_name, needed=_format_gb(needed),
                      running=_format_gb(others), margin=_format_gb(margin), free=_format_gb(free), target=target)
        return tr("download_manager.disk_space",
                  "Not enough disk space to download {name}: it needs about {needed}, and Noelle keeps {margin} free, "
                  "but only {free} is free on {target}. Free some space, then press Resume.",
                  name=job.display_name, needed=_format_gb(needed), margin=_format_gb(margin), free=_format_gb(free),
                  target=target)

    def _refuse_disk_full(self, job: DownloadJob, message: str) -> None:
        if job.repo_id in self._processes:  # planned too big while running: stop the child first
            self._terminate(job.repo_id, "error")
        job.status = "error"
        job.error_code = "DISK_FULL"
        job.error = message
        job.error_url = None
        job.speed_bps = 0.0
        job.finished_at = time.time()
        log.warning("refused download of %s: %s", job.repo_id, message)
        self.job_updated.emit(job.repo_id)
        self._notify_finished(job.repo_id, job)

    # ------------------------------------------------------- persistence
    def _unfinished(self) -> list[DownloadJob]:
        return [job for job in self.jobs.values()
                if job.status in _PERSISTED_STATUSES and job.error_code not in _NOT_RESUMABLE]

    def _persist(self, *_args: Any) -> None:
        """Write the unfinished queue when a job is added, removed or changes status (never per progress line)."""
        jobs = self._unfinished()
        key = [(j.repo_id, j.revision, j.include, j.exclude, j.status, j.error_code) for j in jobs]
        if key == self._persisted_key:
            return
        entries = [{"repo_id": j.repo_id, "revision": j.revision, "include": j.include, "exclude": j.exclude,
                    "source": j.source, "remote": j.remote, "local_dir": j.local_dir,
                    "status": j.status, "error_code": j.error_code,
                    "remaining_bytes": self._remaining_bytes(j) or None, "summary": _summary_fields(j.summary)}
                   for j in jobs]
        try:
            atomic.atomic_write_json(queue_path(), {"version": QUEUE_VERSION, "saved_at": time.time(),
                                                    "jobs": entries})
            self._persisted_key = key
        except (OSError, TypeError, ValueError) as exc:
            log.warning("could not save the download queue: %s", exc)

    def _restore(self) -> None:
        """Bring back unfinished downloads from the last session as paused (never auto-started)."""
        path = queue_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.warning("ignoring an unreadable download queue %s: %s", path, exc)
            return
        items = data.get("jobs") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return
        restored = []
        for item in items:
            if not isinstance(item, dict):
                continue
            repo_id = _text(item.get("repo_id"), 300)
            if not repo_id or repo_id in self.jobs:
                continue
            patterns = {key: [str(p) for p in item[key] if isinstance(p, str)] if isinstance(item.get(key), list)
                        else None for key in ("include", "exclude")}
            target = _restored_target(repo_id, item)
            if target is None:
                log.warning("ignoring a saved download with an invalid source or folder: %s", repo_id)
                continue
            summary = item.get("summary")
            job = DownloadJob(repo_id=repo_id, status="paused", revision=_text(item.get("revision"), 200),
                              source=target[0], remote=target[1], local_dir=target[2],
                              include=patterns["include"], exclude=patterns["exclude"],
                              summary=SimpleNamespace(**{k: summary.get(k) for k in _SUMMARY_FIELDS})
                              if isinstance(summary, dict) else None)
            job.estimate_bytes = _positive_int(item.get("remaining_bytes")) or 0
            job.log.append(tr("download_manager.unfinished_resume",
                              "Unfinished when Noelle last closed. Press Resume to continue."))
            self.jobs[repo_id] = job
            restored.append(repo_id)
        if restored:
            log.info("restored %d unfinished download(s) as paused: %s", len(restored), ", ".join(restored[:10]))
            # Pages connect after the manager is built: announce the jobs once the event loop runs.
            QTimer.singleShot(0, self, lambda: self._announce(restored))
        self._persisted_key = [(j.repo_id, j.revision, j.include, j.exclude, "paused", None)
                               for j in self.jobs.values()]

    def _sweep_ollama_partials(self) -> None:
        """Remove staged Ollama layers that no queued download will resume (left by a crash or an old queue)."""
        from noelle.runtime import ollama_pull

        keep: dict[str, set[str]] = {}
        for job in self.jobs.values():
            if job.source == "ollama" and job.remote and job.local_dir:
                try:
                    keep.setdefault(job.local_dir, set()).add(ollama_pull.parse_reference(job.remote).job_tag)
                except ValueError:
                    continue
        roots = set(keep) | {str(self.ollama_dir())}
        for root in roots:
            try:
                removed = ollama_pull.sweep_orphans(Path(root), keep.get(root, set()))
            except OSError as exc:
                log.debug("could not sweep Ollama partial files in %s: %s", root, exc)
                continue
            if removed:
                log.info("removed %d abandoned Ollama partial file(s) in %s", removed, root)

    def _announce(self, repo_ids: list[str]) -> None:
        for repo_id in repo_ids:
            if self.jobs.get(repo_id) is not None:
                self.job_added.emit(repo_id)

    # ----------------------------------------------------------- launch
    def _launch(self, job: DownloadJob) -> bool:
        problem = self.disk_problem(job)
        if problem:
            self._refuse_disk_full(job, problem)
            return False
        command = worker_command(None)
        args = command[1:] + self._child_args(job)
        env = QProcessEnvironment.systemEnvironment()
        token = hf_client.get_token() if job.source != "ollama" else None
        env.remove("HF_TOKEN")  # only the Hub child gets a token, and only from Noelle's own store
        if token:
            env.insert("HF_TOKEN", token)  # environment only, never argv
        hf_home = self.settings.get("storage.hf_home")
        if hf_home:
            env.insert("HF_HOME", str(hf_home))
            env.remove("HF_HUB_CACHE")
        env.insert("HF_HUB_DISABLE_TELEMETRY", "1")
        env.insert("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        env.insert("PYTHONUNBUFFERED", "1")
        existing = env.value("PYTHONPATH")
        env.insert("PYTHONPATH", PACKAGE_PARENT + (os.pathsep + existing if existing else ""))
        process = QProcess(self)
        process.setProcessEnvironment(env)
        process.setProgram(command[0])
        process.setArguments(args)
        repo_id = job.repo_id
        process.readyReadStandardOutput.connect(lambda r=repo_id: self._on_stdout(r))
        process.readyReadStandardError.connect(lambda r=repo_id: self._on_stderr(r))
        process.finished.connect(lambda code, status, r=repo_id: self._on_finished(r, code))
        error_signal = getattr(process, "errorOccurred", None)  # absent on test doubles
        if error_signal is not None:
            error_signal.connect(lambda error, r=repo_id: self._on_process_error(r, error))
        self._processes[repo_id] = process
        self._process_jobs[repo_id] = job  # identifies this child's output even if the job was replaced
        self._buffers[repo_id] = ""
        job.status = "planning"
        job.error = None
        job.error_code = None
        job.error_url = None
        job.started_at = time.time()
        job._last_time = time.monotonic()
        job._last_bytes = 0
        log.info("starting download child for %s (source=%s, mode=%s, authenticated=%s)",
                 repo_id, job.source, self.settings.get("storage.download_mode"), bool(token))
        self.job_updated.emit(repo_id)
        process.start()
        return True

    def _child_args(self, job: DownloadJob) -> list[str]:
        retries = ["--retries", str(self.settings.get("storage.download_retries", 5))]
        if job.source == "ollama":
            return ["download", job.fetch_id, "--source", "ollama", "--models-dir", str(job.local_dir), *retries]
        args = ["download", job.fetch_id,
                "--max-workers", str(self.settings.get("storage.max_download_workers", 8)), *retries]
        if job.revision:
            args += ["--revision", job.revision]
        if job.source == "lmstudio":
            args += ["--local-dir", str(job.local_dir)]
        elif self.settings.get("storage.download_mode") == "local_dir":
            args += ["--local-dir", str(paths.models_dir() / job.repo_id.replace("/", "__"))]
        for pattern in job.include or []:
            args += ["--include", pattern]
        for pattern in job.exclude or []:
            args += ["--exclude", pattern]
        if not self.settings.get("storage.verify_checksums", True):
            args.append("--no-verify")
        return args

    def _job_for_process(self, repo_id: str) -> DownloadJob | None:
        """The job that owns the running child, or None when the child belongs to a replaced job."""
        owner = self._process_jobs.get(repo_id)
        current = self.jobs.get(repo_id)
        if owner is None:  # tests and any legacy caller seed only _processes
            return current
        return owner if current is owner else None

    def _on_stderr(self, repo_id: str) -> None:
        process = self._processes.get(repo_id)
        if process is None:
            return
        text = bytes(process.readAllStandardError()).decode("utf-8", errors="replace")
        job = self._job_for_process(repo_id)
        if job is None:
            return
        for line in text.splitlines()[-20:]:
            if line.strip():
                job.log.append(line.strip())
        del job.log[:-50]

    def _on_stdout(self, repo_id: str) -> None:
        process = self._processes.get(repo_id)
        if process is None:
            return
        buffer = self._buffers.get(repo_id, "") + bytes(process.readAllStandardOutput()).decode("utf-8", "replace")
        lines = buffer.split("\n")
        self._buffers[repo_id] = lines.pop()
        job = self._job_for_process(repo_id)
        if job is None:
            return
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                self._apply(repo_id, event)
        self.job_updated.emit(repo_id)

    def _apply(self, repo_id: str, event: dict[str, Any]) -> None:
        """Apply one progress line. The child is external input: never trust its shape."""
        job = self.jobs.get(repo_id)
        if job is None or not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind not in ("plan", "progress", "file_done", "verify", "retry", "file_error", "done", "error"):
            return
        if kind not in ("done", "error") and job.status in ("paused", "cancelled", "error"):
            return  # late output from a child that is being stopped must not resurrect the job
        if job.status == "error" and job.error_code == "DISK_FULL":
            return  # refused for disk space: the child's last words must not replace that reason
        try:
            if kind == "plan":
                job.commit = _text(event.get("commit")) or job.commit
                job.total_bytes = _positive_int(event.get("total_bytes")) or 0
                job.download_bytes = _positive_int(event.get("download_bytes")) or 0
                job.files = _parse_files(event.get("files"))
                job.status = "downloading"
                log.info("download plan for %s: %d file(s), %d bytes to download",
                         repo_id, len(job.files), job.download_bytes)
                problem = self.disk_problem(job)  # exact size now, next to the other running downloads
                if problem:
                    self._refuse_disk_full(job, problem)
            elif kind == "progress":
                entry = job.files.get(_file_name(event.get("file")) or "")
                if entry is not None:
                    downloaded = _positive_int(event.get("downloaded"))
                    if downloaded is not None:
                        entry.downloaded = downloaded
                    total = _positive_int(event.get("total"))
                    if total and not entry.size:
                        entry.size = total
                self._update_speed(job)
            elif kind == "file_done":
                entry = job.files.get(_file_name(event.get("file")) or "")
                if entry is not None:
                    entry.done = True
                    entry.downloaded = _positive_int(event.get("size")) or entry.size or entry.downloaded
                self._update_speed(job)
            elif kind == "verify":
                entry = job.files.get(_file_name(event.get("file")) or "")
                if entry is not None:
                    entry.verified = event.get("ok") if isinstance(event.get("ok"), bool) else None
            elif kind == "retry":
                job.retries += 1
                job.log.append(tr("download_manager.log_retry", "retry {attempt} for {file}: {error}",
                                  attempt=_text(event.get('attempt')), file=_text(event.get('file')),
                                  error=_text(event.get('error'))))
                log.warning("%s: retry %s for %s: %s", repo_id, _text(event.get("attempt")),
                            _text(event.get("file")), _text(event.get("error")))
            elif kind == "file_error":
                job.log.append(f"{_text(event.get('file'))}: {_text(event.get('message'))}")
                log.warning("%s: file failed: %s: %s", repo_id, _text(event.get("file")),
                            _text(event.get("message")))
            elif kind == "done":
                job.path = _text(event.get("path")) or job.path
                job.commit = _text(event.get("commit")) or job.commit
                job.status = "done"
                job.finished_at = time.time()
                log.info("download of %s completed (%d bytes, %d file(s))",
                         repo_id, job.total_bytes, len(job.files))
                self._register(job, event)
            else:  # error
                job.error = _text(event.get("message")) or tr("download_manager.download_failed",
                                                              "The download failed.")
                job.error_code = _text(event.get("code"))
                job.error_url = _text(event.get("url"))
                job.status = "error"
                job.finished_at = time.time()
                log.warning("download of %s failed (%s): %s", repo_id, job.error_code, job.error)
        except (OSError, ValueError, TypeError) as exc:
            # A malformed/unexpected line is a diagnostic, not a crash in a Qt slot.
            log.warning("Ignoring malformed download event for %s: %s", repo_id, exc)
            job.log.append(f"ignored malformed download update: {exc}")
        del job.log[:-50]

    def _on_process_error(self, repo_id: str, error: QProcess.ProcessError) -> None:
        """Surface a child that never started; ``finished`` is not emitted for FailedToStart."""
        if error != QProcess.ProcessError.FailedToStart or repo_id in self._intentional_stop:
            return
        job = self._job_for_process(repo_id)
        process = self._processes.pop(repo_id, None)
        self._process_jobs.pop(repo_id, None)
        detail = ""
        if process is not None:
            try:
                detail = process.errorString().strip()
            except RuntimeError:
                pass
            process.deleteLater()
        self._buffers.pop(repo_id, None)
        if job is None:
            return
        job.status = "error"
        job.error_code = "PROCESS_START"
        job.error = (tr("download_manager.helper_could_not_start",
                        "The download helper could not start. The installed Python runtime may be missing or "
                        "inaccessible. Reinstall Noelle or select a valid runtime Python in Settings.")
                     + (f" ({detail})" if detail else ""))
        job.finished_at = time.time()
        log.error("Download helper for %s failed to start: %s", repo_id, detail or "(no detail)")
        self.job_updated.emit(repo_id)
        self._notify_finished(repo_id, job)
        self._pump()

    def _notify_finished(self, repo_id: str, job: DownloadJob) -> None:
        if job._finished_notified:
            return
        job._finished_notified = True
        self.job_finished.emit(repo_id, job.status == "done")

    def _update_speed(self, job: DownloadJob) -> None:
        now = time.monotonic()
        elapsed = now - job._last_time
        if elapsed >= 0.5:
            current = job.downloaded_bytes
            instant = max(current - job._last_bytes, 0) / elapsed
            job.speed_bps = instant if job.speed_bps == 0 else 0.7 * job.speed_bps + 0.3 * instant
            job._last_bytes = current
            job._last_time = now

    def _register(self, job: DownloadJob, event: dict[str, Any]) -> None:
        if job.source in ("ollama", "lmstudio"):
            self._register_external(job)
            return
        summary = job.summary
        files = event.get("files")
        names = [name for name in files if isinstance(name, str)] if isinstance(files, list) else []
        record = ModelRecord(
            repo_id=job.repo_id,
            pipeline_tag=getattr(summary, "pipeline_tag", None),
            local_path=job.path,
            revision=job.revision or "main",
            commit_hash=job.commit,
            library_name=getattr(summary, "library_name", None),
            architecture=getattr(summary, "architecture", None),
            param_count=getattr(summary, "param_count", None),
            license=getattr(summary, "license", None),
            size_bytes=_positive_int(event.get("total_bytes")) or job.total_bytes or 0,
            metadata={"tags": list(getattr(summary, "tags", []) or [])[:40], "files": names[:200]},
        )
        gguf_files = [f for f in names if f.endswith(".gguf")]
        has_weights = any(f.endswith((".safetensors", ".bin")) for f in names)
        if gguf_files and not has_weights:
            record.gguf_file = gguf_files[0]
            record.precision = "gguf-q4_k_m" if "q4_k" in gguf_files[0].lower() else "auto"
        try:
            if getattr(summary, "is_adapter", False):
                from noelle.app.services.model_registry import AdapterRecord

                base = (getattr(summary, "base_models", None) or [None])[0]
                self.registry.add_adapter(AdapterRecord(job.repo_id, base, job.path, record.size_bytes))
            else:
                self.registry.upsert_model(record)
            log.info("registered %s in the library (%s, %d bytes)", job.repo_id, record.precision, record.size_bytes)
        except Exception:  # noqa: BLE001 - the files are downloaded; a registry failure must be reported, not crash
            log.exception("The download of %s finished but could not be added to the library", job.repo_id)
            job.log.append(tr("download_manager.log_library_save_failed",
                              "Download finished, but saving it to the library failed. Run 'Rescan' in Storage."))
            job.error = tr("download_manager.library_save_failed",
                           "Downloaded, but could not be saved to the library. Run Rescan in Storage.")
            job.error_code = "REGISTRY_WRITE"
            job.status = "error"

    def _register_external(self, job: DownloadJob) -> None:
        """Add a model downloaded for Ollama or LM Studio exactly as "Find Ollama / LM Studio models" would."""
        from noelle.app.services import external_models

        try:
            if job.source == "ollama":
                from noelle.runtime import ollama_pull

                wanted = ollama_pull.parse_reference(job.fetch_id).scan_name
                found = [m for m in external_models.scan_ollama(job.local_dir) if m.name == wanted]
            else:
                folder = Path(job.local_dir or "")
                primary = (job.include or [""])[0]
                found = [m for m in external_models.scan_lmstudio(folder.parent.parent)
                         if Path(m.path) / (m.gguf_file or "") == folder / primary]  # quants may be in subfolders
            added = external_models.register_external_models(self.registry, found)
        except Exception:  # noqa: BLE001 - the files are downloaded; a registry failure must be reported, not crash
            log.exception("The download of %s finished but could not be added to the library", job.display_name)
            added = []
        if added:
            job.path = job.path or job.local_dir
            log.info("registered %s in the library as %s", job.display_name, ", ".join(added))
            return
        job.log.append(tr("download_manager.log_not_added_external",
                          "Download finished, but it was not added to the library. "
                          "Use Storage › Maintenance › Find Ollama / LM Studio models."))
        job.error = tr("download_manager.not_added_external",
                       "Downloaded, but it could not be added to the library. Use Find Ollama / LM Studio models in "
                       "Storage.")
        job.error_code = "REGISTRY_WRITE"
        job.status = "error"

    def _on_finished(self, repo_id: str, exit_code: int) -> None:
        current = self.jobs.get(repo_id)
        owner = self._process_jobs.get(repo_id)
        job = owner if owner is not None else current
        if job is not current:  # a newer job replaced this child: its output must not touch the new one
            job = None
        process = self._processes.pop(repo_id, None)
        self._buffers.pop(repo_id, None)
        if process is not None:
            if job is not None:
                self._on_stdout_tail(repo_id, process)
            process.deleteLater()
        self._process_jobs.pop(repo_id, None)
        intentional = repo_id in self._intentional_stop
        self._intentional_stop.discard(repo_id)
        if job is not None and intentional and job.status == "cancelled":
            self._discard_staged(job)  # the child has exited: its files are no longer open
        if job is not None and not intentional and job.status not in ("done", "error"):
            job.status = "error" if exit_code != 0 else "done"
            job.finished_at = job.finished_at or time.time()
            if exit_code != 0 and not job.error:
                job.error = tr("download_manager.process_stopped_last_output",
                               "The download process stopped unexpectedly. Last output: {output}",
                               output=job.log[-1]) if job.log else tr("download_manager.process_stopped",
                                                                      "The download process stopped unexpectedly.")
                job.error_code = "PROCESS_EXIT"
        if job is not None:
            job.speed_bps = 0.0
            log.info("download child for %s exited (code %d), job status %s", repo_id, exit_code, job.status)
            self.job_updated.emit(repo_id)
            if not intentional:
                self._notify_finished(repo_id, job)
        self._pump()

    def _on_stdout_tail(self, repo_id: str, process: QProcess) -> None:
        remaining = self._buffers.pop(repo_id, "") + bytes(process.readAllStandardOutput()).decode("utf-8", "replace")
        for line in remaining.splitlines():
            try:
                self._apply(repo_id, json.loads(line))
            except ValueError:
                continue
