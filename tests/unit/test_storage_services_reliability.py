"""Storage reliability of services (work package S): downloads, training, components."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from noelle.app.services import download_manager as dm
from noelle.app.services.download_manager import DownloadJob, DownloadManager
from noelle.app.services.model_registry import ModelRegistry
from noelle.config.settings import Settings

GB = 1_000_000_000


@pytest.fixture(autouse=True)
def isolated_hf_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The download manager inspects the hub cache: never let it see (or a test write) the real one."""
    cache = tmp_path / "hf-cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.delenv("HF_HOME", raising=False)
    return cache


@pytest.fixture()
def manager(qapp: Any, tmp_path: Path) -> DownloadManager:
    return DownloadManager(Settings(tmp_path / "s.json"), ModelRegistry(tmp_path / "r.db"))


class _FakeProcess:
    def __init__(self) -> None:
        self.terminated = False

    def state(self) -> Any:
        from PySide6.QtCore import QProcess

        return QProcess.ProcessState.NotRunning if self.terminated else QProcess.ProcessState.Running

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True


# ============================================================ disk reservation
def test_download_refused_when_it_cannot_fit(manager: DownloadManager, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (6 * GB, 100 * GB))
    launched: list[str] = []
    monkeypatch.setattr(dm, "worker_command", lambda *_a: launched.append("x") or ["python"])
    finished: list[tuple[str, bool]] = []
    manager.job_finished.connect(lambda repo, ok: finished.append((repo, ok)))
    job = manager.start("org/huge", summary=SimpleNamespace(weight_bytes=5 * GB, siblings=[]))
    assert job.status == "error" and job.error_code == "DISK_FULL"
    assert "Not enough disk space" in (job.error or "") and "Resume" in (job.error or "")
    assert finished == [("org/huge", False)] and not launched and "org/huge" not in manager._processes


def test_reservation_counts_running_downloads(manager: DownloadManager, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (int(9.5 * GB), 100 * GB))
    running = DownloadJob(repo_id="org/running", status="downloading", download_bytes=6 * GB)
    manager.jobs["org/running"] = running
    manager._processes["org/running"] = _FakeProcess()  # type: ignore[assignment]
    newcomer = DownloadJob(repo_id="org/new", status="queued",
                           summary=SimpleNamespace(siblings=[{"name": "model.safetensors", "size": 2 * GB}]))
    manager.jobs["org/new"] = newcomer
    problem = manager.disk_problem(newcomer)  # 6 + 2 + max(1 GB, 2 GB margin) > 9.5
    assert problem and "already running" in problem
    running.files = {"model.safetensors": dm.FileProgress("model.safetensors", 6 * GB, downloaded=4 * GB)}
    assert manager.disk_problem(newcomer) is None  # only 2 GB of the running job remain


def test_plan_that_does_not_fit_stops_the_child(manager: DownloadManager, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (3 * GB, 50 * GB))
    job = DownloadJob(repo_id="org/m", status="planning")
    manager.jobs["org/m"] = job
    process = _FakeProcess()
    manager._processes["org/m"] = process  # type: ignore[assignment]
    manager._apply("org/m", {"type": "plan", "total_bytes": 5 * GB, "download_bytes": 5 * GB,
                             "files": [{"name": "model.safetensors", "size": 5 * GB, "cached": False}]})
    assert process.terminated and job.status == "error" and job.error_code == "DISK_FULL"
    manager._apply("org/m", {"type": "error", "code": "CANCELLED", "message": "Download cancelled."})
    assert job.error_code == "DISK_FULL"  # the child's last words do not replace the reason
    manager.resume("org/m")  # DISK_FULL is resumable once space was freed
    assert manager.jobs["org/m"] is not job


def test_margin_is_capped_on_large_disks(manager: DownloadManager, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (15 * GB, 2000 * GB))  # 2% would be 40 GB
    job = DownloadJob(repo_id="org/m", summary=SimpleNamespace(weight_bytes=3 * GB, siblings=[]))
    assert manager.disk_problem(job) is None
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (7 * GB, 2000 * GB))
    assert "keeps 5.00 GB free" in (manager.disk_problem(job) or "")


def test_files_already_cached_are_not_counted(manager: DownloadManager, monkeypatch: pytest.MonkeyPatch,
                                             tmp_path: Path) -> None:
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (3 * GB, 100 * GB))
    job = DownloadJob(repo_id="org/cached", summary=SimpleNamespace(weight_bytes=4_000_000, siblings=[]))
    assert manager._remaining_bytes(job) == 4_000_000
    blobs = manager.target_dir(job) / "models--org--cached" / "blobs"
    assert str(blobs).startswith(str(tmp_path))
    blobs.mkdir(parents=True)
    (blobs / "abc").write_bytes(b"x" * 3_000_000)
    (blobs / "def.incomplete").write_bytes(b"x" * 900_000)  # partial files still need fetching
    assert manager._remaining_bytes(job) == 1_000_000


def test_unknown_size_never_blocks(manager: DownloadManager, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (1, 2))
    assert manager.disk_problem(DownloadJob(repo_id="org/unknown")) is None


# ============================================================ queue persistence
def test_download_queue_is_restored_as_paused(qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (500 * GB, 1000 * GB))
    first = DownloadManager(Settings(tmp_path / "s.json"), ModelRegistry(tmp_path / "r.db"))
    monkeypatch.setattr(first, "_launch", lambda job: False)  # no child process in tests
    summary = SimpleNamespace(pipeline_tag="text-generation", library_name="transformers", architecture="Llama",
                              param_count=135_000_000, license="apache-2.0", tags=["a"], is_adapter=False,
                              base_models=[], weight_bytes=3 * GB)
    first.start("org/paused", summary=summary, include=["*.safetensors"], revision="v1")
    first.start("org/done", summary=summary)
    first.jobs["org/done"].status = "done"
    first.job_updated.emit("org/done")
    first.start("org/gated")
    first.jobs["org/gated"].status, first.jobs["org/gated"].error_code = "error", "GATED"
    first.job_updated.emit("org/gated")
    first.pause("org/paused")
    saved = json.loads(dm.queue_path().read_text(encoding="utf-8"))
    assert [entry["repo_id"] for entry in saved["jobs"]] == ["org/paused"]
    assert "token" not in dm.queue_path().read_text(encoding="utf-8").lower()

    second = DownloadManager(Settings(tmp_path / "s.json"), ModelRegistry(tmp_path / "r.db"))
    restored = second.job("org/paused")
    assert restored is not None and restored.status == "paused" and not restored.active
    assert restored.include == ["*.safetensors"] and restored.revision == "v1"
    assert restored.summary.pipeline_tag == "text-generation" and restored.estimate_bytes == 3 * GB
    assert second.job("org/done") is None and second.job("org/gated") is None
    assert not second._processes  # nothing starts without the user
    announced: list[str] = []
    second.job_added.connect(announced.append)  # pages connect after the manager is built
    qapp.processEvents()
    assert announced == ["org/paused"]
    launched: list[DownloadJob] = []
    monkeypatch.setattr(second, "_launch", lambda job: launched.append(job) or True)
    second.resume("org/paused")
    assert launched and launched[0].include == ["*.safetensors"] and launched[0].estimate_bytes == 3 * GB


def test_unreadable_queue_is_ignored(qapp: Any, tmp_path: Path) -> None:
    dm.queue_path().parent.mkdir(parents=True, exist_ok=True)
    dm.queue_path().write_text("{not json", encoding="utf-8")
    manager = DownloadManager(Settings(tmp_path / "s.json"), ModelRegistry(tmp_path / "r.db"))
    assert manager.jobs == {}


# ================================================================== training
def test_training_disk_check() -> None:
    from noelle.training.config import HardwareInfo
    from noelle.training.hardware import disk_problem, disk_shortfall

    assert disk_shortfall(10 * GB, 10 * GB) is not None  # needs 11 GB with the 10% margin
    assert disk_shortfall(10 * GB, 11 * GB) is None
    assert disk_shortfall(10 * GB, 0) is None  # unknown free space never blocks
    plan = SimpleNamespace(disk_bytes=4 * GB)
    message = disk_problem(plan, HardwareInfo(disk_free_bytes=2 * GB))
    assert message and "Not enough disk space" in message and "4.4 GB" in message


def _training_config(tmp_path: Path, **changes: Any) -> Any:
    from noelle.training.config import DatasetConfig, LoRAConfig, ModelConfig, TrainingConfig, TrainingParams

    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"instruction": "Add 1 and 2", "output": "3"}) + "\n", encoding="utf-8")
    config = TrainingConfig(name="demo", output_name="demo-lora", mode="lora",
                            model=ModelConfig(id="org/tiny", local_path=str(tmp_path / "model")),
                            dataset=DatasetConfig(path=str(data)), lora=LoRAConfig(), params=TrainingParams())
    for key, value in changes.items():
        setattr(config, key, value)
    return config


def test_resume_from_a_missing_checkpoint_fails_clearly(tmp_path: Path) -> None:
    from noelle.training.config import ConfigError
    from noelle.training.store import TrainingStore
    from noelle.training.trainer import run_training

    store = TrainingStore(tmp_path / "training.db")
    config = _training_config(tmp_path, resume_from=str(tmp_path / "checkpoints" / "checkpoint-50"))
    run_id = store.create(config)["id"]
    events: list[dict[str, Any]] = []
    with pytest.raises(ConfigError):
        run_training(config, run_id, store, events.append, None)
    assert events[-1]["type"] == "training.error" and events[-1]["code"] == "CHECKPOINT_MISSING"
    assert store.get(run_id)["status"] == "failed"
    store.close()


def test_manager_refuses_to_resume_from_a_deleted_checkpoint(qapp: Any, tmp_path: Path) -> None:
    from noelle.training.config import ConfigError
    from noelle.training.manager import TrainingManager
    from noelle.training.store import TrainingStore

    store = TrainingStore(tmp_path / "training.db")
    run_id = store.create(_training_config(tmp_path))["id"]
    store.add_checkpoint(run_id, tmp_path / "gone" / "checkpoint-10", step=10)
    settings = SimpleNamespace(get=lambda _key, default=None: default)
    manager = TrainingManager(settings, SimpleNamespace(), store=store)
    with pytest.raises(ConfigError, match="no longer exists"):
        manager.resume(run_id)
    store.close()


def test_training_log_is_redacted_and_rotated(qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.training import manager as manager_module
    from noelle.training.store import TrainingStore

    store = TrainingStore(tmp_path / "training.db")
    run_id = store.create(_training_config(tmp_path))["id"]
    settings = SimpleNamespace(get=lambda _key, default=None: default)
    training = manager_module.TrainingManager(settings, SimpleNamespace(), store=store)
    lines: list[str] = []
    training.log_line.connect(lambda _run, line: lines.append(line))
    secret = "hf_" + "a" * 34
    training._append_log(run_id, f"401 Unauthorized for token {secret}")
    log_path = store.log_path(run_id)
    assert secret not in log_path.read_text(encoding="utf-8") and secret not in lines[-1]
    monkeypatch.setattr(manager_module, "LOG_MAX_BYTES", 200)
    for index in range(20):
        training._append_log(run_id, f"step {index} " + "x" * 20)
    rotated = log_path.with_name(log_path.name + ".1")
    assert rotated.exists() and log_path.stat().st_size <= 200 + 40
    store.close()


def test_training_config_files_are_written_atomically(tmp_path: Path) -> None:
    from noelle.training.config import load_recipe, save_recipe
    from noelle.training.store import TrainingStore

    store = TrainingStore(tmp_path / "training.db")
    config = _training_config(tmp_path)
    run_id = store.create(config)["id"]
    assert json.loads(store.config_path(run_id).read_text(encoding="utf-8"))["name"] == "demo"
    recipe = save_recipe(config, tmp_path / "recipes" / "demo.yaml")
    assert load_recipe(recipe).name == "demo"
    assert not [p for p in recipe.parent.iterdir() if p.name.endswith(".noelle-tmp")]
    store.close()


def test_dataset_splits_are_complete_files(tmp_path: Path) -> None:
    from noelle.training.dataset import prepare_dataset

    source = tmp_path / "data.jsonl"
    rows = [{"instruction": f"q{i}", "output": f"a{i}"} for i in range(20)]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    prepared = prepare_dataset(source, tmp_path / "out", validation_ratio=0.2)
    lines = prepared.train_path.read_text(encoding="utf-8").splitlines()
    lines += prepared.validation_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 20 and all(json.loads(line) for line in lines)
    assert json.loads(prepared.report_path.read_text(encoding="utf-8"))["train"] == prepared.report.train
    assert not [p for p in (tmp_path / "out").iterdir() if p.name.endswith(".noelle-tmp")]


# ================================================================ components
def test_llama_cpp_swap_keeps_the_old_install_until_the_new_one_is_in(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.services import components

    root = tmp_path / "llama.cpp"
    target = root / "b1000"
    (target / "bin").mkdir(parents=True)
    (target / "bin" / "old-tool").write_text("old", encoding="utf-8")
    new = tmp_path / "staging" / "final"
    (new / "bin").mkdir(parents=True)
    (new / "bin" / "new-tool").write_text("new", encoding="utf-8")
    info = {"component": "llama.cpp", "tag": "b1000", "path": str(target)}

    real_write = components.atomic.atomic_write_text

    def failing_write(path: Any, text: str, **kwargs: Any) -> Any:
        if Path(path).name == "current.json":
            raise OSError(28, "No space left on device")
        return real_write(path, text, **kwargs)

    monkeypatch.setattr(components.atomic, "atomic_write_text", failing_write)
    with pytest.raises(OSError):
        components._swap_install(new, target, root, info)
    assert (target / "bin" / "old-tool").exists()  # rolled back
    assert not [p for p in root.iterdir() if p.name.startswith(".old-")]

    monkeypatch.setattr(components.atomic, "atomic_write_text", real_write)
    new2 = tmp_path / "staging2" / "final"
    (new2 / "bin").mkdir(parents=True)
    (new2 / "bin" / "new-tool").write_text("new", encoding="utf-8")
    components._swap_install(new2, target, root, info)
    assert (target / "bin" / "new-tool").exists() and not (target / "bin" / "old-tool").exists()
    assert json.loads((root / "current.json").read_text(encoding="utf-8"))["tag"] == "b1000"
    assert json.loads((target / components.MANIFEST).read_text(encoding="utf-8"))["path"] == str(target)
    assert not [p for p in root.iterdir() if p.name.startswith(".old-")]


def test_environment_manifest_uses_unique_temp_files(tmp_path: Path) -> None:
    from noelle.runtime import environment_manager

    env = tmp_path / "env"
    env.mkdir()
    environment_manager.write_manifest(env, {"name": "env", "packages": ["a"]})
    environment_manager.write_manifest(env, {"name": "env", "packages": ["b"]})
    assert environment_manager.read_manifest(env)["packages"] == ["b"]
    assert sorted(p.name for p in env.iterdir()) == [environment_manager.MANIFEST_NAME]
