"""Diagnostics zip: every log + rotations, crash logs, training logs, summary, and no secrets."""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

from noelle import paths
from noelle.app.services import diagnostics
from noelle.tasks import TaskRegistry

SK = "sk-" + "Q" * 32
HF = "hf_" + "W" * 34
API = "plainApiValue123"
PASSWORD = "correct-horse-battery"


def _write(path: Path, text: str, *, age_s: float = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if age_s:
        stamp = time.time() - age_s
        os.utime(path, (stamp, stamp))
    return path


def _archive(path: Path) -> dict[str, str]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name).decode("utf-8", errors="replace") for name in archive.namelist()}


def test_report_contains_new_files_and_no_secrets(tmp_path: Path) -> None:
    logs = paths.logs_dir()
    secret_line = f"provider failed key={SK} token {HF} api_key={API} \"password\": \"{PASSWORD}\"\n"
    for name in ("app.log", "app.log.1", "app.log.2", "app.log.3", "errors.log", "worker.log", "mcp.log",
                 "server-access.log", "server-manager.log", "credentials.log", "settings.log", "setup.log",
                 "web.log", "debug.log", "crash.log", "worker-crash.log", "app.jsonl", "worker.jsonl.1"):
        _write(logs / name, f"{name} line\n{secret_line}")
    _write(logs / "notes.txt", "not a log")
    training = paths.projects_dir() / "training"
    for index in range(4):
        _write(training / f"run-{index}" / "logs" / "training.log", f"run {index} {secret_line}",
               age_s=(4 - index) * 100)
    registry = TaskRegistry()
    done = registry.create("chat", "Chat with model", category="inference")
    registry.mark_running(done.id)
    registry.fail(done.id, "OOM", f"ran out of memory with api_key={API}")
    running = registry.create("download", "Download org/model", category="download")
    registry.mark_running(running.id)
    errors = [{"ts": "2026-12-09T10:00:00Z", "logger": "noelle.ipc", "message": f"boom {SK}",
               "noelle_code": "NOELLE-IPC-001", "correlation_id": "c1"}]
    findings = [SimpleNamespace(code="NOELLE-STORAGE-003", severity="warning", title="Registry recovered",
                                detail=f"moved to {paths.backups_dir()}")]
    target = diagnostics.build_report(
        tmp_path / "out" / "report.zip", description=f"it broke, password={PASSWORD}",
        settings={"providers": {"openai_api_key": API}, "ui": {"theme": "dark"}},
        tasks=[*registry.active(), *registry.recent()], recent_errors=errors,
        process_status={"runtime": {"state": "failed", "restarts": 3, "circuit_open": True}},
        integrity=findings, resources={"samples": 3, "leak_suspected": True, "warnings": ["worker grew 20%"]})
    files = _archive(target)
    names = set(files)
    for name in ("app.log", "app.log.1", "app.log.2", "errors.log", "worker.log", "mcp.log", "server-access.log",
                 "server-manager.log", "credentials.log", "settings.log", "setup.log", "web.log", "debug.log",
                 "crash.log", "worker-crash.log", "app.jsonl", "worker.jsonl.1"):
        assert f"logs/{name}" in names, name
    assert "logs/app.log.3" not in names and "logs/notes.txt" not in names
    assert {f"training/run-{i}/training.log" for i in (1, 2, 3)} <= names
    assert "training/run-0/training.log" not in names  # only the 3 newest runs
    assert {"report.txt", "summary.json", "settings.json", "tasks.json", "errors.json", "integrity.json",
            "resources.json", "error_codes.json"} <= names
    blob = "".join(files.values())
    for secret in (SK, HF, API, PASSWORD, "Q" * 32, "W" * 34):
        assert secret not in blob, secret
    summary = json.loads(files["summary.json"])
    assert summary["versions"]["noelle"]
    assert summary["process_status"]["runtime"]["state"] == "failed"
    assert summary["process_status"]["desktop"]["pid"] == os.getpid()
    assert summary["counts"]["tasks_active"] == 1 and summary["counts"]["tasks_failed"] == 1
    assert summary["counts"]["recent_errors"] == 1 and summary["counts"]["integrity_findings"] == 1
    assert summary["noelle_codes"]["NOELLE-IPC-001"] == 1 and summary["noelle_codes"]["NOELLE-GPU-001"] == 1
    assert summary["leak_suspected"] is True
    tasks = json.loads(files["tasks.json"])
    assert {t["state"] for t in tasks} == {"running", "failed"}
    assert any(t.get("noelle_code") == "NOELLE-GPU-001" and t.get("duration_s") is not None for t in tasks)
    codes = json.loads(files["error_codes.json"])
    assert any(entry["code"] == "NOELLE-UI-002" for entry in codes)
    integrity = json.loads(files["integrity.json"])
    assert integrity[0]["code"] == "NOELLE-STORAGE-003" and "~" in integrity[0]["detail"]
    assert "Registry recovered" in files["report.txt"] and "NOELLE-IPC-001" in files["report.txt"]


def test_report_defaults_to_exports_dir_and_caps_sizes(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    _write(logs / "crash.log", "C" * 5000)
    _write(logs / "app.log", "A" * 5000)
    _write(logs / "worker.log", "W" * 5000)
    target = diagnostics.build_report(log_dir=logs, tasks=[], recent_errors=[], max_file_bytes=3000,
                                      max_total_bytes=7000, training_dir=tmp_path / "none")
    assert target.parent == paths.exports_dir()
    files = _archive(target)
    assert len(files["logs/crash.log"]) == 3000  # tail of each file
    assert "logs/app.log" in files and "logs/worker.log" not in files  # archive cap, most useful first
    summary = json.loads(files["summary.json"])
    assert summary["skipped_files"] == ["logs/worker.log"]
    assert "tasks.json" not in files and "errors.json" not in files


def test_report_collects_process_errors_and_tasks_by_default(tmp_path: Path) -> None:
    import logging

    from noelle import logging_setup
    from noelle.tasks import get_registry, set_registry

    logging_setup.clear_recent_errors()
    logging_setup.configure_desktop_logging()
    set_registry(TaskRegistry())
    try:
        logging.getLogger("noelle.test").error("visible failure", extra={"noelle_code": "NOELLE-TASK-001"})
        get_registry().create("quantize", "Quantize")
        files = _archive(diagnostics.build_report(tmp_path / "r.zip"))
        assert "visible failure" in files["errors.json"] and "quantize" in files["tasks.json"]
        assert "logs/app.jsonl" in files
    finally:
        set_registry(None)
        logging_setup.reset_logging()
        logging_setup.clear_recent_errors()
