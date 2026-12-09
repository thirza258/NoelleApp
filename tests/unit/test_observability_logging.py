"""Structured logs, correlation ids, retention, recent-errors buffer, crash hooks and redaction."""

from __future__ import annotations

import faulthandler
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from noelle import logging_setup, paths
from noelle.runtime.errors import redact_secrets, summarize_text


@pytest.fixture()
def desktop_logs() -> Iterator[Path]:
    logging_setup.clear_recent_errors()
    logging_setup.configure_desktop_logging()
    try:
        yield paths.logs_dir()
    finally:
        logging_setup.reset_logging()
        logging_setup.clear_recent_errors()


def _flush() -> None:
    for handler in logging.getLogger().handlers:
        handler.flush()


def _json_lines(path: Path) -> list[dict[str, Any]]:
    _flush()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ===================================================================== JSON lines
def test_json_log_line_schema_and_redaction(desktop_logs: Path) -> None:
    log = logging.getLogger("noelle.observability-test")
    log.info("loading with api_key=%s", "abcdef123456")
    try:
        raise RuntimeError("upstream rejected sk-" + "z" * 30)
    except RuntimeError:
        log.error("call failed", exc_info=True, extra={"noelle_code": "NOELLE-PROVIDER-001"})
    entries = [e for e in _json_lines(desktop_logs / "app.jsonl") if e["logger"] == "noelle.observability-test"]
    assert len(entries) == 2
    first, second = entries
    assert {"ts", "level", "logger", "pid", "thread", "msg"} <= set(first)
    assert first["ts"].endswith("Z") and "T" in first["ts"]
    assert first["level"] == "INFO" and first["pid"] == os.getpid() and first["thread"] == "MainThread"
    assert first["msg"] == "loading with api_key=****"
    assert "correlation_id" not in first and "exc" not in first and "noelle_code" not in first
    assert second["noelle_code"] == "NOELLE-PROVIDER-001"
    assert "RuntimeError" in second["exc"] and "sk-****" in second["exc"]
    raw = (desktop_logs / "app.jsonl").read_text(encoding="utf-8")
    assert "abcdef123456" not in raw and "z" * 30 not in raw


def test_bad_record_does_not_break_json_logging() -> None:
    # pytest's own capture handler re-raises logging errors, so format the record directly.
    record = logging.LogRecord("noelle.x", logging.INFO, __file__, 1, "two args %s %s", ("only-one",), None)
    entry = json.loads(logging_setup.JsonFormatter("desktop").format(record))
    assert entry["logger"] == "noelle.logging" and "could not be formatted" in entry["msg"]


def test_worker_and_server_get_their_own_jsonl() -> None:
    try:
        logging_setup.configure_worker_logging()
        logging.getLogger("noelle.worker").info("worker line")
        _flush()
        assert json.loads((paths.logs_dir() / "worker.jsonl").read_text().splitlines()[-1])["proc"] == "worker"
        logging_setup.configure_server_logging()
        logging.getLogger("noelle.server").info("server line")
        _flush()
        assert "server line" in (paths.logs_dir() / "server.jsonl").read_text()
        logging_setup.configure_process_logging("mcp", console=False)
        assert not (paths.logs_dir() / "mcp.jsonl").exists()
    finally:
        logging_setup.reset_logging()


# ===================================================================== correlation
def test_correlation_ids_in_json_and_text(desktop_logs: Path) -> None:
    log = logging.getLogger("noelle.observability-test")
    with logging_setup.correlation("cid-123", task_id="task-9") as cid:
        assert cid == "cid-123"
        assert logging_setup.current_correlation() == {"correlation_id": "cid-123", "task_id": "task-9"}
        log.info("inside")
        with logging_setup.correlation(task_id="task-10"):
            log.info("nested")  # keeps the enclosing correlation id
    log.info("outside")
    log.info("explicit", extra={"correlation_id": "from-extra"})
    entries = {e["msg"]: e for e in _json_lines(desktop_logs / "app.jsonl")}
    assert entries["inside"]["correlation_id"] == "cid-123" and entries["inside"]["task_id"] == "task-9"
    assert entries["nested"]["correlation_id"] == "cid-123" and entries["nested"]["task_id"] == "task-10"
    assert "correlation_id" not in entries["outside"]
    assert entries["explicit"]["correlation_id"] == "from-extra"
    text = (desktop_logs / "app.log").read_text(encoding="utf-8").splitlines()
    assert any(line.endswith("inside [cid=cid-123 task=task-9]") for line in text)
    assert any(line.endswith("outside") for line in text)  # no suffix when unset


def test_correlation_is_per_thread_and_generated(desktop_logs: Path) -> None:
    seen: list[dict[str, Any]] = []
    with logging_setup.correlation() as cid:
        assert len(cid) == 12
        worker = threading.Thread(target=lambda: seen.append(logging_setup.current_correlation()))
        worker.start()
        worker.join()
    assert seen == [{"correlation_id": None, "task_id": None}]
    tokens = logging_setup.set_correlation("manual", "t")
    assert logging_setup.current_correlation()["correlation_id"] == "manual"
    logging_setup.reset_correlation(tokens)
    assert logging_setup.current_correlation()["correlation_id"] is None


# ===================================================================== retention
def test_retention_deletes_only_old_rotated_files(tmp_path: Path) -> None:
    old = time.time() - 20 * 86400
    names = ["app.log", "app.log.1", "app.log.2", "worker.jsonl", "worker.jsonl.1", "notes.txt", "crash.log",
             "app.log.backup"]
    for name in names:
        (tmp_path / name).write_text("x", encoding="utf-8")
        os.utime(tmp_path / name, (old, old))
    (tmp_path / "server.log.1").write_text("recent", encoding="utf-8")  # rotated but young
    removed = logging_setup.prune_rotated_logs(tmp_path, 14)
    assert sorted(p.name for p in removed) == ["app.log.1", "app.log.2", "worker.jsonl.1"]
    remaining = sorted(p.name for p in tmp_path.iterdir())
    assert remaining == sorted(["app.log", "worker.jsonl", "notes.txt", "crash.log", "app.log.backup",
                                "server.log.1"])
    assert logging_setup.prune_rotated_logs(tmp_path, 0) == []


def test_settings_drive_rotation_and_retention() -> None:
    logs = paths.logs_dir()
    logs.mkdir(parents=True, exist_ok=True)
    stale = logs / "app.log.3"
    stale.write_text("old", encoding="utf-8")
    old = time.time() - 3 * 86400
    os.utime(stale, (old, old))

    class Settings(dict):
        def get(self, key: str, default: Any = None) -> Any:
            return super().get(key, default)

    settings = Settings({"logging.max_bytes": 100_000, "logging.backups": 5, "logging.retention_days": 2})
    try:
        logging_setup.configure_desktop_logging(settings)
        handlers = [h for h in logging.getLogger().handlers if getattr(h, "baseFilename", "").endswith("app.log")]
        assert handlers and handlers[0].maxBytes == 100_000 and handlers[0].backupCount == 5
        assert not stale.exists()
    finally:
        logging_setup.reset_logging()


def test_unwritable_log_folder_never_breaks_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    blocker = tmp_path / "file-not-folder"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(paths, "logs_dir", lambda: blocker / "logs")
    try:
        logging_setup.configure_desktop_logging()
        logging.getLogger("noelle").error("still fine")
    finally:
        logging_setup.reset_logging()


# ===================================================================== recent errors
def test_recent_errors_buffer_is_bounded_and_redacted(desktop_logs: Path) -> None:
    log = logging.getLogger("noelle.observability-test")
    log.warning("not an error")
    for index in range(logging_setup.RECENT_ERRORS_CAPACITY + 25):
        log.error("failure %d password=hunter%d", index, index, extra={"noelle_code": "NOELLE-TASK-001"})
    with logging_setup.correlation("corr-1"):
        log.error("last one")
    items = logging_setup.recent_errors(limit=1000)
    assert len(items) == logging_setup.RECENT_ERRORS_CAPACITY
    assert items[0]["message"] == "last one" and items[0]["correlation_id"] == "corr-1"
    assert items[1]["noelle_code"] == "NOELLE-TASK-001" and "hunter" not in items[1]["message"]
    assert all(item["level"] in ("ERROR", "CRITICAL") for item in items)
    assert len(logging_setup.recent_errors(limit=5)) == 5
    logging_setup.configure_desktop_logging()  # reconfigure keeps the buffer and does not duplicate it
    log.error("after reconfigure")
    assert logging_setup.recent_errors(limit=2)[0]["message"] == "after reconfigure"
    assert logging_setup.recent_errors(limit=2)[1]["message"] == "last one"
    root = logging.getLogger()
    assert sum(1 for h in root.handlers if isinstance(h, logging_setup.RecentErrorsHandler)) == 1


# ===================================================================== crash hooks
@pytest.fixture()
def hooks(monkeypatch: pytest.MonkeyPatch, desktop_logs: Path) -> Iterator[dict[str, Any]]:
    calls: dict[str, Any] = {}
    monkeypatch.setattr(faulthandler, "enable", lambda **kw: calls.setdefault("enable", kw))
    monkeypatch.setattr(faulthandler, "disable", lambda: calls.setdefault("disable", True))
    before = (threading.excepthook, sys.unraisablehook, sys.excepthook)
    path = logging_setup.install_desktop_hooks(qt=False)
    calls["path"] = path
    try:
        yield calls
    finally:
        logging_setup.uninstall_desktop_hooks()
        assert (threading.excepthook, sys.unraisablehook, sys.excepthook) == before


def test_desktop_hooks_are_idempotent_and_open_crash_log(hooks: dict[str, Any]) -> None:
    assert hooks["path"] == paths.logs_dir() / "crash.log"
    assert logging_setup.install_desktop_hooks(qt=False) == hooks["path"]  # second call is a no-op
    assert threading.excepthook is logging_setup._thread_excepthook
    assert hooks["enable"]["file"] is logging_setup.crash_log_file()
    assert hooks["enable"]["all_threads"] is True
    header = hooks["path"].read_text(encoding="utf-8")
    assert f"pid {os.getpid()}" in header and "desktop session" in header


def test_threading_excepthook_logs_critical_with_code(hooks: dict[str, Any], desktop_logs: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    printed: list[Any] = []
    monkeypatch.setattr(threading, "__excepthook__", printed.append)
    try:
        raise ValueError("thread blew up with api_key=abc12345")
    except ValueError as exc:
        args = SimpleNamespace(exc_type=ValueError, exc_value=exc, exc_traceback=exc.__traceback__,
                               thread=SimpleNamespace(name="loader-thread"))
    logging_setup._thread_excepthook(args)
    assert printed == [args]  # the default stderr report still runs
    newest = logging_setup.recent_errors(1)[0]
    assert newest["level"] == "CRITICAL" and newest["noelle_code"] == "NOELLE-UI-001"
    assert "loader-thread" in newest["message"] and "abc12345" not in newest["message"]
    entry = [e for e in _json_lines(desktop_logs / "app.jsonl") if e["level"] == "CRITICAL"][-1]
    assert entry["noelle_code"] == "NOELLE-UI-001" and "ValueError" in entry["exc"]
    logging_setup._thread_excepthook(SimpleNamespace(exc_type=SystemExit, exc_value=None, exc_traceback=None,
                                                     thread=None))
    assert printed == [args]  # SystemExit is ignored like the default hook does


def test_unraisable_hook_logs_warning(hooks: dict[str, Any], desktop_logs: Path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    forwarded: list[Any] = []
    monkeypatch.setattr(sys, "__unraisablehook__", forwarded.append)

    class Broken:
        def __repr__(self) -> str:
            raise RuntimeError("no repr")

    try:
        raise OSError("close failed")
    except OSError as exc:
        unraisable = SimpleNamespace(exc_type=OSError, exc_value=exc, exc_traceback=exc.__traceback__,
                                     err_msg="Exception ignored in", object=Broken())
    logging_setup._unraisable_hook(unraisable)
    assert forwarded == [unraisable]
    entry = [e for e in _json_lines(desktop_logs / "app.jsonl") if e["level"] == "WARNING"][-1]
    assert "Exception ignored in <Broken>" in entry["msg"] and "OSError" in entry["exc"]


def test_qt_messages_are_routed_to_ui_logger(desktop_logs: Path) -> None:
    mode = SimpleNamespace(name="QtWarningMsg")
    context = SimpleNamespace(category="qt.qpa.fonts")
    for _ in range(30):
        logging_setup.qt_message_handler(mode, context, "QFont::setPointSize: Point size <= 0 (-1)")
    logging_setup.qt_message_handler(SimpleNamespace(name="QtCriticalMsg"), None, "critical thing")
    _flush()
    ui = (desktop_logs / "ui.log").read_text(encoding="utf-8")
    assert ui.count("Point size <= 0") == logging_setup._QT_REPEAT_LIMIT + 1  # then suppressed
    assert "further identical messages suppressed" in ui
    assert "Qt[qt.qpa.fonts]" in ui
    assert logging_setup.recent_errors(1)[0]["message"] == "Qt: critical thing"
    logging_setup._qt_counts.clear()


def test_qt_handler_install_and_restore(qapp: Any) -> None:
    from PySide6 import QtCore

    try:
        logging_setup.install_desktop_hooks(sys_excepthook=False)
        assert logging_setup._hooks.get("qt_installed") is True
    finally:
        logging_setup.uninstall_desktop_hooks()
        logging_setup.reset_logging()
    # Our handler is gone: installing a probe returns whatever was there before us, never ours.
    previous = QtCore.qInstallMessageHandler(None)
    try:
        assert previous is not logging_setup.qt_message_handler
    finally:
        QtCore.qInstallMessageHandler(previous)


# ===================================================================== redaction
@pytest.mark.parametrize(("text", "secret", "kept"), [
    ("api_key=abc123secret&model=x", "abc123secret", "api_key=****&model=x"),
    ('{"api_key": "abcdEFG123", "model": "gpt-4o"}', "abcdEFG123", '"model": "gpt-4o"'),
    ("{'password': 'hunter2', 'user': 'bob'}", "hunter2", "'user': 'bob'"),
    ("x-api-key: 0123456789abcdef", "0123456789abcdef", "x-api-key: ****"),
    ("X-Api-Key: zzz-key", "zzz-key", "X-Api-Key: ****"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA", "Authorization: Basic ****"),
    ('"Authorization": "Basic dXNlcjpwYXNz"', "dXNlcjpwYXNz", '"Authorization": "Basic ****"'),
    ("Authorization: Bearer abc", "abc", "Authorization: Bearer ****"),
    ("OPENAI_API_KEY=whatever-123", "whatever-123", "OPENAI_API_KEY=****"),
    ("client_secret=xyz1 refresh_token=abc2 access_token=def3", "abc2", "refresh_token=****"),
    ("https://api.example.com/v1?apikey=AAA111&q=1", "AAA111", "apikey=****&q=1"),
    ("--api-key=foo-bar", "foo-bar", "--api-key=****"),
    ("db passwd=letmein", "letmein", "passwd=****"),
])
def test_redaction_of_credential_named_values(text: str, secret: str, kept: str) -> None:
    redacted = redact_secrets(text)
    assert secret not in redacted
    assert kept in redacted


def test_existing_token_patterns_still_apply() -> None:
    assert redact_secrets("Authorization: Bearer " + "y" * 30) == "Authorization: Bearer ****"
    assert redact_secrets("secret=sk-" + "x" * 30) == "secret=sk-****"
    assert redact_secrets("hf_" + "a" * 34) == "hf_****"


@pytest.mark.parametrize("text", [
    "runtime state: starting -> ready",
    "loaded meta-llama/Llama-3.1-8B-Instruct (precision=bf16, memory=1.2 GB)",
    "sha256=" + "ab12" * 16,
    "verified blob 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "model org/secret-sauce-7B loaded",
    "a bearer of good news", "Basic configuration loaded", "Missing API key: set it in Settings",
    "the secret is safe", "max_tokens=512 tokenizer=fast", "password reset requested",
    "api_key=None", "'api_key': None", '"password": ""', "file secrets.log rotated",
])
def test_redaction_leaves_ordinary_text_alone(text: str) -> None:
    assert redact_secrets(text) == text


def test_redaction_stays_linear_on_huge_input() -> None:
    started = time.perf_counter()
    redact_secrets("a" * 1_000_000 + " secret=x")
    redact_secrets("api_key=" * 100_000)
    redact_secrets("-" * 500_000 + "password")
    redact_secrets("x" * 500_000 + 'api_key="' + "b" * 100_000)
    assert time.perf_counter() - started < 3.0


def test_summarize_text() -> None:
    assert summarize_text("hello world") == "<text: 11 chars>"
    assert summarize_text(None) == "<text: 0 chars>"
