"""Storage reliability (work package S): atomic writes, settings recovery, SQLite hardening, integrity."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from noelle import paths
from noelle.config.settings import Settings
from noelle.storage import atomic, backups, integrity, sqlite_util

REPO_ROOT = Path(__file__).resolve().parents[2]


# ============================================================ atomic writes
def test_failed_atomic_write_keeps_the_old_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "state.json"
    atomic.atomic_write_json(target, {"version": 1})

    def boom(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(atomic.os, "fsync", boom)
    with pytest.raises(OSError):
        atomic.atomic_write_json(target, {"version": 2, "payload": "x" * 10_000})
    monkeypatch.undo()
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]  # no temporary file left behind


_WRITER = """
import sys
from noelle.storage import atomic
target = sys.argv[1]
n = 0
while True:
    n += 1
    atomic.atomic_write_json(target, {"n": n, "blob": "x" * 200_000})
"""


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL semantics")
def test_killed_writer_never_leaves_a_torn_file(tmp_path: Path) -> None:
    target = tmp_path / "loop.json"
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    for delay in (0.15, 0.25, 0.4):
        proc = subprocess.Popen([sys.executable, "-c", _WRITER, str(target)], env=env, cwd=str(REPO_ROOT))
        try:
            deadline = time.monotonic() + 20
            while not target.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            time.sleep(delay)
        finally:
            proc.kill()
            proc.wait(10)
        data = json.loads(target.read_text(encoding="utf-8"))  # always a complete document
        assert data["n"] >= 1 and len(data["blob"]) == 200_000
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(atomic.TMP_SUFFIX)]
    for item in leftovers:  # a killed writer may leave its temp file; the start-up sweep removes it
        os.utime(item, (time.time() - 7200, time.time() - 7200))
    atomic.sweep_temp_files([tmp_path], older_than_s=3600)
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(atomic.TMP_SUFFIX)]


# ================================================================== settings
def test_corrupt_settings_are_backed_up_and_survive_later_saves(caplog: pytest.LogCaptureFixture) -> None:
    path = paths.settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"server": {"port": 1234}, oops', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="noelle.settings"):
        settings = Settings(path)
    assert settings.get("server.port") == 8765  # defaults in use
    problem = settings.load_problem
    assert problem is not None and problem["code"] == "CORRUPT_RECOVERED"
    backup = Path(problem["path"])
    assert backup.parent == paths.backups_dir() and backup.name.startswith("settings.json.corrupt-")
    assert backup.read_text(encoding="utf-8") == '{"server": {"port": 1234}, oops'
    settings.set("rag.top_k", 9)  # the next save replaces the damaged file ...
    assert json.loads(path.read_text(encoding="utf-8")) == {"rag": {"top_k": 9}}
    assert backup.read_text(encoding="utf-8") == '{"server": {"port": 1234}, oops'  # ... the copy stays
    assert Settings(path).load_problem is None


def test_settings_that_are_not_an_object_are_backed_up(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    settings = Settings(path)
    assert settings.load_problem and settings.load_problem["code"] == "CORRUPT_RECOVERED"
    assert Path(settings.load_problem["path"]).read_text(encoding="utf-8") == "[1, 2, 3]"


def test_settings_with_invalid_utf8_do_not_stop_start_up(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_bytes(b'{"x": "\xff\xfe"}')
    settings = Settings(path)
    assert settings.get("server.port") == 8765 and settings.load_problem["code"] == "CORRUPT_RECOVERED"


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions, non-root")
def test_unreadable_settings_are_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    original = '{"server": {"port": 4321}}'
    path.write_text(original, encoding="utf-8")
    path.chmod(0o000)
    try:
        settings = Settings(path)
        assert settings.get("server.port") == 8765
        assert settings.load_problem and settings.load_problem["code"] == "STORAGE_ERROR"
        settings.set("rag.top_k", 3)  # kept in memory only
        assert settings.get("rag.top_k") == 3
    finally:
        path.chmod(0o600)
    assert path.read_text(encoding="utf-8") == original
    assert Settings(path).get("server.port") == 4321


# ================================================================ SQLite helper
def _rollback_db(path: Path, statements: str, user_version: int = 0) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(statements)
    conn.execute(f"PRAGMA user_version = {user_version}")
    conn.commit()
    conn.close()


def test_open_database_backs_up_before_migrating_and_rolls_back_a_failed_step(tmp_path: Path) -> None:
    path = tmp_path / "app.db"
    _rollback_db(path, "CREATE TABLE t (x); INSERT INTO t VALUES (1);", user_version=1)

    def broken(conn: sqlite3.Connection) -> None:
        conn.execute("CREATE TABLE half (y)")
        raise RuntimeError("step failed")

    with pytest.raises(RuntimeError):
        sqlite_util.open_database(path, schema_version=2, migrations={1: "CREATE TABLE t (x);", 2: broken})
    check = sqlite3.connect(path)
    assert check.execute("PRAGMA user_version").fetchone()[0] == 1  # still the old version
    assert check.execute("SELECT name FROM sqlite_master WHERE name='half'").fetchone() is None
    check.close()
    copies = backups.list_backups("app.db")
    assert copies, "a copy must be taken before the first migration step"
    copy = sqlite3.connect(copies[0])
    assert copy.execute("SELECT x FROM t").fetchall() == [(1,)]
    copy.close()

    conn, report = sqlite_util.open_database(
        path, schema_version=2, migrations={1: "CREATE TABLE t (x);", 2: "CREATE TABLE u (y);"})
    assert report.migrated and report.from_version == 1 and report.backup_path is not None
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    conn.close()


def test_migration_scripts_run_statement_by_statement(tmp_path: Path) -> None:
    script = ("CREATE TABLE t (x TEXT DEFAULT 'a;b'); INSERT INTO t VALUES (';');\n"
              "CREATE TRIGGER tr AFTER INSERT ON t BEGIN UPDATE t SET x = x || '!' WHERE rowid = new.rowid; END;")
    assert len(sqlite_util.split_statements(script)) == 3
    conn, report = sqlite_util.open_database(tmp_path / "s.db", schema_version=1, migrations={1: script})
    assert report.created and conn.execute("SELECT x FROM t").fetchall() == [(";",)]
    conn.close()
    # A process that decided to migrate, then got the write lock after another one did it, skips the step.
    again = sqlite3.connect(tmp_path / "s.db", isolation_level=None)
    sqlite_util._apply(again, 1, script)
    assert again.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1 and not again.in_transaction
    again.close()


def test_transaction_rolls_back_and_nests(tmp_path: Path) -> None:
    conn, _ = sqlite_util.open_database(tmp_path / "t.db", schema_version=1, migrations={1: "CREATE TABLE t (x);"},
                                        isolation_level=None)
    with pytest.raises(ValueError):
        with sqlite_util.transaction(conn):
            conn.execute("INSERT INTO t VALUES (1)")
            raise ValueError
    with sqlite_util.transaction(conn):
        conn.execute("INSERT INTO t VALUES (2)")
        with pytest.raises(ValueError):
            with sqlite_util.transaction(conn):  # savepoint
                conn.execute("INSERT INTO t VALUES (3)")
                raise ValueError
    assert conn.execute("SELECT x FROM t").fetchall() == [(2,)]
    assert sqlite_util.quick_check(conn) == []
    conn.close()


def test_backup_retention_keeps_the_newest_and_never_prunes_corrupt_copies(tmp_path: Path) -> None:
    source = tmp_path / "data.json"
    folder = paths.backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    corrupt = folder / "data.json.corrupt-20200101-000000"
    corrupt.write_text("damaged", encoding="utf-8")
    for index in range(7):
        source.write_text(str(index), encoding="utf-8")
        made = backups.backup_file(source, "manual", keep=3)
        assert made is not None and made.exists()
        os.utime(made, (time.time() - 100 + index, time.time() - 100 + index))
    routine = [p for p in backups.list_backups("data.json") if ".manual-" in p.name]
    assert len(routine) == 3
    assert corrupt.exists()
    assert backups.backup_file(tmp_path / "missing.json", "manual") is None  # never raises by default


# =================================================================== registry
def test_corrupt_registry_moves_to_backups_and_is_reported() -> None:
    from noelle.app.services.model_registry import ModelRegistry

    path = paths.registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"definitely not sqlite" * 100)
    registry = ModelRegistry(path)
    try:
        assert registry.recovered_path is not None and registry.recovered_path.parent == paths.backups_dir()
        assert registry.recovered_path.read_bytes().startswith(b"definitely not sqlite")
        assert registry.list_models() == []
        findings = integrity.run_startup_checks(Settings(paths.settings_path()))
        recovered = [f for f in findings if f.code == "CORRUPT_RECOVERED" and f.path == str(path)]
        assert recovered and recovered[0].recovered_path == str(registry.recovered_path)
    finally:
        registry.close()


def test_locked_registry_is_never_quarantined(tmp_path: Path) -> None:
    from noelle.app.services.model_registry import ModelRegistry

    path = tmp_path / "registry.db"
    _rollback_db(path, "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);")
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")  # rollback-journal mode: readers are locked out too
    try:
        with pytest.raises(sqlite3.OperationalError):
            ModelRegistry(path, timeout=0.1)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert path.exists()
    assert not list(paths.backups_dir().glob("registry.db.corrupt-*")) if paths.backups_dir().exists() else True
    ModelRegistry(path).close()  # once released it opens normally


def _snapshot(path: Path) -> dict[str, bytes]:
    return {item.name: item.read_bytes() for item in path.parent.iterdir() if item.name.startswith(path.name)}


@pytest.mark.parametrize("store", ["registry", "registry-meta", "chats", "ledger", "training", "workflow", "rag"])
def test_newer_schema_is_refused_without_touching_the_file(tmp_path: Path, store: str) -> None:
    from noelle.app.services.conversation_store import ConversationStore
    from noelle.app.services.cost_ledger import CostLedger
    from noelle.app.services.model_registry import ModelRegistry
    from noelle.runtime.rag_engine import RagEngine, RagSchemaTooNew
    from noelle.training.store import TrainingStore
    from noelle.workflow.store import WorkflowRunStore, WorkflowStoreError

    if store == "rag":
        path = tmp_path / "rag.db"
        _rollback_db(path, "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT); "
                           "INSERT INTO meta VALUES ('schema_version', '99');")
    elif store == "registry-meta":
        path = tmp_path / "registry.db"
        _rollback_db(path, "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT); "
                           "INSERT INTO meta VALUES ('schema_version', '3');")
    else:
        path = tmp_path / f"{store}.db"
        _rollback_db(path, "CREATE TABLE future (x);", user_version=99)
    before = _snapshot(path)
    if store == "rag":
        with pytest.raises(RagSchemaTooNew) as info:
            RagEngine(tmp_path).list_collections()
        assert info.value.extra.get("storage_code") == "SCHEMA_TOO_NEW"
    elif store == "workflow":
        with pytest.raises(WorkflowStoreError, match="newer") as info:
            WorkflowRunStore(path)
        assert info.value.code == "SCHEMA_TOO_NEW"
    else:
        factory = {"registry": ModelRegistry, "registry-meta": ModelRegistry, "chats": ConversationStore,
                   "ledger": CostLedger, "training": TrainingStore}[store]
        with pytest.raises(sqlite_util.SchemaTooNew) as info:
            factory(path)
        assert info.value.code == "SCHEMA_TOO_NEW"
    assert _snapshot(path) == before
    assert not paths.backups_dir().exists() or not list(paths.backups_dir().iterdir())


def test_legacy_v2_registry_loads_and_is_stamped_without_a_backup(tmp_path: Path) -> None:
    from noelle.app.services.model_registry import _SCHEMA, ModelRegistry

    path = tmp_path / "registry.db"
    _rollback_db(path, _SCHEMA + "INSERT INTO meta VALUES ('schema_version', '2');"
                 "INSERT INTO models (repo_id, pipeline_tag) VALUES ('org/kept', 'text-generation');")
    registry = ModelRegistry(path)
    try:
        assert registry.get_model("org/kept") is not None
        assert registry._rows("PRAGMA user_version")[0][0] == 2
        assert registry.open_report is not None and not registry.open_report.migrated
        assert backups.list_backups("registry.db") == []
    finally:
        registry.close()


# ============================================================== chats / workflow
def test_add_message_is_all_or_nothing(tmp_path: Path) -> None:
    from noelle.app.services.conversation_store import ConversationStore

    store = ConversationStore(tmp_path / "chats.db")
    try:
        cid = store.create_conversation("")
        store._conn.execute("CREATE TRIGGER fail BEFORE UPDATE ON conversations BEGIN "
                            "SELECT RAISE(ABORT, 'disk trouble'); END")
        store._conn.commit()
        with pytest.raises(sqlite3.DatabaseError):
            store.add_message(cid, "user", "lost turn")
        assert store.messages(cid) == []
        assert not store._conn.in_transaction
        store._conn.execute("DROP TRIGGER fail")
        store._conn.commit()
        store.add_message(cid, "user", "kept turn")
        assert [m["content"] for m in store.messages(cid)] == ["kept turn"]
        assert store.get_conversation(cid)["title"] == "kept turn"
        assert store._conn.execute("PRAGMA user_version").fetchone()[0] == 1
    finally:
        store.close()


def test_corrupt_chats_and_training_dbs_are_recovered(tmp_path: Path) -> None:
    from noelle.app.services.conversation_store import ConversationStore
    from noelle.training.store import TrainingStore

    for factory, name in ((ConversationStore, "chats.db"), (TrainingStore, "training.db")):
        path = tmp_path / name
        path.write_bytes(b"garbage" * 300)
        store = factory(path)
        try:
            assert store.recovered_path is not None and store.recovered_path.read_bytes().startswith(b"garbage")
        finally:
            store.close()


def test_workflow_store_backs_up_before_migrating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.workflow import store as wf_store

    path = tmp_path / "runs.db"
    first = wf_store.WorkflowRunStore(path)
    first.create_run("r1", workflow_id="w", workflow_name="W")
    first.close()
    monkeypatch.setattr(wf_store, "MIGRATIONS", wf_store.MIGRATIONS + (("ALTER TABLE runs ADD COLUMN extra TEXT",),))
    monkeypatch.setattr(wf_store, "SCHEMA_VERSION", len(wf_store.MIGRATIONS))
    upgraded = wf_store.WorkflowRunStore(path)
    try:
        assert upgraded.schema_version == 2
        assert upgraded.backup_path is not None and upgraded.backup_path.parent == paths.backups_dir()
        copy = sqlite3.connect(upgraded.backup_path)
        assert copy.execute("PRAGMA user_version").fetchone()[0] == 1
        assert copy.execute("SELECT id FROM runs").fetchall() == [("r1",)]
        copy.close()
        assert upgraded.get_run("r1") is not None
    finally:
        upgraded.close()


def test_record_case_rolls_back_on_error(tmp_path: Path) -> None:
    from noelle.workflow.store import WorkflowRunStore

    store = WorkflowRunStore(tmp_path / "runs.db")
    try:
        store.create_run("r1", workflow_id="w", workflow_name="W", total_cases=1)
        with pytest.raises(KeyError):  # the second node has no node_id: fails after the case insert
            store.record_case("r1", {"index": 0, "status": "ok"}, nodes=[{"node_id": "a"}, {}])
        assert store.cases("r1") == [] and store.node_telemetry("r1") == []
        assert store.get_run("r1")["completed_cases"] == 0
        store.record_case("r1", {"index": 0, "status": "ok"}, nodes=[{"node_id": "a"}])
        assert len(store.cases("r1")) == 1 and store.get_run("r1")["completed_cases"] == 1
    finally:
        store.close()


# ================================================================ experiments
def test_experiments_left_running_are_marked_interrupted(tmp_path: Path) -> None:
    from noelle.app.services.model_registry import ModelRegistry

    path = tmp_path / "registry.db"
    registry = ModelRegistry(path)
    stale = registry.create_experiment(kind="evaluation", name="old", dataset={}, params={}, hardware={})
    registry._conn.execute("UPDATE experiments SET created_at = created_at - 3600 WHERE id=?", (stale,))
    registry._conn.commit()
    assert registry.reconcile_interrupted(before=time.time() - 60) == 1
    assert registry.get_experiment(stale)["status"] == "interrupted"
    fresh = registry.create_experiment(kind="evaluation", name="live", dataset={}, params={}, hardware={})
    registry.close()
    reopened = ModelRegistry(path)  # a run started by this process is never touched
    try:
        assert reopened.get_experiment(fresh)["status"] == "running"
    finally:
        reopened.close()


def test_record_evaluation_writes_nothing_when_it_fails(tmp_path: Path) -> None:
    from noelle.app.services import experiments
    from noelle.app.services.model_registry import ModelRegistry

    registry = ModelRegistry(tmp_path / "registry.db")
    try:
        result = {"models": [
            {"view": 1, "model_id": "org/a", "status": "finished", "summary": {"accuracy": 1.0},
             "cases": [{"case_id": "c1", "passed": True}]},
            {"view": 2, "model_id": "org/b", "status": "finished", "summary": {"accuracy": object()}},
        ]}
        with pytest.raises(TypeError):  # the second run cannot be serialized
            experiments.record_evaluation(registry, result, dataset={"name": "d"}, params={}, hardware={},
                                          models=[{}, {}], records=[None, None])
        assert registry.list_experiments() == []
        assert registry._rows("SELECT COUNT(*) FROM experiment_cases")[0][0] == 0
        result["models"][1]["summary"] = {"accuracy": 0.5}
        experiment_id = experiments.record_evaluation(registry, result, dataset={"name": "d"}, params={},
                                                      hardware={}, models=[{}, {}], records=[None, None])
        stored = registry.get_experiment(experiment_id)
        assert stored["status"] == "finished" and len(stored["runs"]) == 2
        assert stored["summary"]["best_model"] == "org/a"
    finally:
        registry.close()


# ================================================================ workflow manifests
def _graph():
    from noelle.workflow.graph import WorkflowGraph
    from noelle.workflow.nodes import NODE_REGISTRY

    graph = WorkflowGraph(id="wf", name="Manifest")
    node_type = next(iter(NODE_REGISTRY))
    graph.add_node(NODE_REGISTRY[node_type].from_dict({"id": "n1", "node_type": node_type}))
    return graph


def test_manifest_schema_version_is_written_and_optional(tmp_path: Path) -> None:
    from noelle.workflow.graph import MANIFEST_SCHEMA_VERSION, WorkflowGraph

    target = tmp_path / "flow.json"
    _graph().save(target)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["schema_version"] == MANIFEST_SCHEMA_VERSION
    del data["schema_version"]  # a manifest written before the field existed
    target.write_text(json.dumps(data), encoding="utf-8")
    loaded = WorkflowGraph.load(target)
    assert loaded.schema_version == 1 and "n1" in loaded.nodes


def test_newer_manifest_loads_but_is_not_overwritten(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from noelle.workflow.graph import ManifestError, WorkflowGraph

    target = tmp_path / "future.yaml"
    graph = _graph()
    graph.save(target)
    text = target.read_text(encoding="utf-8").replace("schema_version: 1", "schema_version: 7")
    text += "future_field: true\n"
    target.write_text(text, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="noelle.workflow.graph"):
        loaded = WorkflowGraph.load(target)
    assert loaded.schema_version == 7 and "newer Noelle" in caplog.text
    with pytest.raises(ManifestError, match="newer version"):
        loaded.save(target)
    assert target.read_text(encoding="utf-8") == text
    loaded.save(tmp_path / "copy.yaml")  # saving elsewhere is fine
    loaded.save(target, force=True)
    assert "schema_version: 1" in target.read_text(encoding="utf-8")


# ================================================================= integrity
def test_startup_checks_report_problems_and_sweep_leftovers(monkeypatch: pytest.MonkeyPatch) -> None:
    paths.ensure_dirs()
    settings_path = paths.settings_path()
    settings_path.write_text("{broken", encoding="utf-8")
    settings = Settings(settings_path)
    (paths.home() / "chats.db").write_bytes(b"not a database" * 100)  # damaged, not opened by any store yet
    _rollback_db(paths.home() / "cost_ledger.db", "CREATE TABLE x (y);", user_version=42)
    old = time.time() - 3 * 86400
    stale_tmp = paths.home() / f".registry.db.abc{atomic.TMP_SUFFIX}"
    stale_tmp.write_text("partial", encoding="utf-8")
    os.utime(stale_tmp, (old, old))
    uploads = paths.projects_dir() / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    upload = uploads / "transcribe-abc.wav"
    upload.write_bytes(b"RIFF")
    os.utime(upload, (old, old))
    recent_upload = uploads / "transcribe-new.wav"
    recent_upload.write_bytes(b"RIFF")
    swap = paths.models_dir() / ".model-mlx.old-1234abcd"
    swap.mkdir(parents=True)
    os.utime(swap, (old, old))
    monkeypatch.setattr(integrity, "LOW_SPACE_BYTES", 1 << 62)  # every disk is "low"

    started = time.monotonic()
    findings = integrity.run_startup_checks(settings)
    assert time.monotonic() - started < 2.0
    codes = {(f.code, f.path) for f in findings}
    assert ("CORRUPT_RECOVERED", str(settings_path)) in codes
    assert ("STORAGE_ERROR", str(paths.home() / "chats.db")) in codes
    assert ("SCHEMA_TOO_NEW", str(paths.home() / "cost_ledger.db")) in codes
    assert any(f.code == "CLEANUP" for f in findings)
    assert any(f.code == "DISK_FULL" and f.severity in ("warning", "error") for f in findings)
    assert not stale_tmp.exists() and not upload.exists() and not swap.exists()
    assert recent_upload.exists()
    assert (paths.home() / "chats.db").read_bytes().startswith(b"not a database")  # checks never move files
    assert all(f.severity in integrity.SEVERITIES for f in findings)
    assert all(isinstance(f.to_dict()["noelle_code"], (str, type(None))) for f in findings)


def test_startup_checks_never_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(integrity, "_database_findings", explode)
    monkeypatch.setattr(integrity.shutil, "disk_usage", explode)
    assert isinstance(integrity.run_startup_checks(Settings(paths.settings_path())), list)


def test_files_quarantined_by_other_processes_are_reported() -> None:
    folder = paths.backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    moved = folder / f"tasks.db.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
    moved.write_bytes(b"damaged")
    week_ago = time.time() - 7 * 86400
    os.utime(moved, (week_ago, week_ago))  # a rename keeps the damaged file's old mtime
    old = folder / "chats.db.corrupt-20200101-000000"  # from an earlier session: not news
    old.write_bytes(b"damaged")
    findings = integrity.run_startup_checks(Settings(paths.settings_path()))
    recovered = {f.recovered_path: f for f in findings if f.code == "CORRUPT_RECOVERED"}
    assert str(moved) in recovered and str(old) not in recovered
    assert recovered[str(moved)].path == str(paths.home() / "tasks.db")
    assert recovered[str(moved)].to_dict()["noelle_code"] == "NOELLE-STORAGE-003"


def test_damaged_settings_are_copied_once_not_on_every_launch(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{broken", encoding="utf-8")
    first = Settings(path).load_problem["path"]
    second = Settings(path).load_problem["path"]
    assert first == second
    assert len([p for p in backups.list_backups("settings.json") if ".corrupt-" in p.name]) == 1
    path.write_text("{broken differently", encoding="utf-8")
    assert Settings(path).load_problem["path"] != first


def test_stores_repair_tables_missing_from_older_files(tmp_path: Path) -> None:
    from noelle.app.services.conversation_store import ConversationStore

    path = tmp_path / "chats.db"
    # An early chats.db: conversations and messages only, no user_version, no prompts table.
    _rollback_db(path, "CREATE TABLE conversations (id INTEGER PRIMARY KEY, title TEXT, created_at REAL, "
                       "updated_at REAL); CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id INTEGER, "
                       "role TEXT, content TEXT, created_at REAL);")
    store = ConversationStore(path)
    try:
        assert store._conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE name='prompts'").fetchone()[0] == 1
        assert store._conn.execute("PRAGMA user_version").fetchone()[0] == 1
    finally:
        store.close()
