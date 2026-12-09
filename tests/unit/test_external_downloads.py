"""Downloading models for Ollama (registry pull) and LM Studio (GGUF into its folder).

Every test uses a fake registry (httpx.MockTransport) and temporary folders: nothing touches the
network, ~/.ollama or ~/.lmstudio (see conftest's isolated_external_model_folders).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PySide6.QtCore import QProcess

from noelle.app.services import download_manager as dm
from noelle.app.services import external_models
from noelle.app.services.download_manager import DownloadJob, DownloadManager
from noelle.app.services.model_registry import ModelRegistry
from noelle.config.settings import Settings
from noelle.runtime import ollama_pull as op

GB = 1_000_000_000
TEMPLATE = b"{{ .Prompt }}"


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


class FakeRegistry:
    """Serves ``library/tiny:1b`` like registry.ollama.ai: blobs redirect to a CDN host."""

    def __init__(self, *, model: bytes = b"GGUF" + bytes(range(256)) * 40, corrupt: bool = False,
                 range_ok: bool = True, fail_first: int = 0, manifest: bytes | None = None) -> None:
        self.model = model
        self.config = json.dumps({"model_format": "gguf", "model_family": "llama", "model_type": "1B",
                                  "file_type": "Q4_K_M"}).encode()
        self.blobs = {_digest(self.config): self.config, _digest(model): model, _digest(TEMPLATE): TEMPLATE}
        self.manifest = manifest or json.dumps({
            "schemaVersion": 2, "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "config": {"mediaType": "application/vnd.docker.container.image.v1+json", "digest": _digest(self.config),
                       "size": len(self.config)},
            "layers": [{"mediaType": op.MODEL_MEDIA_TYPE, "digest": _digest(model), "size": len(model)},
                       {"mediaType": "application/vnd.ollama.image.template", "digest": _digest(TEMPLATE),
                        "size": len(TEMPLATE)}]}).encode()
        self.corrupt = corrupt
        self.range_ok = range_ok
        self.fail_first = fail_first
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host, path = request.url.host, request.url.path
        if host == "registry.ollama.ai" and path == "/v2/library/tiny/manifests/1b":
            return httpx.Response(200, content=self.manifest)
        if host == "registry.ollama.ai" and "/blobs/" in path:
            return httpx.Response(307, headers={"Location": f"https://cdn.example{path[path.index('/blobs/'):]}"})
        if host == "cdn.example":
            if self.fail_first:
                self.fail_first -= 1
                return httpx.Response(503)
            data = self.blobs[path.rsplit("/", 1)[1]]
            if self.corrupt and data == self.model:
                data = b"GGUF" + b"\0" * (len(data) - 4)
            wanted = request.headers.get("range")
            if wanted and self.range_ok:
                start = int(wanted.split("=")[1].rstrip("-"))
                return httpx.Response(206, content=data[start:])
            return httpx.Response(200, content=data)
        return httpx.Response(404, json={"errors": [{"code": "MANIFEST_UNKNOWN"}]})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler), follow_redirects=True)

    def blob_requests(self) -> list[str]:
        return [r.url.path.rsplit("/", 1)[1] for r in self.requests if r.url.host == "cdn.example"]


def _pull(fake: FakeRegistry, root: Path, events: list[dict[str, Any]] | None = None, **kwargs: Any) -> dict[str, Any]:
    sink = events if events is not None else []
    return op.pull(op.parse_reference("tiny:1b"), root, emit=sink.append, client=fake.client(),
                   sleep=lambda _s: None, **kwargs)


# ----------------------------------------------------------------- names
@pytest.mark.parametrize(("text", "expected"), [
    ("llama3.2", ("registry.ollama.ai", "library", "llama3.2", "latest")),
    ("llama3.2:3b", ("registry.ollama.ai", "library", "llama3.2", "3b")),
    ("someone/model:q4", ("registry.ollama.ai", "someone", "model", "q4")),
    ("hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M",
     ("hf.co", "bartowski", "SmolLM2-135M-Instruct-GGUF", "Q4_K_M")),
    ("https://ollama.com/library/qwen3:4b", ("registry.ollama.ai", "library", "qwen3", "4b")),
])
def test_names_follow_ollama_defaults(text: str, expected: tuple[str, str, str, str]) -> None:
    ref = op.parse_reference(text)
    assert (ref.host, ref.namespace, ref.model, ref.tag) == expected


@pytest.mark.parametrize("text", ["", "../etc:x", "a/../b", "tiny:..", "x/y/z/w", "evil.example/a/b",
                                  "http://registry.ollama.ai/library/x", "bad name", "dotted.ns/model",
                                  "-model", "a\\b", "model:tag/../x"])
def test_unsafe_or_unsupported_names_are_refused(text: str) -> None:
    with pytest.raises(ValueError):
        op.parse_reference(text)


def test_manifest_is_written_where_ollama_reads_it(tmp_path: Path) -> None:
    ref = op.parse_reference("hf.co/user/Repo-GGUF:Q8_0")
    assert ref.manifest_path(tmp_path) == tmp_path / "manifests" / "hf.co" / "user" / "Repo-GGUF" / "Q8_0"
    assert ref.display == "hf.co/user/Repo-GGUF:Q8_0"
    assert op.parse_reference("tiny:1b").display == "tiny:1b"
    assert op.parse_reference("tiny:1b").scan_name == "registry.ollama.ai/library/tiny:1b"


# -------------------------------------------------------------- manifests
@pytest.mark.parametrize("manifest", [
    b"not json", b"[]", json.dumps({"layers": "x"}).encode(),
    json.dumps({"config": {"digest": "sha256:../../x", "size": 1}, "layers": []}).encode(),
    json.dumps({"config": {"digest": "sha256:" + "a" * 64, "size": -1}, "layers": []}).encode(),
    json.dumps({"config": {"digest": "sha256:" + "A" * 64, "size": 1}, "layers": []}).encode(),
    b"{" + b" " * op.MAX_MANIFEST_BYTES + b"}",
])
def test_malformed_manifests_are_refused(manifest: bytes) -> None:
    with pytest.raises(op.PullError) as info:
        op.parse_manifest(manifest)
    assert info.value.code == "BAD_MANIFEST"


def test_manifest_lists_are_reported_as_unsupported() -> None:
    with pytest.raises(op.PullError) as info:
        op.parse_manifest(json.dumps({"schemaVersion": 2, "manifests": []}).encode())
    assert info.value.code == "UNSUPPORTED"


# ------------------------------------------------------------------- pull
def test_pull_lays_out_blobs_and_writes_the_manifest_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeRegistry()
    root = tmp_path / "ollama"
    blobs_before_install: list[list[str]] = []
    real_install, real_write = op.install_layers, op.write_manifest

    def install(*args: Any) -> None:
        blobs_before_install.append(sorted(os.listdir(root / "blobs")) if (root / "blobs").is_dir() else [])
        real_install(*args)

    def write(root_: Path, ref: op.OllamaRef, raw: bytes) -> Path:
        for digest in fake.blobs:  # every layer is in place before Ollama can see the model
            assert (root / "blobs" / digest.replace(":", "-")).is_file()
        return real_write(root_, ref, raw)

    monkeypatch.setattr(op, "install_layers", install)
    monkeypatch.setattr(op, "write_manifest", write)
    events: list[dict[str, Any]] = []
    done = _pull(fake, root, events)

    assert blobs_before_install == [[]]  # nothing in blobs/ while downloading (Ollama prunes unknown blobs)
    manifest = root / "manifests" / "registry.ollama.ai" / "library" / "tiny" / "1b"
    assert manifest.read_bytes() == fake.manifest  # the registry's bytes, unchanged
    for digest, data in fake.blobs.items():
        assert (root / "blobs" / digest.replace(":", "-")).read_bytes() == data
    assert not (root / op.PARTIAL_DIR).exists()
    assert done["type"] == "done" and done["model_blob"] == _digest(fake.model).replace(":", "-")
    kinds = [event["type"] for event in events]
    assert kinds[0] == "plan" and kinds.count("verify") == 3 and kinds.count("file_done") == 3
    plan = events[0]
    assert plan["download_bytes"] == plan["total_bytes"] == sum(len(d) for d in fake.blobs.values())


def test_no_credentials_are_sent_to_the_registry_or_its_cdn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    fake = FakeRegistry()
    _pull(fake, tmp_path / "ollama")
    assert any(r.url.host == "cdn.example" for r in fake.requests)
    for request in fake.requests:
        assert "authorization" not in request.headers
        assert "hf_secret_value" not in str(request.headers)


def test_checksum_mismatch_leaves_nothing_behind(tmp_path: Path) -> None:
    fake = FakeRegistry(corrupt=True)
    root = tmp_path / "ollama"
    events: list[dict[str, Any]] = []
    with pytest.raises(op.PullError) as info:
        _pull(fake, root, events)
    assert info.value.code == "INTEGRITY"
    assert not (root / "manifests").exists()
    assert not (root / "blobs").exists() or not os.listdir(root / "blobs")
    assert not list((root / op.PARTIAL_DIR).glob("*.partial"))  # the bad bytes are gone
    assert {"type": "verify", "file": op.Layer(_digest(fake.model), len(fake.model), op.MODEL_MEDIA_TYPE).label,
            "ok": False} in events


def test_an_interrupted_layer_resumes_with_a_range_request(tmp_path: Path) -> None:
    fake = FakeRegistry()
    root = tmp_path / "ollama"
    ref = op.parse_reference("tiny:1b")
    layer = op.Layer(_digest(fake.model), len(fake.model), op.MODEL_MEDIA_TYPE)
    staged = op.partial_path(root, ref, layer)
    staged.parent.mkdir(parents=True)
    staged.write_bytes(fake.model[:1000])
    _pull(fake, root)
    ranged = [r for r in fake.requests if r.url.host == "cdn.example" and r.url.path.endswith(layer.digest)]
    assert ranged and ranged[0].headers.get("range") == "bytes=1000-"
    assert (root / "blobs" / layer.blob_name).read_bytes() == fake.model


def test_a_server_that_ignores_ranges_still_gives_the_right_file(tmp_path: Path) -> None:
    fake = FakeRegistry(range_ok=False)
    root = tmp_path / "ollama"
    ref = op.parse_reference("tiny:1b")
    layer = op.Layer(_digest(fake.model), len(fake.model), op.MODEL_MEDIA_TYPE)
    op.partial_path(root, ref, layer).parent.mkdir(parents=True)
    op.partial_path(root, ref, layer).write_bytes(fake.model[:1000])
    _pull(fake, root)
    assert (root / "blobs" / layer.blob_name).read_bytes() == fake.model


def test_layers_ollama_already_has_are_not_downloaded_again(tmp_path: Path) -> None:
    fake = FakeRegistry()
    root = tmp_path / "ollama"
    (root / "blobs").mkdir(parents=True)
    shared = root / "blobs" / _digest(fake.model).replace(":", "-")
    shared.write_bytes(fake.model)
    events: list[dict[str, Any]] = []
    _pull(fake, root, events)
    assert _digest(fake.model) not in fake.blob_requests()
    cached = {f["name"]: f["cached"] for f in events[0]["files"]}
    assert sum(cached.values()) == 1 and events[0]["download_bytes"] == len(fake.config) + len(TEMPLATE)


def test_verified_layers_of_a_paused_pull_are_kept_for_the_next_run(tmp_path: Path) -> None:
    root = tmp_path / "ollama"
    ref = op.parse_reference("tiny:1b")
    fake = FakeRegistry()
    _raw, _data, layers = op.fetch_manifest(fake.client(), ref)
    model = op.model_layer(layers)
    assert model is not None
    op.download_layer(fake.client(), ref, model, root, retries=0, emit=lambda _e: None)  # then "paused"
    assert op.is_ready(root, ref, model) and not (root / "blobs").exists()
    second = FakeRegistry()
    _pull(second, root)
    assert _digest(second.model) not in second.blob_requests()
    assert (root / "blobs" / model.blob_name).is_file()


def test_transient_server_errors_are_retried(tmp_path: Path) -> None:
    fake = FakeRegistry(fail_first=2)
    events: list[dict[str, Any]] = []
    _pull(fake, tmp_path / "ollama", events, retries=3)
    assert sum(event["type"] == "retry" for event in events) == 2


def test_a_missing_model_is_reported_clearly(tmp_path: Path) -> None:
    fake = FakeRegistry()
    with pytest.raises(op.PullError) as info:
        op.pull(op.parse_reference("nothing:here"), tmp_path, emit=lambda _e: None, client=fake.client())
    assert info.value.code == "NOT_FOUND" and "nothing:here" in info.value.message


def test_too_little_disk_space_is_refused_before_downloading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(op, "free_bytes", lambda _path: 10)
    fake = FakeRegistry()
    with pytest.raises(op.PullError) as info:
        _pull(fake, tmp_path / "ollama")
    assert info.value.code == "DISK_FULL" and not fake.blob_requests()


def test_describe_reports_size_format_and_what_is_installed(tmp_path: Path) -> None:
    fake = FakeRegistry()
    root = tmp_path / "ollama"
    info = op.describe("tiny:1b", root=root, client=fake.client())
    assert info["quantization"] == "Q4_K_M" and info["family"] == "llama" and info["gguf"]
    assert not info["installed"] and info["download_bytes"] == info["total_bytes"]
    _pull(FakeRegistry(), root)
    again = op.describe("tiny:1b", root=root, client=FakeRegistry().client())
    assert again["installed"] and again["download_bytes"] == 0


def test_child_reports_bad_names_as_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = op.main(SimpleNamespace(repo_id="../x", models_dir=None, retries=1))
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 1 and line["type"] == "error" and line["code"] == "BAD_REQUEST"


def test_cli_routes_ollama_downloads() -> None:
    from noelle.__main__ import build_parser

    args = build_parser().parse_args(["download", "--source", "ollama", "tiny:1b", "--models-dir", "/m"])
    assert (args.source, args.repo_id, args.models_dir) == ("ollama", "tiny:1b", "/m")
    assert build_parser().parse_args(["download", "org/repo"]).source == "hf"


def test_abandoned_staging_files_are_swept_but_queued_ones_kept(tmp_path: Path) -> None:
    root = tmp_path / "ollama"
    folder = root / op.PARTIAL_DIR
    folder.mkdir(parents=True)
    old = time.time() - 3 * 86400
    keep = folder / ("sha256-" + "a" * 64 + ".keeptag000.partial")
    orphan = folder / ("sha256-" + "b" * 64 + ".orphan0000.ready")
    fresh = folder / ("sha256-" + "c" * 64 + ".orphan0000.partial")
    unrelated = folder / "notes.txt"
    for path in (keep, orphan, fresh, unrelated):
        path.write_bytes(b"x")
    for path in (keep, orphan, unrelated):
        os.utime(path, (old, old))
    assert op.sweep_orphans(root, {"keeptag000"}) == 1
    assert keep.exists() and fresh.exists() and unrelated.exists() and not orphan.exists()


# ------------------------------------------------------- scanner helpers
def test_split_models_and_projectors_are_not_separate_models(tmp_path: Path) -> None:
    names = ["M-Q8_0-00001-of-00002.gguf", "M-Q8_0-00002-of-00002.gguf", "mmproj-M-f16.gguf", "M-Q4_K_M.gguf"]
    assert [n for n in names if external_models.is_primary_gguf(n)] == ["M-Q8_0-00001-of-00002.gguf", "M-Q4_K_M.gguf"]
    assert external_models.gguf_parts(names[0], names) == names[:2]
    assert external_models.gguf_parts("M-Q4_K_M.gguf", names) == ["M-Q4_K_M.gguf"]
    assert external_models.quant_from_name(names[0]) == "Q8_0"
    folder = tmp_path / "lm" / "pub" / "M-GGUF"
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_bytes(b"GGUF")
    assert sorted(m.name for m in external_models.scan_lmstudio(tmp_path / "lm")) == [
        "pub/M-GGUF/M-Q4_K_M", "pub/M-GGUF/M-Q8_0-00001-of-00002"]


def test_ollama_scan_reads_the_quantization_from_the_config_blob(tmp_path: Path) -> None:
    root = tmp_path / "ollama"
    _pull(FakeRegistry(), root)
    [model] = external_models.scan_ollama(root)
    assert model.name == "registry.ollama.ai/library/tiny:1b" and model.quant == "Q4_K_M"


# ------------------------------------------------------- download manager
@pytest.fixture()
def manager(qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DownloadManager:
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (500 * GB, 1000 * GB))
    settings = Settings(tmp_path / "s.json")
    settings.set("library.lmstudio_path", str(tmp_path / "lmstudio"))
    return DownloadManager(settings, ModelRegistry(tmp_path / "r.db"))


class _Signal:
    def connect(self, *_args: Any) -> None:
        pass


class FakeProcess:
    """Records what the manager would start, without starting anything."""

    instances: list[FakeProcess] = []

    def __init__(self, _parent: Any = None) -> None:
        self.env: Any = None
        self.program = ""
        self.args: list[str] = []
        self.readyReadStandardOutput = self.readyReadStandardError = self.finished = self.errorOccurred = _Signal()
        FakeProcess.instances.append(self)

    def setProcessEnvironment(self, env: Any) -> None:  # noqa: N802
        self.env = env

    def setProgram(self, program: str) -> None:  # noqa: N802
        self.program = program

    def setArguments(self, args: list[str]) -> None:  # noqa: N802
        self.args = list(args)

    def start(self) -> None:
        pass

    def state(self) -> QProcess.ProcessState:
        return QProcess.ProcessState.Running


def test_ollama_child_gets_no_token_and_the_right_folder(manager: DownloadManager,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    FakeProcess.instances.clear()
    monkeypatch.setattr(dm, "QProcess", FakeProcess)
    monkeypatch.setattr(dm.hf_client, "get_token", lambda: "hf_secret_value")
    monkeypatch.setenv("HF_TOKEN", "hf_from_environment")
    job = manager.start_ollama("tiny:1b")
    assert job.repo_id == "ollama:tiny:1b" and job.local_dir == os.environ["OLLAMA_MODELS"]
    [process] = FakeProcess.instances
    args = process.args[process.args.index("download"):]
    assert args[:6] == ["download", "tiny:1b", "--source", "ollama", "--models-dir", os.environ["OLLAMA_MODELS"]]
    assert not process.env.contains("HF_TOKEN")
    assert "hf_secret_value" not in " ".join(process.args)
    assert job.display_name == "tiny:1b (Ollama)"


def test_lmstudio_job_downloads_only_the_chosen_files_into_its_folder(manager: DownloadManager, tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    FakeProcess.instances.clear()
    monkeypatch.setattr(dm, "QProcess", FakeProcess)
    monkeypatch.setattr(dm.hf_client, "get_token", lambda: "hf_secret_value")
    summary = SimpleNamespace(id="pub/Tiny-GGUF", siblings=[{"name": "Tiny-Q4_K_M.gguf", "size": 10},
                                                           {"name": "mmproj-Tiny-f16.gguf", "size": 5}])
    job = manager.start_lmstudio("pub/Tiny-GGUF", ["Tiny-Q4_K_M.gguf", "mmproj-Tiny-f16.gguf"], summary=summary)
    assert job.repo_id == "lmstudio:pub/Tiny-GGUF/Tiny-Q4_K_M.gguf"
    assert job.local_dir == str(tmp_path / "lmstudio" / "pub" / "Tiny-GGUF") and job.estimate_bytes == 15
    [process] = FakeProcess.instances
    args = process.args[process.args.index("download"):]
    assert args[1] == "pub/Tiny-GGUF" and "--source" not in args
    assert args[args.index("--local-dir") + 1] == job.local_dir
    assert [args[i + 1] for i, a in enumerate(args) if a == "--include"] == ["Tiny-Q4_K_M.gguf", "mmproj-Tiny-f16.gguf"]
    assert process.env.value("HF_TOKEN") == "hf_secret_value" and "hf_secret_value" not in " ".join(process.args)
    assert manager.job("pub/Tiny-GGUF") is None  # the same repo in the Hub cache would be a separate job


@pytest.mark.parametrize("repo_id, files", [("pub/../x", ["a.gguf"]), ("noslash", ["a.gguf"]),
                                             ("pub/x", ["../a.gguf"]), ("pub/x", ["/abs/a.gguf"]),
                                             ("pub/x", ["C:/a.gguf"]), ("pub/x", ["dir\\..\\a.gguf"]),
                                             ("pub/x", ["a.gguf", "config.json"]), ("pub/x", ["config.json"])])
def test_lmstudio_refuses_unsafe_requests(manager: DownloadManager, repo_id: str, files: list[str]) -> None:
    with pytest.raises(ValueError):
        manager.start_lmstudio(repo_id, files)


def test_finished_downloads_are_registered_like_the_scanner_would(manager: DownloadManager, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(manager, "_launch", lambda job: False)
    _pull(FakeRegistry(), Path(os.environ["OLLAMA_MODELS"]))
    job = manager.start_ollama("tiny:1b")
    manager._apply(job.repo_id, {"type": "done", "path": "x", "files": [], "total_bytes": 1})
    [scanned] = external_models.scan_ollama()
    assert job.status == "done" and manager.registry.get_model(scanned.repo_id) is not None

    job = manager.start_lmstudio("pub/Tiny-GGUF", ["Tiny-Q4_K_M.gguf", "mmproj-Tiny-f16.gguf"])
    folder = Path(job.local_dir or "")
    folder.mkdir(parents=True)
    (folder / "Tiny-Q4_K_M.gguf").write_bytes(b"GGUF")
    (folder / "mmproj-Tiny-f16.gguf").write_bytes(b"GGUF")
    manager._apply(job.repo_id, {"type": "done", "path": str(folder), "files": [], "total_bytes": 8})
    ids = [m.repo_id for m in external_models.scan_lmstudio(tmp_path / "lmstudio")]
    assert job.status == "done" and ids == ["lmstudio--pub--Tiny-GGUF--Tiny-Q4_K_M"]
    record = manager.registry.get_model(ids[0])
    assert record is not None and record.gguf_file == "Tiny-Q4_K_M.gguf"
    assert record.metadata.get("external") == "lmstudio"


def test_a_download_that_cannot_be_found_after_finishing_says_so(manager: DownloadManager,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(manager, "_launch", lambda job: False)
    job = manager.start_ollama("tiny:1b")  # "done", but nothing on disk
    manager._apply(job.repo_id, {"type": "done", "path": "x", "files": [], "total_bytes": 1})
    assert job.status == "error" and job.error_code == "REGISTRY_WRITE"


def test_cancelling_an_ollama_download_removes_its_staged_layers(manager: DownloadManager,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(manager, "_launch", lambda job: False)
    job = manager.start_ollama("tiny:1b")
    ref = op.parse_reference("tiny:1b")
    layer = op.Layer("sha256:" + "d" * 64, 10, op.MODEL_MEDIA_TYPE)
    staged = op.partial_path(Path(job.local_dir or ""), ref, layer)
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"12345")
    manager.pause(job.repo_id)
    assert staged.exists()  # paused: kept for resuming
    manager.cancel(job.repo_id)
    assert not staged.exists()


def test_queue_keeps_the_source_and_folder_and_drops_tampered_entries(qapp: Any, tmp_path: Path,
                                                                       manager: DownloadManager,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(manager, "_launch", lambda job: False)
    manager.start_ollama("tiny:1b")
    manager.start_lmstudio("pub/Tiny-GGUF", ["Tiny-Q4_K_M.gguf"])
    manager.pause("ollama:tiny:1b")
    manager.pause("lmstudio:pub/Tiny-GGUF/Tiny-Q4_K_M.gguf")
    saved = json.loads(dm.queue_path().read_text(encoding="utf-8"))
    by_key = {entry["repo_id"]: entry for entry in saved["jobs"]}
    assert by_key["ollama:tiny:1b"]["source"] == "ollama"
    saved["jobs"] += [
        {"repo_id": "ollama:../x", "source": "ollama", "remote": "../x", "local_dir": "/tmp/x"},
        {"repo_id": "ollama:tiny:2b", "source": "ollama", "remote": "tiny:2b", "local_dir": "relative/dir"},
        {"repo_id": "lmstudio:a/b/c.gguf", "source": "lmstudio", "remote": "other/repo", "local_dir": "/tmp/x"},
        {"repo_id": "x", "source": "ftp"},
    ]
    dm.queue_path().write_text(json.dumps(saved), encoding="utf-8")

    second = DownloadManager(manager.settings, manager.registry)
    assert sorted(second.jobs) == ["lmstudio:pub/Tiny-GGUF/Tiny-Q4_K_M.gguf", "ollama:tiny:1b"]
    ollama = second.jobs["ollama:tiny:1b"]
    assert (ollama.source, ollama.remote, ollama.local_dir) == ("ollama", "tiny:1b", os.environ["OLLAMA_MODELS"])
    lm = second.jobs["lmstudio:pub/Tiny-GGUF/Tiny-Q4_K_M.gguf"]
    assert lm.source == "lmstudio" and lm.include == ["Tiny-Q4_K_M.gguf"] and lm.local_dir == str(
        tmp_path / "lmstudio" / "pub" / "Tiny-GGUF")
    launched: list[DownloadJob] = []
    monkeypatch.setattr(second, "_launch", lambda job: launched.append(job) or True)
    second.resume("ollama:tiny:1b")
    assert launched and launched[0].source == "ollama" and launched[0].remote == "tiny:1b"


def test_disk_check_counts_only_downloads_on_the_same_disk(manager: DownloadManager, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    lmstudio_device = {"id": 1}
    monkeypatch.setattr(dm, "_device", lambda path: lmstudio_device["id"]
                        if Path(path).is_relative_to(tmp_path / "lmstudio") else 2)
    monkeypatch.setattr(dm, "_disk_usage", lambda _target: (60 * GB, 1000 * GB))
    other = DownloadJob(repo_id="org/big", status="downloading", estimate_bytes=55 * GB)
    manager.jobs["org/big"] = other
    manager._processes["org/big"] = FakeProcess()  # type: ignore[assignment]
    job = DownloadJob(repo_id="lmstudio:pub/x/y.gguf", source="lmstudio", remote="pub/x",
                      local_dir=str(tmp_path / "lmstudio" / "pub" / "x"), include=["y.gguf"], estimate_bytes=10 * GB)
    assert manager.disk_problem(job) is None  # the 55 GB download is on another disk
    lmstudio_device["id"] = 2
    problem = manager.disk_problem(job)
    assert problem and "pub/x · y.gguf (LM Studio)" in problem
    manager._processes.clear()


# ------------------------------------------------------------------ dialog
def test_dialog_checks_names_and_builds_lmstudio_file_sets(qapp: Any, manager: DownloadManager,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.ui.widgets import external_download_dialog as edd

    toasts: list[str] = []
    ctx = SimpleNamespace(downloads=manager, toast=lambda text, *_a: toasts.append(text))
    dialog = edd.ExternalDownloadDialog(ctx)
    dialog.ollama_name.setText("../x")
    assert not dialog.ollama_download_btn.isEnabled() and dialog.ollama_status.text()
    dialog.ollama_name.setText("llama3.2:3b")
    assert dialog.ollama_download_btn.isEnabled()

    started: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(manager, "start_lmstudio",
                        lambda repo, files, summary=None: started.append((repo, files)) or SimpleNamespace(
                            display_name=repo))
    summary = SimpleNamespace(id="pub/M-GGUF", gated=False, siblings=[
        {"name": "M-Q8_0-00001-of-00002.gguf", "size": 6}, {"name": "M-Q8_0-00002-of-00002.gguf", "size": 6},
        {"name": "M-Q4_K_M.gguf", "size": 7}, {"name": "mmproj-M-f16.gguf", "size": 2},
        {"name": "mmproj-M-q8.gguf", "size": 1}, {"name": "README.md", "size": 1}])
    dialog._show_repo(summary)
    assert dialog.lm_files.topLevelItemCount() == 2 and not dialog.lm_projector.isHidden()
    assert dialog._selected_choice()["file"] == "M-Q4_K_M.gguf"  # Q4_K_M is the default choice
    dialog._lm_download()
    assert started[-1] == ("pub/M-GGUF", ["M-Q4_K_M.gguf", "mmproj-M-f16.gguf"])
    dialog.lm_files.setCurrentItem(dialog.lm_files.topLevelItem(1))
    dialog.lm_projector.setChecked(False)
    dialog._lm_download()
    assert started[-1] == ("pub/M-GGUF", ["M-Q8_0-00001-of-00002.gguf", "M-Q8_0-00002-of-00002.gguf"])
    choices = edd.gguf_choices(summary.siblings)
    assert [(c["quant"], c["size"]) for c in choices] == [("Q4_K_M", 7), ("Q8_0", 12)]
    dialog.deleteLater()


# --------------------------------------------- Ollama's current store and layout details
def _v2_link(root: Path, host: str, name: str, tag: str, manifest: bytes) -> Path:
    """What a current Ollama writes: the manifest as a blob, linked from manifests-v2/."""
    blob = root / "blobs" / _digest(manifest).replace(":", "-")
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(manifest)
    link = root / "manifests-v2" / host / "library" / name / tag
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(blob)
    except OSError:  # Windows without symlink rights: Ollama falls back to a copy as well
        link.write_bytes(manifest)
    return link


def test_models_pulled_by_a_current_ollama_are_found(tmp_path: Path) -> None:
    root = tmp_path / "ollama"
    fake = FakeRegistry()
    for digest, data in fake.blobs.items():
        (root / "blobs").mkdir(parents=True, exist_ok=True)
        (root / "blobs" / digest.replace(":", "-")).write_bytes(data)
    _v2_link(root, "ollama.com", "tiny", "1b", fake.manifest)
    listing = json.dumps({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
                          "manifests": [{"digest": _digest(fake.manifest), "size": len(fake.manifest)}]}).encode()
    _v2_link(root, "ollama.com", "tiny", "list", listing)
    found = {m.name: m for m in external_models.scan_ollama(root)}
    assert set(found) == {"registry.ollama.ai/library/tiny:1b", "registry.ollama.ai/library/tiny:list"}
    assert found["registry.ollama.ai/library/tiny:1b"].gguf_file == _digest(fake.model).replace(":", "-")
    assert found["registry.ollama.ai/library/tiny:1b"].quant == "Q4_K_M"
    assert op.parse_reference("tiny:1b").installed(root)
    _pull(FakeRegistry(), root)  # the same model in Noelle's (legacy) layout as well: still one entry
    assert [m.name for m in external_models.scan_ollama(root)].count("registry.ollama.ai/library/tiny:1b") == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_manifest_is_readable_by_an_ollama_service_user(tmp_path: Path) -> None:
    root = tmp_path / "ollama"
    _pull(FakeRegistry(), root)
    manifest = op.parse_reference("tiny:1b").manifest_path(root)
    assert manifest.stat().st_mode & 0o777 == 0o644


def test_split_quant_in_a_subfolder_is_registered(manager: DownloadManager, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(manager, "_launch", lambda job: False)
    parts = ["Q8_0/M-Q8_0-00001-of-00002.gguf", "Q8_0/M-Q8_0-00002-of-00002.gguf"]
    job = manager.start_lmstudio("pub/M-GGUF", parts)
    for part in parts:
        target = Path(job.local_dir or "") / part
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"GGUF")
    manager._apply(job.repo_id, {"type": "done", "path": job.local_dir, "files": parts, "total_bytes": 8})
    assert job.status == "done", job.error
    assert manager.registry.get_model("lmstudio--pub--M-GGUF--Q8_0--M-Q8_0-00001-of-00002") is not None
