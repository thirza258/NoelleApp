"""CLI: ``noelle eval --workflow``, ``noelle workflow run --dataset`` (batch) and ``workflow test-gen``."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from noelle.providers.base import NodeResponse, ProviderCapabilities, TelemetryRecord
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import create_node


class EchoProvider:
    """Answers "<prompt> -> 42" so rows expecting 42 pass and others fail."""

    def __init__(self, provider_id: str, local: bool) -> None:
        self.id = provider_id
        self.name = provider_id
        self.is_local = local
        self.calls = 0

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider_id=self.id, display_name=self.name, is_local=self.is_local,
                                    modalities={"llm"})

    def estimate_cost(self, _request: Any) -> float:
        return 0.0

    def execute(self, request: Any) -> NodeResponse:
        self.calls += 1
        return NodeResponse(output=f"{request.prompt} -> 42",
                            telemetry=TelemetryRecord(latency_ms=3.0, cost_usd=0.0 if self.is_local else 0.002,
                                                      input_tokens=5, output_tokens=2),
                            provider_id=self.id, model_id=request.model)


@pytest.fixture()
def providers(monkeypatch: pytest.MonkeyPatch) -> dict[str, EchoProvider]:
    from noelle.providers import registry as reg

    reg.ensure_default_providers()
    fakes = {"local": EchoProvider("local", True), "fakecloud": EchoProvider("fakecloud", False)}
    for key, provider in fakes.items():
        monkeypatch.setitem(reg._registry, key, provider)
    return fakes


def _manifest(tmp_path: Path, provider: str = "local", privacy: PrivacyMode = PrivacyMode.HYBRID) -> Path:
    graph = WorkflowGraph(id="wf-cli", name="CLI replay", privacy_mode=privacy)
    graph.add_node(create_node("input", "in_1", parameters={"value": "unused"}))
    graph.add_node(create_node("llm", "llm_1", provider_id=provider, model_id="m"))
    graph.connect("in_1", "output", "llm_1", "prompt")
    path = tmp_path / "workflow.json"
    path.write_text(graph.to_json(), encoding="utf-8")
    return path


def _dataset(tmp_path: Path) -> Path:
    rows = [{"id": "a", "text": "six times seven", "expected": "42", "scoring": "numeric"},
            {"id": "b", "text": "answer", "expected": "41", "scoring": {"type": "numeric"}},
            {"id": "c", "text": "no expectation"}]
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _main(argv: list[str]) -> int:
    from noelle.__main__ import main

    return main(argv)


# ------------------------------------------------------------------ eval --workflow
def test_eval_workflow_end_to_end(providers: dict[str, EchoProvider], tmp_path: Path,
                                  isolated_noelle_home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json, out_md = tmp_path / "out.json", tmp_path / "out.md"
    code = _main(["eval", "--workflow", str(_manifest(tmp_path)), "--dataset", str(_dataset(tmp_path)),
                  "--json", str(out_json), "--markdown", str(out_md), "-t", "pass_rate>=0.5", "-t", "errors<=0"])
    assert code == 0, capsys.readouterr().err
    assert providers["local"].calls == 3
    reports = json.loads(out_json.read_text(encoding="utf-8"))
    summary = reports[0]["summary"]
    assert summary["pass_rate"] == pytest.approx(0.5) and summary["scored"] == 2
    assert reports[0]["cases"][0]["output_text"] == "six times seven -> 42"
    markdown = out_md.read_text(encoding="utf-8")
    assert "Latency p50" in markdown and "Latency p95" in markdown and "Energy" in markdown
    db = isolated_noelle_home / "workflow_runs.db"
    assert db.is_file()
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT status, completed_cases FROM runs").fetchall() == [("finished", 3)]
        assert conn.execute("SELECT COUNT(*) FROM node_telemetry").fetchone()[0] == 3
    finally:
        conn.close()
    assert "All checks passed." in capsys.readouterr().err


def test_eval_workflow_threshold_failure_and_no_save(providers: dict[str, EchoProvider], tmp_path: Path,
                                                     isolated_noelle_home: Path,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    code = _main(["eval", "--workflow", str(_manifest(tmp_path)), "--dataset", str(_dataset(tmp_path)),
                  "--no-save", "-t", "accuracy>=0.9"])
    assert code == 1
    err = capsys.readouterr().err
    assert "FAILED checks" in err and "pass_rate" in err
    assert not (isolated_noelle_home / "workflow_runs.db").exists()


def test_eval_workflow_requires_cloud_consent(providers: dict[str, EchoProvider], tmp_path: Path,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _manifest(tmp_path, provider="fakecloud")
    code = _main(["eval", "--workflow", str(manifest), "--dataset", str(_dataset(tmp_path)), "--no-save"])
    assert code == 2
    assert "--allow-cloud" in capsys.readouterr().err
    assert providers["fakecloud"].calls == 0
    code = _main(["eval", "--workflow", str(manifest), "--dataset", str(_dataset(tmp_path)), "--no-save",
                  "--allow-cloud", "--rate-limit", "fakecloud=6000"])
    assert code == 0
    assert providers["fakecloud"].calls == 3


def test_eval_without_workflow_keeps_model_mode(capsys: pytest.CaptureFixture[str]) -> None:
    assert _main(["eval"]) == 2
    assert "Give at least one --model" in capsys.readouterr().err
    assert _main(["eval", "--list-datasets"]) == 0
    assert "builtin:" in capsys.readouterr().out


def test_eval_workflow_baseline_regression(providers: dict[str, EchoProvider], tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    dataset = _dataset(tmp_path)
    baseline.write_text(json.dumps([{"status": "finished", "summary": {"dataset": str(dataset),
                                                                        "metrics": {"pass_rate": 1.0}}}]),
                        encoding="utf-8")
    code = _main(["eval", "--workflow", str(_manifest(tmp_path)), "--dataset", str(dataset), "--no-save",
                  "--baseline", str(baseline)])
    assert code == 1  # 0.5 vs 1.0 is a 50 % regression


# --------------------------------------------------------------- workflow run
def test_workflow_run_dataset_uses_batch(providers: dict[str, EchoProvider], tmp_path: Path,
                                         isolated_noelle_home: Path) -> None:
    report_md, output = tmp_path / "summary.md", tmp_path / "results.json"
    code = _main(["workflow", "run", str(_manifest(tmp_path)), "--dataset", str(_dataset(tmp_path)),
                  "--no-db", "--report-md", str(report_md), "-o", str(output), "--rate-limit", "120"])
    assert code == 0
    assert "Total cost" in report_md.read_text(encoding="utf-8")
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["summary"]["options"]["default_rate_limit"] == 120.0
    assert [c["case_id"] for c in data["cases"]] == ["a", "b", "c"]
    assert not (isolated_noelle_home / "workflow_runs.db").exists()


def test_workflow_run_dataset_refuses_cloud_without_consent(providers: dict[str, EchoProvider], tmp_path: Path,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _manifest(tmp_path, provider="fakecloud", privacy=PrivacyMode.CLOUD_ONLY)
    assert _main(["workflow", "run", str(manifest), "--dataset", str(_dataset(tmp_path)), "--no-db"]) == 1
    assert "--allow-cloud" in capsys.readouterr().err
    assert providers["fakecloud"].calls == 0


def test_consent_denied_and_local_only_nodes_exit_1(providers: dict[str, EchoProvider], tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    from noelle.workflow import cli
    from noelle.workflow.runner import WorkflowResult

    class DenyingRunner:
        def execute(self, graph: Any, initial_inputs: Any = None, consent_given: bool = False) -> Any:
            result = WorkflowResult(workflow_id=graph.id, workflow_name=graph.name, is_success=False,
                                    total_latency_ms=1.0, total_cost_usd=0.0, total_tokens=0,
                                    error_message="consent denied for 'llm_1'")
            result.error_code = "CONSENT_DENIED"
            return result

    manifest = _manifest(tmp_path, provider="fakecloud")
    monkeypatch.setattr(cli, "WorkflowRunner", DenyingRunner)
    assert _main(["workflow", "run", str(manifest), "--dataset", str(_dataset(tmp_path)), "--allow-cloud",
                  "--no-db"]) == 1
    assert "denied" in capsys.readouterr().err
    assert _main(["workflow", "run", str(manifest), "--input", "hi", "--allow-cloud"]) == 1
    assert "denied" in capsys.readouterr().err

    graph = WorkflowGraph(id="wf", privacy_mode=PrivacyMode.HYBRID)
    graph.add_node(create_node("input", "in_1"))
    graph.add_node(create_node("llm", "llm_1", provider_id="fakecloud", parameters={"local_only": True}))
    graph.connect("in_1", "output", "llm_1", "prompt")
    flagged = tmp_path / "flagged.json"
    flagged.write_text(graph.to_json(), encoding="utf-8")
    assert _main(["workflow", "run", str(flagged), "--dataset", str(_dataset(tmp_path)), "--allow-cloud",
                  "--no-db"]) == 1
    assert "local-only" in capsys.readouterr().err
    assert providers["fakecloud"].calls == 0


def test_single_input_reaches_the_input_node(providers: dict[str, EchoProvider], tmp_path: Path,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    assert _main(["workflow", "run", str(_manifest(tmp_path)), "--input", "hello there"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["node_outputs"]["llm_1"]["text"] == "hello there -> 42"


def test_cli_local_provider_only_replaces_unconnected_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.providers import registry as reg
    from noelle.providers.local_provider import LocalProvider
    from noelle.workflow import cli

    reg.ensure_default_providers()
    default = LocalProvider()
    monkeypatch.setitem(reg._registry, "local", default)
    graph = WorkflowGraph()
    graph.add_node(create_node("input", "in_1"))
    assert cli.install_cli_local_provider(graph) is None  # input nodes need no runtime
    graph.add_node(create_node("llm", "llm_1", provider_id="local"))
    installed = cli.install_cli_local_provider(graph)
    assert installed is not None and reg._registry["local"] is not default
    assert reg._registry["local"]._auto_spawn is True
    cli.restore_cli_local_provider(installed)
    assert reg._registry["local"] is default
    connected = LocalProvider(endpoint="tcp://127.0.0.1:1")
    monkeypatch.setitem(reg._registry, "local", connected)
    assert cli.install_cli_local_provider(graph) is None


# --------------------------------------------------------------- test-gen
def test_test_gen_llm_and_rag_are_seeded(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for target in (first, second):
        assert _main(["workflow", "test-gen", "--modality", "llm", "--count", "6", "--seed", "7", "--lang", "en",
                      "-o", str(target)]) == 0
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6 and all({"text", "expected", "scoring"} <= set(r) for r in rows)
    capsys.readouterr()
    assert _main(["workflow", "test-gen", "--modality", "rag", "--count", "4", "--seed", "1", "--lang", "en"]) == 0
    rag = json.loads(capsys.readouterr().out)
    assert len(rag) == 4 and all(r["documents"] and r["expected"] for r in rag)
    assert _main(["workflow", "test-gen", "--modality", "stt", "--count", "3"]) == 0
    stt = json.loads(capsys.readouterr().out)
    assert {r["category"] for r in stt} <= {"numbers", "jargon", "code_switching"}
    assert _main(["workflow", "test-gen", "--modality", "llm", "--category", "poetry"]) == 1
