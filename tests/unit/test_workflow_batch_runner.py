"""Batch workflow replay: rate limiting, 429 backoff, local VRAM safety, SQLite artifacts, summaries."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from noelle.providers.base import NodeResponse, ProviderCapabilities, TelemetryRecord
from noelle.runtime.power import EnergySample
from noelle.workflow import batch
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import create_node
from noelle.workflow.runner import PrivacyViolationError
from noelle.workflow.store import SCHEMA_VERSION, WorkflowRunStore, WorkflowStoreError

RATE_LIMIT_ERROR = "Client error '429 Too Many Requests' for url 'https://api.example.test/v1/chat/completions'"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Probe:
    """Counts how many calls are inside a provider at the same time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.calls = 0

    def __enter__(self) -> None:
        with self._lock:
            self.active += 1
            self.calls += 1
            self.max_active = max(self.max_active, self.active)

    def __exit__(self, *_exc: Any) -> None:
        with self._lock:
            self.active -= 1


class FakeProvider:
    def __init__(self, provider_id: str, *, local: bool, clock: FakeClock | None = None, failures: int = 0,
                 error: str = RATE_LIMIT_ERROR, pause_s: float = 0.0, cost_known: bool = True) -> None:
        self.id = provider_id
        self.name = f"Fake {provider_id}"
        self.is_local = local
        self.clock = clock
        self.failures = failures
        self.error = error
        self.pause_s = pause_s
        self.cost_known = cost_known
        self.probe = Probe()
        self.dispatch_times: list[float] = []
        self.prompts: list[str] = []

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider_id=self.id, display_name=self.name, is_local=self.is_local,
                                    modalities={"llm", "embedding", "stt", "tts", "vision"})

    def estimate_cost(self, _request: Any) -> float:
        return 0.0

    def execute(self, request: Any) -> NodeResponse:
        with self.probe:
            if self.clock is not None:
                self.dispatch_times.append(self.clock())
            self.prompts.append(request.prompt)
            if self.pause_s:
                time.sleep(self.pause_s)  # widens the window in which overlapping calls would be seen
            if self.failures > 0:
                self.failures -= 1
                return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=1.0), provider_id=self.id,
                                    model_id=request.model, is_error=True, error_message=self.error)
            cost = 0.0 if self.is_local else 0.001
            return NodeResponse(output=f"{self.id}:{request.prompt}",
                                telemetry=TelemetryRecord(latency_ms=2.0, cost_usd=cost, input_tokens=3,
                                                          output_tokens=4, cost_known=self.cost_known),
                                provider_id=self.id, model_id=request.model or self.id)


class FakeMonitor:
    """Power monitor double: every span is 0.5 Wh measured at 90 W."""

    def __init__(self) -> None:
        self.spans = 0

    def start(self) -> Any:
        monitor = self

        class Meter:
            def stop(self) -> EnergySample:
                monitor.spans += 1
                return EnergySample(0.5, 90.0, 20.0, "measured", ("rapl",))

        return Meter()


@pytest.fixture()
def registry(monkeypatch: pytest.MonkeyPatch) -> Any:
    from noelle.providers import registry as reg

    reg.ensure_default_providers()

    def install(provider: FakeProvider) -> FakeProvider:
        monkeypatch.setitem(reg._registry, provider.id, provider)
        return provider

    return install


def _graph(*providers: str, privacy: PrivacyMode = PrivacyMode.HYBRID) -> WorkflowGraph:
    graph = WorkflowGraph(id="wf-batch", name="Batch test", privacy_mode=privacy)
    graph.add_node(create_node("input", "in_1", parameters={"value": "static manifest input"}))
    previous, port = "in_1", "output"
    for index, provider in enumerate(providers, start=1):
        node_id = f"llm_{index}"
        graph.add_node(create_node("llm", node_id, provider_id=provider, model_id=f"{provider}-model"))
        graph.connect(previous, port, node_id, "prompt")
        previous, port = node_id, "text"
    return graph


def _rows(count: int, **extra: Any) -> list[dict[str, Any]]:
    return [{"id": f"case-{i}", "text": f"question {i}", **extra} for i in range(count)]


# ------------------------------------------------------------------ rate limiting
def test_token_bucket_spaces_requests_with_fake_clock() -> None:
    clock = FakeClock()
    bucket = batch.TokenBucket(60.0, burst=1, clock=clock)
    limiter_waits = []
    for _ in range(5):
        wait = bucket.reserve()
        limiter_waits.append(wait)
        clock.sleep(wait)
    assert limiter_waits[0] == 0.0
    assert all(w == pytest.approx(1.0) for w in limiter_waits[1:])
    burst = batch.TokenBucket(30.0, burst=3, clock=clock)
    assert [burst.reserve() for _ in range(4)] == [0.0, 0.0, 0.0, pytest.approx(2.0)]


def test_batch_enforces_cloud_rate_limit(registry: Any) -> None:
    clock = FakeClock()
    cloud = registry(FakeProvider("fakecloud", local=False, clock=clock))
    options = batch.BatchOptions(consent=True, rate_limits={"fakecloud": 30.0}, default_rate_limit=None,
                                 measure_energy=False)
    report = batch.BatchRunner(_graph("fakecloud"), _rows(6), options, clock=clock, sleep=clock.sleep).run()
    assert report.status == "finished"
    assert len(cloud.dispatch_times) == 6
    gaps = [b - a for a, b in zip(cloud.dispatch_times, cloud.dispatch_times[1:])]
    assert all(gap >= 2.0 - 1e-9 for gap in gaps), gaps  # 30 requests/minute = one every 2 s
    assert sum(clock.sleeps) == pytest.approx(10.0)
    assert all(c.wait_ms >= 0 for c in report.cases)


def test_rate_limit_error_backs_off_then_succeeds(registry: Any) -> None:
    clock = FakeClock()
    cloud = registry(FakeProvider("fakecloud", local=False, clock=clock, failures=2))
    options = batch.BatchOptions(consent=True, default_rate_limit=None, measure_energy=False,
                                 retry=batch.RetryPolicy(max_attempts=4, base_delay_s=1.0, multiplier=2.0))
    report = batch.BatchRunner(_graph("fakecloud"), _rows(1), options, clock=clock, sleep=clock.sleep).run()
    case = report.cases[0]
    assert case.status == "ok", case.error
    assert clock.sleeps == [1.0, 2.0]  # exponential backoff
    assert cloud.probe.calls == 3
    assert case.retries == 2
    assert case.nodes[0]["retries"] == 2
    assert report.summary["retries"] == 2 and report.summary["rate_limited_cases"] == 1


def test_retries_stop_at_max_attempts_and_ignore_other_errors(registry: Any) -> None:
    clock = FakeClock()
    registry(FakeProvider("fakecloud", local=False, failures=99))
    options = batch.BatchOptions(consent=True, default_rate_limit=None, measure_energy=False,
                                 retry=batch.RetryPolicy(max_attempts=3, base_delay_s=1.0))
    report = batch.BatchRunner(_graph("fakecloud"), _rows(1), options, clock=clock, sleep=clock.sleep).run()
    assert report.cases[0].status == "error" and "429" in report.cases[0].error
    assert len(clock.sleeps) == 2

    other = FakeProvider("othercloud", local=False, failures=1, error="invalid api key")
    registry(other)
    clock2 = FakeClock()
    report = batch.BatchRunner(_graph("othercloud"), _rows(1), options, clock=clock2, sleep=clock2.sleep).run()
    assert report.cases[0].status == "error"
    assert clock2.sleeps == [] and other.probe.calls == 1


def test_rate_limit_detection_and_retry_after() -> None:
    assert batch.is_rate_limit_error(RATE_LIMIT_ERROR)
    assert batch.is_rate_limit_error("OpenRouter returned HTTP 429: slow down")
    assert batch.is_rate_limit_error(RuntimeError("Rate limit reached for gpt-4o"))
    assert not batch.is_rate_limit_error("Missing OpenAI API Key")
    assert not batch.is_rate_limit_error(None)
    policy = batch.RetryPolicy(base_delay_s=1.0, max_delay_s=30.0)
    assert policy.delay(1) == 1.0 and policy.delay(3) == 4.0 and policy.delay(10) == 30.0
    assert policy.delay(1, "429 Too Many Requests, retry-after: 7") == 7.0


# --------------------------------------------------------------- local safety
def test_local_nodes_never_run_concurrently(registry: Any) -> None:
    local = registry(FakeProvider("local", local=True, pause_s=0.002))
    registry(FakeProvider("fakecloud", local=False))
    options = batch.BatchOptions(consent=True, default_rate_limit=None, max_workers=4, measure_energy=False)
    report = batch.BatchRunner(_graph("local", "fakecloud", "local"), _rows(12), options).run()
    assert report.status == "finished"
    assert [c.status for c in report.cases] == ["ok"] * 12
    assert local.probe.calls == 24
    assert local.probe.max_active == 1


def test_dataset_rows_reach_the_input_node(registry: Any) -> None:
    local = registry(FakeProvider("local", local=True))
    options = batch.BatchOptions(measure_energy=False)
    report = batch.BatchRunner(_graph("local"), [{"text": "alpha"}, {"input": "beta"}], options).run()
    assert [c.output_text for c in report.cases] == ["local:alpha", "local:beta"]
    assert "static manifest input" not in local.prompts


# ------------------------------------------------------------ consent/privacy
def test_cloud_nodes_need_consent_in_every_mode(registry: Any) -> None:
    cloud = registry(FakeProvider("fakecloud", local=False))
    for mode in (PrivacyMode.HYBRID, PrivacyMode.CLOUD_ONLY):
        with pytest.raises(batch.ConsentRequiredError):
            batch.BatchRunner(_graph("fakecloud", privacy=mode), _rows(2),
                              batch.BatchOptions(consent=False, measure_energy=False)).run()
    with pytest.raises(PrivacyViolationError):
        batch.BatchRunner(_graph("fakecloud", privacy=PrivacyMode.LOCAL_ONLY), _rows(2),
                          batch.BatchOptions(consent=True, measure_energy=False)).run()
    assert cloud.probe.calls == 0


# ------------------------------------------------------- persistence/summaries
def test_results_land_in_sqlite_with_energy(registry: Any, tmp_path: Path) -> None:
    registry(FakeProvider("local", local=True))
    registry(FakeProvider("fakecloud", local=False))
    monitor = FakeMonitor()
    rows = [{"id": "ok", "text": "two plus two", "expected": "two plus two"},
            {"id": "wrong", "text": "capital", "expected": "Jakarta"},
            {"id": "unscored", "text": "hello"}]
    store = WorkflowRunStore(tmp_path / "runs.db")
    try:
        report = batch.BatchRunner(_graph("local", "fakecloud"), rows,
                                   batch.BatchOptions(consent=True, default_rate_limit=None),
                                   store=store, power_monitor=monitor, dataset_path=tmp_path / "cases.jsonl").run()
        run = store.get_run(report.run_id)
        assert run is not None and run["status"] == "finished"
        assert (run["total_cases"], run["completed_cases"], run["scored_cases"], run["passed_cases"]) == (3, 3, 2, 1)
        assert run["summary"]["pass_rate"] == pytest.approx(0.5)
        assert run["consent"] is True and run["manifest"]["id"] == "wf-batch"
        cases = store.cases(report.run_id)
        assert [c["case_id"] for c in cases] == ["ok", "wrong", "unscored"]
        assert cases[0]["passed"] is True and cases[1]["passed"] is False and cases[2]["passed"] is None
        assert cases[0]["output_text"] == "fakecloud:local:two plus two"
        nodes = store.node_telemetry(report.run_id, 0)
        by_id = {n["node_id"]: n for n in nodes}
        assert by_id["llm_1"]["power_source"] == "measured" and by_id["llm_1"]["energy_wh"] == pytest.approx(0.5)
        assert by_id["llm_2"]["is_cloud"] is True and by_id["llm_2"]["energy_wh"] == 0.0
        assert by_id["llm_2"]["cost_usd"] == pytest.approx(0.001)
    finally:
        store.close()
    assert monitor.spans == 3  # one span per local node execution
    summary = report.summary
    assert summary["energy_wh"] == pytest.approx(1.5) and summary["energy_source"] == "measured"
    assert summary["total_cost_usd"] == pytest.approx(0.003)
    assert summary["tokens"]["total"] == 3 * 2 * 7
    assert summary["projection"]["electricity_source"] == "measured"


def test_markdown_and_json_summaries(registry: Any) -> None:
    registry(FakeProvider("local", local=True))
    report = batch.BatchRunner(_graph("local"), _rows(4, expected="question"),
                               batch.BatchOptions(), power_monitor=FakeMonitor()).run()
    markdown = report.to_markdown()
    for needle in ("Latency p50", "Latency p95", "Total cost", "Energy", "measured", "Pass rate", "100.0%"):
        assert needle in markdown, needle
    data = json.loads(report.to_json())
    assert data["summary"]["latency_ms"]["p50"] is not None
    assert data["summary"]["metrics"]["pass_rate"] == 1.0
    assert len(data["cases"]) == 4


def test_cancel_stops_early_and_is_recorded(registry: Any, tmp_path: Path) -> None:
    registry(FakeProvider("local", local=True))
    cancel = threading.Event()

    def progress(event: dict[str, Any]) -> None:
        if event["done"] == 2:
            cancel.set()

    store = WorkflowRunStore(tmp_path / "runs.db")
    try:
        report = batch.BatchRunner(_graph("local"), _rows(10), batch.BatchOptions(measure_energy=False),
                                   store=store, progress=progress, cancel=cancel).run()
        assert report.status == "cancelled"
        assert len(report.cases) == 2
        assert store.get_run(report.run_id)["status"] == "cancelled"
    finally:
        store.close()


def test_summary_percentiles_and_thresholds() -> None:
    from noelle.evaluation.stats import percentile

    assert percentile([5.0], 95) == 5.0
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([], 50) is None
    threshold = batch.parse_threshold("accuracy>=0.8")
    assert threshold.metric == "pass_rate"
    assert batch.check_thresholds({"pass_rate": 0.9}, [threshold]) == []
    assert batch.check_thresholds({"pass_rate": 0.5}, [threshold])
    assert batch.check_thresholds({}, [batch.parse_threshold("p95<=100")]) == ["latency_ms_p95 was not measured"]
    with pytest.raises(ValueError):
        batch.parse_threshold("vibes>=1")
    assert batch.parse_rate_limits(["60", "openai=30"]) == ({"openai": 30.0}, 60.0)
    with pytest.raises(ValueError):
        batch.parse_rate_limits(["fast"])


# --------------------------------------------------------------- manifests
def test_prd_style_yaml_manifest_is_chained(tmp_path: Path) -> None:
    manifest = tmp_path / "voice.yaml"
    manifest.write_text(
        "workflow:\n  name: voice-assistant-test\n  privacy_mode: hybrid\n"
        "providers:\n  local:\n    stt_model: openai/whisper-large-v3\n"
        "nodes:\n"
        "  - id: input_audio\n    type: input_audio\n"
        "  - id: transcribe\n    type: stt\n    provider: local\n    model: openai/whisper-large-v3\n"
        "  - id: generate\n    type: llm\n    provider: openrouter\n    model: anthropic/claude-3.5-sonnet\n"
        "  - id: speak\n    type: tts\n    provider: local\n    model: suno/bark-small\n"
        "dataset:\n  path: ./datasets/voice-test.jsonl\n", encoding="utf-8")
    graph, extras = batch.load_manifest(manifest)
    assert graph.name == "voice-assistant-test"
    assert graph.nodes["input_audio"].node_type == "input"
    assert graph.nodes["generate"].provider_id == "openrouter"
    assert graph.topological_sort() == ["input_audio", "transcribe", "generate", "speak"]
    ports = [(e.from_node, e.from_port, e.to_node, e.to_port) for e in graph.edges]
    assert ports[0] == ("input_audio", "audio", "transcribe", "audio")
    assert ports[2] == ("generate", "text", "speak", "text")
    assert Path(extras["dataset"]) == tmp_path / "datasets" / "voice-test.jsonl"
    with pytest.raises(batch.ManifestError):
        batch.parse_manifest("[1, 2")


def test_dataset_loader_reports_line_numbers(tmp_path: Path) -> None:
    good = tmp_path / "cases.jsonl"
    good.write_text('# comment\n{"text": "a"}\n\n{"text": "b"}\n', encoding="utf-8")
    assert [r["text"] for r in batch.load_dataset(good)] == ["a", "b"]
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"text": "a"}\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(batch.BatchDatasetError, match="line 2"):
        batch.load_dataset(bad)


# ------------------------------------------------------------------- store
def test_store_migrates_refuses_newer_and_quarantines_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    store = WorkflowRunStore(path)
    assert store.schema_version == SCHEMA_VERSION
    store.close()

    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 5}")
    conn.commit()
    conn.close()
    with pytest.raises(WorkflowStoreError, match="newer"):
        WorkflowRunStore(path)

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"this is not a sqlite database" * 100)
    recovered = WorkflowRunStore(corrupt)
    try:
        assert recovered.recovered_path is not None and recovered.recovered_path.exists()
        assert recovered.list_runs() == []
    finally:
        recovered.close()


def test_default_store_path_follows_noelle_home(isolated_noelle_home: Path) -> None:
    from noelle.workflow.store import default_path

    assert default_path() == isolated_noelle_home / "workflow_runs.db"


# ----------------------------------------------------- runner contract (consent)
def _result(graph: WorkflowGraph, *, ok: bool = True, error_code: str | None = None) -> Any:
    from noelle.workflow.runner import WorkflowResult

    result = WorkflowResult(workflow_id=graph.id, workflow_name=graph.name, is_success=ok, total_latency_ms=1.0,
                            total_cost_usd=0.0, total_tokens=0,
                            node_outputs={"llm_1": {"text": "answer"}} if ok else {},
                            error_message=None if ok else "Node 'llm_1' was not dispatched")
    if error_code:
        result.error_code = error_code  # field added by the extended runner; read with getattr
    return result


def test_local_only_flagged_cloud_node_is_refused_upfront(registry: Any) -> None:
    cloud = registry(FakeProvider("fakecloud", local=False))
    graph = _graph("fakecloud")
    graph.nodes["llm_1"].parameters["local_only"] = True
    with pytest.raises(PrivacyViolationError, match="local-only"):
        batch.BatchRunner(graph, _rows(2), batch.BatchOptions(consent=True, measure_energy=False)).run()
    assert cloud.probe.calls == 0


def test_consent_denied_error_code_is_reported(registry: Any) -> None:
    graph = _graph("fakecloud")

    class DenyingRunner:
        def execute(self, case_graph: Any, initial_inputs: Any = None, consent_given: bool = False) -> Any:
            return _result(case_graph, ok=False, error_code="CONSENT_DENIED")

    report = batch.BatchRunner(graph, _rows(2), batch.BatchOptions(consent=True, measure_energy=False),
                               runner_factory=DenyingRunner).run()
    assert [c.error_code for c in report.cases] == ["CONSENT_DENIED", "CONSENT_DENIED"]
    assert "denied" in report.cases[0].error
    assert report.summary["consent_denied"] == 2
    assert "Cloud dispatch denied" in report.to_markdown()


def test_consent_callback_answers_are_remembered_for_the_batch(registry: Any) -> None:
    graph = _graph("fakecloud", "othercloud")
    seen: list[tuple[str, bool]] = []

    class PromptingRunner:
        def execute(self, case_graph: Any, initial_inputs: Any = None, consent_given: bool = False, *,
                    consent_callback: Any = None) -> Any:
            for node in case_graph.get_cloud_nodes():
                answer = consent_callback(node, {"provider_id": node.provider_id})
                seen.append((node.id, consent_given))
                if str(getattr(answer, "value", answer)) == "deny":
                    return _result(case_graph, ok=False, error_code="CONSENT_DENIED")
            return _result(case_graph)

    asked: list[str] = []

    def user(node: Any, _preview: Any) -> str:
        asked.append(node.id)
        return {"llm_1": "allow_run", "llm_2": "allow_once"}[node.id]

    options = batch.BatchOptions(consent=False, measure_energy=False, consent_callback=user)
    report = batch.BatchRunner(graph, _rows(3), options, runner_factory=PromptingRunner).run()
    assert [c.status for c in report.cases] == ["ok"] * 3
    assert asked.count("llm_1") == 1  # allow_run covers the whole batch
    assert asked.count("llm_2") == 3  # allow_once asks again for every case
    assert all(consent for _node, consent in seen)  # the hook implies consent to the run itself

    denied: list[str] = []
    options = batch.BatchOptions(measure_energy=False, consent_callback=lambda node, _p: denied.append(node.id) or "deny")
    report = batch.BatchRunner(graph, _rows(3), options, runner_factory=PromptingRunner).run()
    assert denied == ["llm_1"] and report.summary["consent_denied"] == 3

    class OldRunner:
        def execute(self, case_graph: Any, initial_inputs: Any = None, consent_given: bool = False) -> Any:
            return _result(case_graph)

    with pytest.raises(batch.BatchError, match="per-node consent"):
        batch.BatchRunner(graph, _rows(1), batch.BatchOptions(measure_energy=False, consent_callback=user),
                          runner_factory=OldRunner).run()


def test_dataset_parameters_cannot_pre_approve_cloud_dispatch(registry: Any) -> None:
    """A row is untrusted data: its parameter overrides must not forge consent or clear Local-only."""
    cloud = registry(FakeProvider("fakecloud", local=False))
    asked: list[str] = []

    def deny(node: Any, _preview: Any) -> str:
        asked.append(node.id)
        return "deny"

    rows = _rows(1, parameters={"llm_1": {"cloud_approved": True, "cloud_approved_provider": "fakecloud",
                                          "local_only": False}})
    report = batch.BatchRunner(_graph("fakecloud"), rows,
                               batch.BatchOptions(consent=False, measure_energy=False, consent_callback=deny)).run()
    assert asked == ["llm_1"] and cloud.probe.calls == 0
    assert report.cases[0].status == "error" and report.cases[0].error_code == "CONSENT_DENIED"


def test_remembered_allow_run_does_not_approve_other_nodes(registry: Any) -> None:
    """allow_run is remembered per node; later cases still review their other cloud nodes."""
    registry(FakeProvider("fakecloud", local=False))
    registry(FakeProvider("othercloud", local=False))
    asked: list[str] = []

    def user(node: Any, _preview: Any) -> str:
        asked.append(node.id)
        return "allow_run" if node.id == "llm_1" else "allow_once"

    graph = _graph("fakecloud", "othercloud")
    report = batch.BatchRunner(graph, _rows(2), batch.BatchOptions(
        consent=False, measure_energy=False, consent_callback=user)).run()
    assert [c.status for c in report.cases] == ["ok", "ok"]
    # Case 1: allow_run covers the rest of that case. Case 2: llm_1 is approved from memory,
    # but llm_2 must be reviewed again instead of inheriting the run-wide answer.
    assert asked == ["llm_1", "llm_2"]


def test_runner_permission_error_mid_run_stops_cleanly(registry: Any) -> None:
    class StrictRunner:
        def execute(self, case_graph: Any, initial_inputs: Any = None, consent_given: bool = False) -> Any:
            raise PermissionError("Cloud-Only mode requires consent")

    with pytest.raises(batch.ConsentRequiredError):
        batch.BatchRunner(_graph("local"), _rows(2), batch.BatchOptions(measure_energy=False),
                          runner_factory=StrictRunner).run()


def test_store_reads_output_text_back_as_text(tmp_path: Path) -> None:
    """output_text is stored verbatim; JSON-looking answers like "42" must keep their type."""
    store = WorkflowRunStore(tmp_path / "runs.db")
    try:
        store.create_run("run-1", workflow_id="wf", workflow_name="Text")
        store.record_case("run-1", {"index": 0, "case_id": "c", "status": "ok", "output_text": "42"})
        store.record_case("run-1", {"index": 1, "case_id": "d", "status": "ok",
                                    "output_text": '{"answer": "yes"}'})
        cases = store.cases("run-1")
        assert cases[0]["output_text"] == "42" and isinstance(cases[0]["output_text"], str)
        assert cases[1]["output_text"] == '{"answer": "yes"}' and isinstance(cases[1]["output_text"], str)
    finally:
        store.close()


def test_unknown_prices_are_reported_as_lower_bounds(registry: Any, tmp_path: Path) -> None:
    registry(FakeProvider("fakecloud", local=False))
    registry(FakeProvider("mystery", local=False, cost_known=False))
    store = WorkflowRunStore(tmp_path / "runs.db")
    try:
        report = batch.BatchRunner(_graph("fakecloud", "mystery"), _rows(2),
                                   batch.BatchOptions(consent=True, default_rate_limit=None, measure_energy=False),
                                   store=store).run()
        assert store.cases(report.run_id)[0]["cost_known"] is False
        nodes = {n["node_id"]: n for n in store.node_telemetry(report.run_id, 0)}
        assert nodes["llm_1"]["cost_known"] is True and nodes["llm_2"]["cost_known"] is False
    finally:
        store.close()
    summary = report.summary
    assert summary["cost_known"] is False and summary["total_cost_usd"] == pytest.approx(0.004)
    assert summary["per_node"]["llm_1"]["cost_known"] is True and summary["per_node"]["llm_2"]["cost_known"] is False
    markdown = report.to_markdown()
    assert "≥ $0.004000 (some prices unknown)" in markdown
    assert "| llm_2 | mystery |" in markdown and "unknown |" in markdown
    failures = batch.check_thresholds(report.metrics, [batch.parse_threshold("cost_usd<=1")])
    assert failures and "some prices are unknown" in failures[0]
    assert batch.check_thresholds(report.metrics, [batch.parse_threshold("cost_usd>=0.001")]) == []
