"""The runner refuses incompatible provider/model targets before any provider call (PRD §3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from noelle.providers import discovery, registry
from noelle.providers.base import NodeResponse, ProviderCapabilities, TelemetryRecord
from noelle.providers.discovery import CapabilityMatrix, DiscoveryService, ModelInfo
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import create_node
from noelle.workflow.runner import ERROR_INCOMPATIBLE_PROVIDER, PrivacyViolationError, WorkflowRunner


class Recorder:
    def __init__(self, pid: str, *, is_local: bool, modalities: set[str]) -> None:
        self.id, self.name, self.is_local = pid, f"Fake {pid}", is_local
        self.modalities = modalities
        self.requests: list[Any] = []

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider_id=self.id, display_name=self.name, is_local=self.is_local,
                                    modalities=set(self.modalities))

    def estimate_cost(self, _request: Any) -> float:
        return 0.0

    def execute(self, request: Any) -> NodeResponse:
        self.requests.append(request)
        return NodeResponse(output="ok", telemetry=TelemetryRecord(latency_ms=1.0), provider_id=self.id,
                            model_id=request.model)


@pytest.fixture()
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Recorder]:
    registry.ensure_default_providers()
    made = {"local": Recorder("local", is_local=True, modalities={"llm", "stt", "tts", "embedding", "vision"}),
            "anthropic": Recorder("anthropic", is_local=False, modalities={"llm", "vision"}),
            "textonly": Recorder("textonly", is_local=False, modalities={"llm"})}
    for pid, provider in made.items():
        monkeypatch.setitem(registry._registry, pid, provider)
    return made


def _graph(stt_provider: str, mode: PrivacyMode = PrivacyMode.HYBRID) -> WorkflowGraph:
    graph = WorkflowGraph(name="refuse", privacy_mode=mode)
    graph.add_node(create_node("input", "in_1", parameters={"value": "audio"}))
    graph.add_node(create_node("llm", "llm_1", provider_id="local", model_id="m"))
    graph.add_node(create_node("stt", "stt_1", provider_id=stt_provider, model_id="whisper-1"))
    graph.connect("in_1", "output", "llm_1", "prompt")
    graph.connect("in_1", "output", "stt_1", "audio")
    return graph


def test_runner_refuses_an_stt_node_on_an_llm_only_provider(fakes: dict[str, Recorder]) -> None:
    asked: list[Any] = []
    statuses: list[tuple[str, str]] = []
    runner = WorkflowRunner(node_callback=lambda nid, status: statuses.append((nid, status)),
                            consent_callback=lambda node, preview: asked.append(node) or "allow_once")
    result = runner.execute(_graph("anthropic"), consent_given=True)
    assert not result.is_success and result.error_code == ERROR_INCOMPATIBLE_PROVIDER
    assert "stt_1" in (result.error_message or "") and "cannot run speech to text" in (result.error_message or "")
    assert all(not provider.requests for provider in fakes.values())  # nothing dispatched, not even locally
    assert asked == []  # nobody is asked to approve a run that cannot happen
    assert statuses == [("stt_1", "error")]
    assert result.to_dict()["error_code"] == ERROR_INCOMPATIBLE_PROVIDER


def test_providers_without_a_static_row_use_their_declared_modalities(fakes: dict[str, Recorder]) -> None:
    result = WorkflowRunner().execute(_graph("textonly"), consent_given=True)
    assert result.error_code == ERROR_INCOMPATIBLE_PROVIDER and not fakes["textonly"].requests


def test_unregistered_providers_are_refused_too(fakes: dict[str, Recorder]) -> None:
    result = WorkflowRunner().execute(_graph("missing-provider"), consent_given=True)
    assert result.error_code == ERROR_INCOMPATIBLE_PROVIDER
    assert "is not available" in (result.error_message or "")


def test_compatible_graphs_still_run(fakes: dict[str, Recorder]) -> None:
    result = WorkflowRunner().execute(_graph("local"))
    assert result.is_success and fakes["local"].requests


def test_privacy_checks_still_come_first(fakes: dict[str, Recorder]) -> None:
    with pytest.raises(PrivacyViolationError):
        WorkflowRunner().execute(_graph("anthropic", PrivacyMode.LOCAL_ONLY))
    with pytest.raises(PermissionError):
        WorkflowRunner().execute(_graph("anthropic"))  # consent is still required first


def test_a_model_reported_without_the_modality_is_refused(tmp_path: Path, fakes: dict[str, Recorder]) -> None:
    service = DiscoveryService(cache_path=tmp_path / "caps.json", fetchers={},
                               environment_scan=lambda _facts: {})
    snapshot = CapabilityMatrix(providers={"local": discovery.ProviderEntry(
        "local", "Fake local", True, dict(discovery.STATIC_MATRIX["local"]),
        [ModelInfo("text-model", ("llm",), reported=True)], source="live")}, created_at=1.0)
    service._snapshot, service._loaded = snapshot, True
    discovery.set_service(service)
    try:
        graph = WorkflowGraph(name="model", privacy_mode=PrivacyMode.HYBRID)
        graph.add_node(create_node("stt", "stt_1", provider_id="local", model_id="text-model"))
        result = WorkflowRunner().execute(graph)
        assert result.error_code == ERROR_INCOMPATIBLE_PROVIDER and "text-model" in (result.error_message or "")
        assert not fakes["local"].requests
        graph.nodes["stt_1"].model_id = "openai/whisper-small"  # unknown to the list: allowed
        assert WorkflowRunner().execute(graph).is_success
    finally:
        discovery.set_service(None)


def test_graph_validate_lists_incompatible_nodes(fakes: dict[str, Recorder]) -> None:
    issues = _graph("anthropic").validate()
    assert any("stt_1" in issue and "speech to text" in issue for issue in issues)
    warnings = _graph("local").compatibility_issues(include_warnings=True)
    assert warnings == []
