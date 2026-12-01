"""Runner-level cloud consent: per-node payload inspection and granular authorization."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from noelle.providers import registry
from noelle.providers.base import NodeResponse, ProviderCapabilities, TelemetryRecord
from noelle.workflow.consent import ConsentDecision, DispatchPreview
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import create_node
from noelle.workflow.runner import (
    ERROR_CONSENT_DENIED,
    PrivacyViolationError,
    WorkflowRunner,
)


class RecordingProvider:
    """Fake provider that records every request it actually receives (and on which thread)."""

    def __init__(self, provider_id: str, *, is_local: bool, name: str, base_url: str | None = None) -> None:
        self.id = provider_id
        self.name = name
        self.is_local = is_local
        if base_url is not None:
            self.base_url = base_url
        self.requests: list[Any] = []
        self.threads: list[threading.Thread] = []

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider_id=self.id, display_name=self.name, is_local=self.is_local,
                                    modalities={"llm", "embedding", "stt", "tts", "vision"})

    def estimate_cost(self, _request: Any) -> float:
        return 0.0

    def execute(self, request: Any) -> NodeResponse:
        self.requests.append(request)
        self.threads.append(threading.current_thread())
        output: Any = b"RIFF" if request.modality_str == "tts" else f"{self.id} answer {len(self.requests)}"
        return NodeResponse(output=output, telemetry=TelemetryRecord(latency_ms=1.0, output_tokens=3),
                            provider_id=self.id, model_id=request.model or self.id)


@pytest.fixture()
def providers(monkeypatch: pytest.MonkeyPatch) -> dict[str, RecordingProvider]:
    registry.ensure_default_providers()
    fakes = {
        "local": RecordingProvider("local", is_local=True, name="Fake local engine"),
        "openai": RecordingProvider("openai", is_local=False, name="Fake OpenAI",
                                    base_url="https://api.openai.com/v1"),
        "acme-cloud": RecordingProvider("acme-cloud", is_local=False, name="Acme Cloud"),  # no base_url
    }
    for pid, fake in fakes.items():
        monkeypatch.setitem(registry._registry, pid, fake)
    return fakes


def _graph(mode: PrivacyMode = PrivacyMode.HYBRID) -> WorkflowGraph:
    """in_1 -> llm_local -> cloud_a (openai) -> cloud_b (acme-cloud)."""
    graph = WorkflowGraph(id="wf_consent", name="Consent", privacy_mode=mode)
    graph.add_node(create_node("input", "in_1", title="Question", parameters={"value": "Ringkas memo rahasia."}))
    graph.add_node(create_node("llm", "llm_local", title="Local draft", provider_id="local", model_id="qwen-local"))
    graph.add_node(create_node("llm", "cloud_a", title="Cloud polish", provider_id="openai", model_id="gpt-4o",
                               parameters={"system_prompt": "Answer in Indonesian."}))
    graph.add_node(create_node("llm", "cloud_b", title="Cloud review", provider_id="acme-cloud", model_id="acme-1"))
    graph.connect_checked("in_1", "text", "llm_local", "prompt")
    graph.connect_checked("llm_local", "text", "cloud_a", "prompt")
    graph.connect_checked("cloud_a", "text", "cloud_b", "prompt")
    return graph


class Recorder:
    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, DispatchPreview]] = []

    def __call__(self, node: Any, preview: DispatchPreview) -> Any:
        self.calls.append((node.id, preview))
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def test_hook_is_called_once_per_cloud_node_with_the_exact_payload(providers: dict[str, RecordingProvider]) -> None:
    ask = Recorder("allow_once")
    statuses: list[tuple[str, str]] = []
    result = WorkflowRunner(node_callback=lambda nid, st: statuses.append((nid, st))).execute(
        _graph(), consent_given=True, consent_callback=ask)

    assert result.is_success, result.error_message
    assert [nid for nid, _ in ask.calls] == ["cloud_a", "cloud_b"]

    preview_a = ask.calls[0][1]
    sent_a = providers["openai"].requests[0]
    assert preview_a.provider_id == "openai"
    assert preview_a.provider_name == "Fake OpenAI"
    assert preview_a.destination_url == "https://api.openai.com/v1"
    assert preview_a.destination_host == "api.openai.com"
    assert preview_a.model_id == sent_a.model == "gpt-4o"
    assert preview_a.parts == (("System prompt", sent_a.system_prompt), ("Prompt", sent_a.prompt))
    assert sent_a.prompt == "local answer 1"  # the upstream local output, only known at runtime
    assert sent_a.prompt in preview_a.payload_text and sent_a.system_prompt in preview_a.payload_text
    assert preview_a.total_bytes == len((sent_a.system_prompt + sent_a.prompt).encode("utf-8"))
    assert preview_a.attachments == ()

    preview_b = ask.calls[1][1]
    sent_b = providers["acme-cloud"].requests[0]
    assert preview_b.payload_text == sent_b.prompt == "openai answer 1"
    assert (preview_b.destination_url, preview_b.destination_host) == ("", "acme-cloud")

    assert ("cloud_a", "awaiting_consent") in statuses
    assert statuses.index(("cloud_a", "awaiting_consent")) < statuses.index(("cloud_a", "running"))
    assert ("llm_local", "awaiting_consent") not in statuses  # local nodes are never prompted


def test_deny_stops_the_run_before_the_node_sends(providers: dict[str, RecordingProvider]) -> None:
    statuses: list[tuple[str, str]] = []
    ask = Recorder("deny")
    result = WorkflowRunner(node_callback=lambda nid, st: statuses.append((nid, st))).execute(
        _graph(), consent_given=True, consent_callback=ask)

    assert not result.is_success
    assert result.error_code == ERROR_CONSENT_DENIED
    assert result.error_message is not None
    assert result.error_message.startswith("Run stopped:")
    assert "Fake OpenAI" in result.error_message and "api.openai.com" in result.error_message
    assert "Traceback" not in result.error_message
    assert providers["openai"].requests == [] and providers["acme-cloud"].requests == []
    assert len(providers["local"].requests) == 1  # the local step before it did run
    assert ("cloud_a", "denied") in statuses
    assert all(nid != "cloud_b" for nid, _ in statuses)
    assert result.to_dict()["error_code"] == ERROR_CONSENT_DENIED


def test_consent_review_time_is_not_counted_as_run_latency(providers: dict[str, RecordingProvider]) -> None:
    """Time a human spends reviewing a payload is not workflow execution latency."""
    import time

    def slow_ask(_node: Any, _preview: Any) -> str:
        time.sleep(0.12)
        return "allow_once"

    result = WorkflowRunner().execute(_graph(), consent_given=True, consent_callback=slow_ask)
    assert result.is_success
    assert result.consent_wait_ms >= 200.0  # two cloud nodes x 120 ms
    assert result.total_latency_ms < 150.0
    assert result.to_dict()["consent_wait_ms"] >= 200.0


def test_allow_run_suppresses_later_prompts(providers: dict[str, RecordingProvider]) -> None:
    ask = Recorder(ConsentDecision.ALLOW_RUN)
    result = WorkflowRunner(consent_callback=ask).execute(_graph(), consent_given=True)

    assert result.is_success
    assert [nid for nid, _ in ask.calls] == ["cloud_a"]
    assert len(providers["openai"].requests) == 1 and len(providers["acme-cloud"].requests) == 1


def test_allow_run_is_scoped_to_one_execute_call(providers: dict[str, RecordingProvider]) -> None:
    ask = Recorder("allow_run")
    runner = WorkflowRunner(consent_callback=ask)
    runner.execute(_graph(), consent_given=True)
    runner.execute(_graph(), consent_given=True)
    assert [nid for nid, _ in ask.calls] == ["cloud_a", "cloud_a"]


def test_standing_approval_skips_the_prompt_only_for_its_provider(providers: dict[str, RecordingProvider]) -> None:
    graph = _graph()
    graph.nodes["cloud_a"].set_cloud_approval(True)
    ask = Recorder("allow_once")
    assert WorkflowRunner().execute(graph, consent_given=True, consent_callback=ask).is_success
    assert [nid for nid, _ in ask.calls] == ["cloud_b"]

    graph.nodes["cloud_a"].provider_id = "acme-cloud"  # retargeted: the old approval no longer applies
    ask = Recorder("allow_once")
    assert WorkflowRunner().execute(graph, consent_given=True, consent_callback=ask).is_success
    assert [nid for nid, _ in ask.calls] == ["cloud_a", "cloud_b"]


def test_local_only_node_is_never_dispatched_to_a_cloud_provider(providers: dict[str, RecordingProvider]) -> None:
    graph = _graph()
    graph.nodes["cloud_a"].set_local_only(True)
    ask = Recorder("allow_run")

    with pytest.raises(PrivacyViolationError, match="Local-only"):
        WorkflowRunner().execute(graph, consent_given=True, consent_callback=ask)
    assert ask.calls == []
    assert all(not fake.requests for fake in providers.values())

    graph.nodes["cloud_a"].provider_id = "local"  # constrained to the local engine it runs
    assert WorkflowRunner().execute(graph, consent_given=True, consent_callback=ask).is_success
    assert providers["local"].requests[-1].prompt == "local answer 1"


@pytest.mark.parametrize("mode", [PrivacyMode.HYBRID, PrivacyMode.CLOUD_ONLY])
def test_cloud_modes_fail_closed_without_run_consent(providers: dict[str, RecordingProvider],
                                                     mode: PrivacyMode) -> None:
    with pytest.raises(PermissionError, match="requires explicit user consent"):
        WorkflowRunner(consent_callback=Recorder("allow_run")).execute(_graph(mode))
    assert all(not fake.requests for fake in providers.values())

    assert WorkflowRunner().execute(_graph(mode), consent_given=True).is_success


def test_local_only_mode_still_rejects_cloud_nodes(providers: dict[str, RecordingProvider]) -> None:
    with pytest.raises(PrivacyViolationError, match="Zero Egress"):
        WorkflowRunner().execute(_graph(PrivacyMode.LOCAL_ONLY), consent_given=True)


@pytest.mark.parametrize("answer", [None, "maybe", True, RuntimeError("dialog crashed")])
def test_broken_or_unknown_answers_fail_closed(providers: dict[str, RecordingProvider], answer: Any) -> None:
    def ask(_node: Any, _preview: DispatchPreview) -> Any:
        if isinstance(answer, Exception):
            raise answer
        return answer

    result = WorkflowRunner().execute(_graph(), consent_given=True, consent_callback=ask)
    assert result.error_code == ERROR_CONSENT_DENIED
    assert providers["openai"].requests == []


def test_without_a_hook_run_consent_keeps_the_legacy_behaviour(providers: dict[str, RecordingProvider]) -> None:
    result = WorkflowRunner().execute(_graph(), None, True)  # positional call used by batch/CLI
    assert result.is_success and result.error_code is None
    assert len(providers["acme-cloud"].requests) == 1


def test_attachments_are_summarised_not_copied(providers: dict[str, RecordingProvider], tmp_path: Any) -> None:
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"\0" * 2048)
    graph = WorkflowGraph(privacy_mode=PrivacyMode.HYBRID)
    graph.add_node(create_node("vision", "vis", provider_id="openai", model_id="gpt-4o",
                               parameters={"image_bytes": b"\xff" * (120 * 1024), "prompt": "Total?"}))
    graph.add_node(create_node("stt", "stt", provider_id="openai", parameters={"audio_path": str(clip)}))
    ask = Recorder("allow_once")
    assert WorkflowRunner().execute(graph, consent_given=True, consent_callback=ask).is_success

    vision, stt = (preview for _nid, preview in ask.calls)
    assert vision.attachment_summary() == "image 120 KB"
    assert vision.payload_text == "Total?"
    assert vision.total_bytes == 120 * 1024 + len(b"Total?")
    assert stt.attachment_summary() == "audio 2 KB (clip.wav)"
    assert stt.payload_text == ""
    flat = repr(vision.to_dict()) + repr(stt.to_dict())
    assert "\\xff" not in flat and str(tmp_path) not in flat


def test_a_failing_progress_listener_does_not_abort_the_run(providers: dict[str, RecordingProvider]) -> None:
    def broken(_nid: str, _status: str) -> None:
        raise RuntimeError("Internal C++ object already deleted")

    result = WorkflowRunner(node_callback=broken).execute(_graph(), consent_given=True,
                                                          consent_callback=Recorder("allow_run"))
    assert result.is_success
