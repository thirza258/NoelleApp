"""Workflow editor data model: validated edges, node ids, manifests and destinations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from noelle.workflow.consent import ConsentDecision, format_size, provider_destination
from noelle.workflow.graph import EdgeError, ManifestError, PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import create_node


def _chain() -> WorkflowGraph:
    graph = WorkflowGraph(id="wf_edit", name="Editor graph")
    graph.add_node(create_node("input", "in_1", title="Question", parameters={"value": "hi"}))
    graph.add_node(create_node("llm", "llm_1", title="Local LLM"))
    graph.add_node(create_node("llm", "llm_2", title="Cloud LLM", provider_id="openai", model_id="gpt-4o"))
    graph.connect_checked("in_1", "text", "llm_1", "prompt")
    graph.connect_checked("llm_1", "text", "llm_2", "prompt")
    return graph


def test_check_edge_rejects_self_loops_cycles_and_duplicates_with_reasons() -> None:
    graph = _chain()

    self_loop = graph.check_edge("llm_1", "text", "llm_1", "context")
    assert self_loop is not None and "itself" in self_loop

    cycle = graph.check_edge("llm_2", "text", "llm_1", "context")
    assert cycle is not None and "cycle" in cycle

    duplicate = graph.check_edge("in_1", "text", "llm_1", "prompt")
    assert duplicate is not None and "already connected" in duplicate

    occupied = graph.check_edge("in_1", "output", "llm_1", "prompt")
    assert occupied is not None and "already connected" in occupied

    assert "no output port" in (graph.check_edge("llm_1", "nope", "llm_2", "context") or "")
    assert "no input port" in (graph.check_edge("in_1", "text", "llm_2", "nope") or "")
    assert "does not exist" in (graph.check_edge("ghost", "text", "llm_2", "context") or "")

    assert graph.check_edge("in_1", "text", "llm_2", "context") is None


def test_connect_checked_raises_and_leaves_the_graph_unchanged() -> None:
    graph = _chain()
    before = [e.to_dict() for e in graph.edges]

    with pytest.raises(EdgeError, match="cycle"):
        graph.connect_checked("llm_2", "text", "llm_1", "system")
    with pytest.raises(EdgeError, match="itself"):
        graph.connect_checked("llm_2", "text", "llm_2", "context")

    assert [e.to_dict() for e in graph.edges] == before
    assert graph.topological_sort() == ["in_1", "llm_1", "llm_2"]


def test_existing_cycle_is_reported_instead_of_blaming_the_new_edge() -> None:
    graph = WorkflowGraph()
    graph.add_node(create_node("llm", "a"))
    graph.add_node(create_node("llm", "b"))
    graph.add_node(create_node("tts", "c"))
    graph.connect("a", "text", "b", "prompt")
    graph.connect("b", "text", "a", "prompt")  # legacy connect() stays permissive

    reason = graph.check_edge("a", "text", "c", "text")
    assert reason is not None and "already contains a cycle" in reason


def test_next_node_id_is_unique_and_uses_the_cli_input_prefix() -> None:
    graph = _chain()
    assert graph.next_node_id("input") == "in_2"
    assert graph.next_node_id("llm") == "llm_3"
    graph.remove_node("llm_1")
    assert graph.next_node_id("llm") == "llm_1"
    assert graph.next_node_id("tts") == "tts_1"


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
def test_manifest_round_trips_nodes_edges_parameters_mode_and_positions(tmp_path: Path, suffix: str) -> None:
    graph = _chain()
    graph.privacy_mode = PrivacyMode.CLOUD_ONLY
    graph.description = "round trip"
    graph.nodes["in_1"].ui_pos = (-120.5, 40.0)
    graph.nodes["llm_1"].ui_pos = (140.0, 40.25)
    graph.nodes["llm_2"].ui_pos = (420.0, -12.0)
    graph.nodes["llm_1"].parameters.update({"temperature": 0.2, "stop": ["\n\n"], "nested": {"k": [1, 2]}})
    graph.nodes["llm_1"].set_local_only(True)
    graph.nodes["llm_2"].set_cloud_approval(True)
    graph.nodes["in_1"].parameters["image_bytes"] = b"\x89PNG\r\n\x00binary"

    path = graph.save(tmp_path / f"workflow{suffix}")
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        assert json.loads(text)["privacy_mode"] == "cloud"
    else:
        assert text.lstrip().startswith("id:")  # YAML, not JSON

    loaded = WorkflowGraph.load(path)
    assert loaded.to_dict() == graph.to_dict()
    assert loaded.privacy_mode is PrivacyMode.CLOUD_ONLY
    assert loaded.nodes["llm_2"].ui_pos == (420.0, -12.0)
    assert loaded.nodes["in_1"].parameters["image_bytes"] == b"\x89PNG\r\n\x00binary"
    assert loaded.nodes["llm_1"].local_only is True
    assert loaded.nodes["llm_2"].cloud_approved is True
    assert type(loaded.nodes["llm_2"]).__name__ == "LLMNode"
    assert [(e.from_node, e.from_port, e.to_node, e.to_port) for e in loaded.edges] == [
        ("in_1", "text", "llm_1", "prompt"), ("llm_1", "text", "llm_2", "prompt")]


def test_loaded_parameters_are_not_shared_with_the_source_dict() -> None:
    data = _chain().to_dict()
    loaded = WorkflowGraph.from_dict(data)
    loaded.nodes["in_1"].parameters["value"] = "changed"
    assert data["nodes"][0]["parameters"]["value"] == "hi"


@pytest.mark.parametrize("text, fmt, needle", [
    ("{not json", "json", "not valid JSON"),
    ("- just\n- a list\n", "yaml", "does not contain a workflow"),
    ('{"nodes": [{"title": "no id"}]}', None, "missing a required field"),
    ('{"privacy_mode": "everywhere"}', None, "invalid"),
])
def test_bad_manifests_raise_user_facing_manifest_errors(text: str, fmt: str | None, needle: str) -> None:
    with pytest.raises(ManifestError, match=needle):
        WorkflowGraph.loads(text, fmt)


def test_load_reports_missing_files(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="Could not open"):
        WorkflowGraph.load(tmp_path / "missing.json")


def test_validate_flags_local_only_nodes_on_cloud_providers() -> None:
    graph = _chain()
    graph.nodes["llm_2"].set_local_only(True)
    assert graph.local_only_violations() == [graph.nodes["llm_2"]]
    assert any("Local only" in issue for issue in graph.validate())
    graph.nodes["llm_2"].provider_id = "local"
    assert graph.local_only_violations() == []


def test_local_only_and_standing_approval_flags() -> None:
    node = create_node("llm", "n", provider_id="openrouter")
    assert not node.local_only and not node.cloud_approved
    node.parameters["local_only"] = "no"
    assert not node.local_only
    node.parameters["local_only"] = "yes"
    assert node.local_only

    node.parameters["cloud_approved"] = "true"  # only a literal True counts
    assert not node.cloud_approved
    node.set_cloud_approval(True)
    assert node.cloud_approved
    node.provider_id = "openai"  # approval was given for OpenRouter only
    assert not node.cloud_approved
    node.set_cloud_approval(False)
    assert "cloud_approved" not in node.parameters


def test_provider_destination_prefers_base_url_and_strips_secrets() -> None:
    class Provider:
        id = "acme"
        base_url = "https://user:secret@llm.acme.example:8443/v1/?key=abc#frag"

    assert provider_destination(Provider()) == ("https://llm.acme.example:8443/v1", "llm.acme.example:8443")
    assert provider_destination(None, "openrouter") == ("https://openrouter.ai/api/v1", "openrouter.ai")
    assert provider_destination(None, "openai")[1] == "api.openai.com"
    assert provider_destination(object(), "mystery-cloud") == ("", "mystery-cloud")


def test_consent_decision_coercion_fails_closed() -> None:
    assert ConsentDecision.coerce("allow_once") is ConsentDecision.ALLOW_ONCE
    assert ConsentDecision.coerce(" ALLOW_RUN ") is ConsentDecision.ALLOW_RUN
    assert ConsentDecision.coerce(ConsentDecision.DENY) is ConsentDecision.DENY
    for value in (None, True, "yes", 1, "allow"):
        assert ConsentDecision.coerce(value) is ConsentDecision.DENY


def test_format_size() -> None:
    assert format_size(512) == "512 B"
    assert format_size(120 * 1024) == "120 KB"
    assert format_size(int(1.5 * 1024 * 1024)) == "1.5 MB"
