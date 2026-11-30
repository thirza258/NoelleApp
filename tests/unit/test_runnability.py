"""Shared runnability rules: fixture matrix for every family."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from noelle.runtime import capabilities, runnability
from noelle.runtime.model_manager import ModelManager, ModelSpec

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "checkpoints"


def _fixture(family: str, case: str) -> tuple[Path, list[str], dict[str, Any]]:
    root = FIXTURES / family / case
    files = runnability.file_names(root)
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        config = {}
    return root, files, config


def _verdict(family: str, case: str, *, library: str | None, gated: bool = False,
             has_access: bool | None = None) -> runnability.RunnabilityResult:
    root, files, config = _fixture(family, case)
    return runnability.assess(family=family, library=library, files=files, config=config, gated=gated,
                              has_access=has_access, facts=runnability.collect_runtime_facts())


@pytest.mark.parametrize("family, case, library, expected", [
    ("text", "good", "transformers", runnability.RUNNABLE),
    ("text", "unknown-model-type", "transformers", runnability.NEEDS_NEWER_RUNTIME),
    ("text", "remote-code", "transformers", runnability.REMOTE_CODE),
    ("text", "onnx-only", "onnx", runnability.UNSUPPORTED_LIBRARY),
    ("vision", "good", "transformers", runnability.RUNNABLE),
    ("vision", "not-vlm", "transformers", runnability.UNSUPPORTED_LIBRARY),
    ("vision", "ultralytics", "ultralytics", runnability.UNSUPPORTED_LIBRARY),
    ("asr", "good", "transformers", runnability.RUNNABLE),
    ("asr", "nemo", "nemo", runnability.UNSUPPORTED_LIBRARY),
    ("asr", "ctranslate2", "ctranslate2", runnability.NEEDS_COMPONENT),
    ("tts", "good", "transformers", runnability.RUNNABLE),
    ("tts", "kokoro", None, runnability.UNSUPPORTED_LIBRARY),
    # OmniVoice is recognised by its config model_type; it needs its own environment (none in tests).
    ("tts", "omnivoice", None, runnability.NEEDS_COMPONENT),
    ("tts", "omnivoice", "omnivoice", runnability.NEEDS_COMPONENT),
    ("diffusion", "good", "diffusers", runnability.RUNNABLE),
    ("diffusion", "single-file", "diffusers", runnability.RUNNABLE),
    ("embedding", "good", "sentence-transformers", runnability.RUNNABLE),
    ("embedding", "model2vec", "model2vec", runnability.NEEDS_COMPONENT),
    ("embedding", "unknown-st", "sentence-transformers", runnability.NEEDS_NEWER_RUNTIME),
])
def test_fixture_matrix(family: str, case: str, library: str | None, expected: str) -> None:
    verdict = _verdict(family, case, library=library)
    assert verdict.verdict == expected, verdict.to_dict()


def test_native_engines_are_runnable_or_need_their_component() -> None:
    kokoro = _verdict("tts", "kokoro", library="kokoro")
    assert kokoro.verdict in (runnability.RUNNABLE, runnability.NEEDS_COMPONENT)
    assert kokoro.engine == "kokoro"
    faster = _verdict("asr", "ctranslate2", library="ctranslate2")
    assert faster.verdict in (runnability.RUNNABLE, runnability.NEEDS_COMPONENT)
    assert faster.engine == "faster-whisper"
    model2vec = _verdict("embedding", "model2vec", library="model2vec")
    assert model2vec.verdict in (runnability.RUNNABLE, runnability.NEEDS_COMPONENT)
    assert model2vec.engine == "model2vec"


def test_gguf_only_is_runnable_or_needs_the_component() -> None:
    verdict = _verdict("text", "gguf-only", library="gguf")
    assert verdict.verdict in (runnability.RUNNABLE, runnability.NEEDS_COMPONENT)
    assert verdict.engine == "llama.cpp"


def test_unknown_metadata_stays_supported_until_the_detail_page() -> None:
    verdict = runnability.assess(family="text", library="transformers", files=[], config={}, facts=None)
    assert verdict.verdict == runnability.UNKNOWN and verdict.supported


def test_gated_without_access_is_blocked() -> None:
    root, files, config = _fixture("diffusion", "good")
    verdict = runnability.assess(family="diffusion", library="diffusers", files=files, config=config,
                                 gated=True, has_access=False, facts=runnability.collect_runtime_facts())
    assert verdict.verdict == runnability.GATED_NO_ACCESS and not verdict.supported


def test_capabilities_use_the_same_verdict() -> None:
    facts = runnability.collect_runtime_facts()
    root, files, config = _fixture("text", "good")
    summary = SimpleNamespace(id="org/good", pipeline_tag="text-generation", library_name="transformers",
                              tags=[], siblings=[{"name": name} for name in files], config=config, gated=False,
                              card_data={}, gguf=None, base_models=[], is_adapter=False, param_count=None,
                              weight_bytes=None, license=None)
    cap = capabilities.analyze(summary, config, runtime_facts=facts)
    assert cap.verdict == runnability.RUNNABLE and cap.supported and cap.runtimes == ("transformers",)

    _, kokoro_files, kokoro_config = _fixture("tts", "kokoro")
    kokoro = SimpleNamespace(id="hexgrad/Kokoro-82M", pipeline_tag="text-to-speech", library_name=None, tags=[],
                             siblings=[{"name": name} for name in kokoro_files], config=kokoro_config, gated=False,
                             card_data={}, gguf=None, base_models=[], is_adapter=False, param_count=None,
                             weight_bytes=None, license=None)
    cap = capabilities.analyze(kokoro, kokoro_config, runtime_facts=facts)
    assert cap.verdict == runnability.UNSUPPORTED_LIBRARY and not cap.supported


def test_worker_accepts_extensionless_gguf_blobs(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Ollama stores GGUF blobs as ``sha256-<digest>`` without an extension."""
    facts = runnability.RuntimeFacts(backends={"llama.cpp": True})
    monkeypatch.setattr(runnability, "collect_runtime_facts", lambda: facts)
    spec = ModelSpec(model_id="ollama--llama3--latest", task="text-generation", gguf_file="sha256-abc123",
                     library_name=None)
    ModelManager._check_runnability(spec, str(tmp_path))  # must not raise Unsupported


def test_capabilities_report_the_native_engine() -> None:
    summary = SimpleNamespace(id="hexgrad/Kokoro-82M", pipeline_tag="text-to-speech", library_name="kokoro",
                              tags=[], siblings=[{"name": "model.safetensors"}], config={}, gated=False,
                              card_data={}, gguf=None, base_models=[], is_adapter=False, param_count=None,
                              weight_bytes=None, license=None)
    cap = capabilities.analyze(summary, {}, runtime_facts=runnability.collect_runtime_facts())
    assert cap.verdict in (runnability.RUNNABLE, runnability.NEEDS_COMPONENT)
    assert cap.runtimes == ("kokoro",)


def test_worker_check_raises_typed_errors() -> None:
    from noelle.runtime.errors import DependencyMissing, NeedsNewerRuntime, RemoteCodeBlocked, Unsupported

    facts = runnability.collect_runtime_facts()
    runnability.collect_runtime_facts.cache_clear()  # keep the next call deterministic after monkeypatching if needed
    try:
        ModelManager._check_runnability(ModelSpec(model_id="hexgrad/Kokoro-82M", task="text-to-speech"),
                                        str(FIXTURES / "tts" / "kokoro"))
        raise AssertionError("Kokoro must not pass the worker check")
    except Unsupported:
        pass
    with pytest.raises(DependencyMissing) as missing:  # recognised, but its own environment is not built yet
        ModelManager._check_runnability(ModelSpec(model_id="k2-fsa/OmniVoice", task="text-to-speech"),
                                        str(FIXTURES / "tts" / "omnivoice"))
    assert missing.value.extra.get("component") == "omnivoice"
    with pytest.raises(NeedsNewerRuntime):
        ModelManager._check_runnability(ModelSpec(model_id="org/new", task="text-generation",
                                                  library_name="transformers"),
                                        str(FIXTURES / "text" / "unknown-model-type"))
    with pytest.raises(RemoteCodeBlocked):
        ModelManager._check_runnability(ModelSpec(model_id="org/custom", task="text-generation",
                                                  library_name="transformers"),
                                        str(FIXTURES / "text" / "remote-code"))
    assert facts  # collected (and cached) without raising


def test_downloader_gated_preflight_emits_one_terminal_event(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from huggingface_hub.errors import GatedRepoError

    from noelle.runtime import downloader

    response = httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co/org/gated"))
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(downloader, "emit", events.append)

    class FakeApi:
        def __init__(self, token: Any = None) -> None:
            pass

        def model_info(self, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(gated=True, sha="abc123", siblings=[])

        def auth_check(self, *args: Any, **kwargs: Any) -> None:
            raise GatedRepoError("gated", response=response)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    args = argparse.Namespace(repo_id="stabilityai/stable-audio-3-small-sfx", revision=None, include=None,
                              exclude=None, local_dir=None, dry_run=False, max_workers=1, retries=1,
                              no_verify=True)
    assert downloader.run(args) == 1
    assert [event.get("code") for event in events] == ["GATED"]
    assert events[0]["url"] == "https://huggingface.co/stabilityai/stable-audio-3-small-sfx"
    assert "not approved" in events[0]["message"] or "gated" in events[0]["message"].lower()


def test_downloader_does_not_retry_http_403() -> None:
    import httpx

    from noelle.runtime import downloader

    response = httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co/org/model"))
    error = httpx.HTTPStatusError("403 Client Error: Cannot access gated repo", request=response.request,
                                  response=response)
    assert downloader._http_status(error) == 403
    assert downloader._is_gated_error(error) is True
    assert downloader._is_retryable(error) is False


def test_environment_plan_targets_the_missing_engine() -> None:
    from noelle.runtime.agent.environment_planner import plan_for_verdict

    component = runnability.RunnabilityResult(runnability.NEEDS_COMPONENT, family="diffusion",
                                              engine="diffusers", reason="missing")
    plan = plan_for_verdict(component)
    assert plan is not None and plan.actionable and plan.profiles == ("diffusion",)
    newer = runnability.RunnabilityResult(runnability.NEEDS_NEWER_RUNTIME, engine="transformers",
                                          model_type="brand_new")
    plan = plan_for_verdict(newer)
    assert plan is not None and plan.recreate and plan.packages == ("transformers",)
    unsupported = runnability.RunnabilityResult(runnability.UNSUPPORTED_LIBRARY, library="kokoro")
    assert plan_for_verdict(unsupported) is None


# ---------------------------------------------------------------------------
# OmniVoice (isolated environment) and Stable Audio 3 (in-process native engine)
# ---------------------------------------------------------------------------


def _fake_environment(name: str, profiles: list[str]) -> Path:
    """A ready-looking environment folder: manifest + interpreter file, nothing installed."""
    from noelle import paths
    from noelle.runtime import environment_manager

    root = paths.environments_dir() / name
    python = environment_manager.python_path(root)
    python.parent.mkdir(parents=True)
    python.write_text("")
    (root / "pyvenv.cfg").write_text("home = /usr/bin\n")
    environment_manager.write_manifest(root, {"name": name, "profiles": profiles, "created_at": 1.0})
    return root


@pytest.mark.parametrize("library", [None, "omnivoice"])
def test_omnivoice_needs_its_environment_then_runs(library: str | None) -> None:
    root, files, config = _fixture("tts", "omnivoice")
    verdict = runnability.assess(family="tts", library=library, files=files, config=config,
                                 facts=runnability.collect_runtime_facts())
    assert verdict.verdict == runnability.NEEDS_COMPONENT and verdict.supported
    assert verdict.engine == "omnivoice"
    assert verdict.remediation == {"action": "install_component", "engine": "omnivoice",
                                   "environment": "omnivoice", "switch_worker": False}
    assert "CC-BY-NC" in (verdict.license_notice or "") and "non-commercial" in verdict.license_notice
    assert "CC-BY-NC" in (verdict.hint or "") and "omnivoice" in verdict.hint
    assert verdict.to_dict()["license_notice"] == verdict.license_notice

    _fake_environment("auto-omnivoice", ["base", "omnivoice"])  # any name: matched by profile
    ready = runnability.assess(family="tts", library=library, files=files, config=config,
                               facts=runnability.collect_runtime_facts())
    assert ready.verdict == runnability.RUNNABLE and ready.engine == "omnivoice"
    assert "non-commercial" in (ready.license_notice or "") and "CC-BY-NC" in (ready.hint or "")


def test_omnivoice_ignores_environments_without_its_profile() -> None:
    _fake_environment("kokoro-env", ["base", "kokoro"])
    root, files, config = _fixture("tts", "omnivoice")
    verdict = runnability.assess(family="tts", library="omnivoice", files=files, config=config)
    assert verdict.verdict == runnability.NEEDS_COMPONENT


def test_omnivoice_worker_check_passes_once_the_environment_exists() -> None:
    _fake_environment("voices", ["base", "omnivoice"])
    verdict = ModelManager._check_runnability(ModelSpec(model_id="k2-fsa/OmniVoice", task="text-to-speech"),
                                              str(FIXTURES / "tts" / "omnivoice"))
    assert verdict.verdict == runnability.RUNNABLE and verdict.engine == "omnivoice"


def test_stable_audio_verdicts_and_license() -> None:
    root, files, config = _fixture("tts", "stable-audio-3")
    missing = runnability.assess(family="tts", library="stable-audio-3", files=files, config=config,
                                 facts=runnability.RuntimeFacts(backends={"stable-audio": False}))
    assert missing.verdict == runnability.NEEDS_COMPONENT and missing.engine == "stable-audio"
    assert missing.remediation == {"action": "install_component", "engine": "stable-audio"}
    assert "stable-audio" in (missing.hint or "") and "Stability AI Community License" in missing.hint
    assert "Gemma" in (missing.license_notice or "")

    installed = runnability.assess(family="tts", library="stable-audio-3", files=files, config=config,
                                   facts=runnability.RuntimeFacts(backends={"stable-audio": True}))
    assert installed.verdict == runnability.RUNNABLE and installed.license_notice

    gated = runnability.assess(family="tts", library="stable-audio-3", files=files, config=config, gated=True,
                               has_access=False, facts=runnability.RuntimeFacts(backends={"stable-audio": True}))
    assert gated.verdict == runnability.GATED_NO_ACCESS and not gated.supported
    assert "Stability AI Community License" in (gated.license_notice or "")
    assert "accept the licence" in (gated.hint or "")


def test_stable_audio_hub_summary_uses_the_native_engine() -> None:
    summary = SimpleNamespace(id="stabilityai/stable-audio-3-small-sfx", pipeline_tag="text-to-audio",
                              library_name="stable-audio-3", siblings=[{"name": "model_config.json"},
                                                                       {"name": "model.safetensors"}],
                              config={}, gated="auto")
    verdict = runnability.assess_model(summary, facts=runnability.RuntimeFacts(backends={"stable-audio": False}))
    assert verdict.verdict == runnability.NEEDS_COMPONENT and verdict.gated
    blocked = runnability.assess_model(summary, has_access=False)
    assert blocked.verdict == runnability.GATED_NO_ACCESS


def test_native_engine_lookup_and_known_libraries() -> None:
    assert runnability.native_engine("tts", "omnivoice") == "omnivoice"
    assert runnability.native_engine("tts", None, "omnivoice") == "omnivoice"
    assert runnability.native_engine("tts", "transformers", "omnivoice") is None
    assert runnability.native_engine("tts", "stable-audio-3") == "stable-audio"
    assert runnability.native_engine("text", "omnivoice") is None
    known = runnability.known_libraries()
    assert {"transformers", "kokoro", "omnivoice", "stable-audio-3", "diffusers"} <= known
    assert "ultralytics" not in known and "stable-audio-tools" not in known


def test_collected_facts_report_the_new_native_backends() -> None:
    runnability.clear_runtime_facts_cache()
    try:
        facts = runnability.collect_runtime_facts()
    finally:
        runnability.clear_runtime_facts_cache()
    assert "stable-audio" in facts.backends and "omnivoice" in facts.backends
    assert facts.backends["omnivoice"] is False  # no environment in the isolated NOELLE_HOME


def test_environment_plans_for_the_new_engines() -> None:
    from noelle.runtime.agent.environment_planner import plan_for_payload, plan_for_verdict

    omnivoice = runnability.RunnabilityResult(runnability.NEEDS_COMPONENT, family="tts", engine="omnivoice")
    plan = plan_for_verdict(omnivoice)
    assert plan is not None and plan.actionable and plan.profiles == ("omnivoice",)
    assert plan.switch_worker is False and plan.to_dict()["switch_worker"] is False
    assert "torch==2.8.0" in plan.packages and "omnivoice" in plan.packages
    assert plan.suggested_name() == "auto-omnivoice"

    stable = runnability.RunnabilityResult(runnability.NEEDS_COMPONENT, family="tts", engine="stable-audio")
    plan = plan_for_verdict(stable)
    assert plan is not None and plan.profiles == ("stable-audio",) and plan.switch_worker is True

    from_error = plan_for_payload({"code": "DEPENDENCY_MISSING", "component": "omnivoice"})
    assert from_error is not None and from_error.profiles == ("omnivoice",) and not from_error.switch_worker
    assert plan_for_verdict(runnability.RunnabilityResult(runnability.UNSUPPORTED_LIBRARY, library="x")) is None