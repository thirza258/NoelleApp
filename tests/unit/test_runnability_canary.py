"""Nightly runnability canary: metadata-only Hub scan, Markdown summary and its workflow (fake HfApi)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml

from noelle.runtime import runnability, tasks

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "runnability_canary.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "canary.yml"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("runnability_canary_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


canary = _load_script()


def _model(model_id: str, tag: str, library: str | None, *, trending: float = 1.0, gated: Any = False) -> Any:
    # Shaped like huggingface_hub.ModelInfo from list_models(expand=...): no siblings, no config.
    return SimpleNamespace(id=model_id, pipeline_tag=tag, library_name=library, tags=[library or "x"],
                           gated=gated, trending_score=trending, siblings=None, config=None)


CATALOG: dict[str, list[Any]] = {
    "text-generation": [_model("org/llm", "text-generation", "transformers", trending=9),
                        _model("org/llm-gguf", "text-generation", "gguf", trending=8),
                        _model("org/onnx-llm", "text-generation", "onnx", trending=7)],
    "image-text-to-text": [_model("org/vlm", "image-text-to-text", "transformers", trending=5)],
    "object-detection": [_model("Ultralytics/YOLO11", "object-detection", "ultralytics", trending=6),
                         _model("Ultralytics/YOLOv8", "object-detection", "ultralytics", trending=4)],
    "image-classification": [_model("timm/vit", "image-classification", "timm", trending=3)],
    "image-to-text": [],
    "automatic-speech-recognition": [_model("nvidia/parakeet", "automatic-speech-recognition", "nemo", trending=7),
                                     _model("openai/whisper", "automatic-speech-recognition", "transformers")],
    "text-to-speech": [_model("hexgrad/Kokoro-82M", "text-to-speech", None, trending=9),
                       _model("k2-fsa/OmniVoice", "text-to-speech", "omnivoice", trending=8)],
    "text-to-audio": [_model("stabilityai/stable-audio-3-small-sfx", "text-to-audio", "stable-audio-3",
                             trending=5, gated="auto")],
    "text-to-image": [_model("org/sd", "text-to-image", "diffusers", trending=3)],
    "image-to-image": [_model("org/comfy", "image-to-image", "comfyui", trending=2)],
    "sentence-similarity": [_model("org/st", "sentence-similarity", "sentence-transformers")],
    "feature-extraction": [_model("org/m2v", "feature-extraction", "model2vec")],
}


class FakeHfApi:
    def __init__(self, catalog: dict[str, list[Any]] | None = None, *, fail: set[str] | None = None) -> None:
        self.catalog = CATALOG if catalog is None else catalog
        self.fail = fail or set()
        self.calls: list[dict[str, Any]] = []

    def list_models(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        tag = kwargs.get("pipeline_tag")
        if tag in self.fail or "*" in self.fail:
            raise ConnectionError(f"Hub unreachable for {tag}")
        return iter(self.catalog.get(tag, [])[: kwargs.get("limit") or None])


def test_canary_queries_every_discover_category_with_metadata_only() -> None:
    api = FakeHfApi()
    report = canary.run_canary(api, limit=12)
    assert [category.key for category in report.categories] == [m.key for m in tasks.MODALITIES]
    queried = {call["pipeline_tag"] for call in api.calls}
    assert queried == {tag for modality in tasks.MODALITIES for tag in modality.pipeline_tags}
    for call in api.calls:
        assert call["sort"] == "trending_score"
        assert set(call["expand"]) >= {"library_name", "tags", "pipeline_tag", "gated"}
        assert "siblings" not in call["expand"] and "config" not in call["expand"]
        assert not call.get("full") and not call.get("fetch_config")
    vision = next(call for call in api.calls if call["pipeline_tag"] == "object-detection")
    assert vision["limit"] == 10  # Discover's split: max(10, limit // number of tags)


def test_summary_lists_unsupported_shares_and_unknown_libraries(tmp_path: Path) -> None:
    report = canary.run_canary(FakeHfApi(), limit=30)
    by_key = {category.key: category for category in report.categories}
    text_category = by_key["text"]
    assert text_category.total == 3 and text_category.count(runnability.UNSUPPORTED_LIBRARY) == 1
    assert abs(text_category.unsupported_share - 1 / 3) < 1e-9
    vision = by_key["vision"]
    assert vision.count(runnability.UNSUPPORTED_LIBRARY) == 3  # ultralytics x2, timm
    audio = {row.model_id: row for row in by_key["audio"].rows}
    assert audio["k2-fsa/OmniVoice"].verdict == runnability.NEEDS_COMPONENT  # no omnivoice environment
    assert audio["stabilityai/stable-audio-3-small-sfx"].verdict == runnability.RUNNABLE  # facts unknown
    assert audio["stabilityai/stable-audio-3-small-sfx"].gated is True
    assert audio["nvidia/parakeet"].verdict == runnability.UNSUPPORTED_LIBRARY
    assert audio["hexgrad/Kokoro-82M"].verdict == runnability.UNKNOWN  # no library, no config in list data

    unknown = {library: (count, labels) for library, count, labels, _example in report.unknown_libraries()}
    assert unknown == {"ultralytics": (2, ["Vision & Multimodal"]), "onnx": (1, ["Text & Language"]),
                       "timm": (1, ["Vision & Multimodal"]), "nemo": (1, ["Audio & Speech"]),
                       "comfyui": (1, ["Diffusion & Synthesis"])}
    assert next(iter(report.unknown_libraries()))[0] == "ultralytics"  # most frequent first

    markdown = canary.render_markdown(report)
    assert "## UNSUPPORTED_LIBRARY share per category" in markdown
    assert "| Text & Language | text-generation | 3 | 1 | 33.3% |" in markdown
    assert "| `ultralytics` | 2 | Vision & Multimodal | `Ultralytics/YOLO11` |" in markdown
    assert "`omnivoice`" not in markdown.split("## Libraries not in")[1].split("## Unsupported models")[0]
    assert "`nvidia/parakeet` (nemo)" in markdown
    assert "Hub errors" not in markdown


def test_category_errors_are_reported_and_only_total_failure_is_an_error(tmp_path: Path,
                                                                         capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "out" / "summary.md"
    code = canary.main(["--limit", "5", "--output", str(output)], api=FakeHfApi(fail={"text-to-audio"}))
    assert code == 0
    text = output.read_text(encoding="utf-8")
    assert "## Hub errors" in text and "Audio & Speech / text-to-audio: ConnectionError" in text
    assert "| Audio & Speech |" in text  # the category still reports its other tags
    assert "# Runnability canary" in capsys.readouterr().out

    code = canary.main(["--output", str(output)], api=FakeHfApi(fail={"*"}))
    assert code == 1
    assert "every Hub query failed" in capsys.readouterr().err


def test_empty_hub_and_bad_arguments(tmp_path: Path) -> None:
    output = tmp_path / "summary.md"
    assert canary.main(["--output", str(output)], api=FakeHfApi(catalog={})) == 0
    text = output.read_text(encoding="utf-8")
    assert "n/a" in text and "None: every `library_name` seen maps to a Noelle engine." in text
    with pytest.raises(SystemExit):
        canary.main(["--limit", "0", "--output", str(output)], api=FakeHfApi())


PROBE = '''
import runpy
import sys
from types import SimpleNamespace

canary = runpy.run_path(sys.argv[1], run_name="canary_probe")


class Api:
    def list_models(self, **kwargs):
        tag = kwargs["pipeline_tag"]
        return iter([SimpleNamespace(id="k2-fsa/OmniVoice", pipeline_tag=tag, library_name="omnivoice", tags=[],
                                     gated=False, trending_score=1.0),
                     SimpleNamespace(id="org/" + tag, pipeline_tag=tag, library_name="ultralytics", tags=[],
                                     gated="auto", trending_score=0.5)])


report = canary["run_canary"](Api(), limit=5)
assert "ultralytics" in canary["render_markdown"](report)
# The workflow installs noelle with --no-deps plus huggingface_hub only: none of these may be needed.
forbidden = ("torch", "transformers", "numpy", "PySide6", "zmq", "psutil", "keyring", "yaml", "httpx",
             "huggingface_hub", "tzdata")
print(",".join(sorted(name for name in forbidden if name in sys.modules)))
'''


def test_script_needs_none_of_noelles_dependencies(tmp_path: Path) -> None:
    import os

    probe = tmp_path / "probe.py"
    probe.write_text(PROBE, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "NOELLE_HOME": str(tmp_path / "home")}
    result = subprocess.run([sys.executable, str(probe), str(SCRIPT)], capture_output=True, text=True, timeout=120,
                            cwd=str(tmp_path), env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_workflow_is_scheduled_and_secret_free() -> None:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = data.get("on", data.get(True))  # PyYAML reads the bare `on:` key as True
    assert "schedule" in triggers and "workflow_dispatch" in triggers
    assert triggers["schedule"][0]["cron"].split()[2:] == ["*", "*", "*"]  # daily
    job = data["jobs"]["canary"]
    steps = job["steps"]
    python = next(step for step in steps if str(step.get("uses", "")).startswith("actions/setup-python"))
    assert str(python["with"]["python-version"]) == "3.13"
    run_lines = "\n".join(str(step.get("run", "")) for step in steps)
    assert "--no-deps -e ." in run_lines and "huggingface_hub" in run_lines
    assert "torch" not in run_lines and "PySide6" not in run_lines
    assert "scripts/runnability_canary.py" in run_lines and "GITHUB_STEP_SUMMARY" in run_lines
    assert any(str(step.get("uses", "")).startswith("actions/upload-artifact") for step in steps)
    raw = WORKFLOW.read_text(encoding="utf-8")
    assert "secrets." not in raw
    assert "${{ github.event.inputs.limit" not in next(step["run"] for step in steps
                                                       if "runnability_canary.py" in str(step.get("run", "")))
    assert data["permissions"] == {"contents": "read"}
