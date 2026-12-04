"""Labs page helpers without widgets: input parsing, backend filtering and target labels."""

from __future__ import annotations

import pytest

from noelle.app.ui.widgets.labs_common import Backend, cloud_model_matches, unique_targets
from noelle.app.ui.widgets.labs_embedding import parse_k_values
from noelle.app.ui.widgets.labs_stt import parse_snr_levels


def test_parse_k_values() -> None:
    assert parse_k_values("10, 1 5;5") == [1, 5, 10]
    for bad in ("", "0", "a, 2", "-3"):
        with pytest.raises(ValueError):
            parse_k_values(bad)


def test_parse_snr_levels() -> None:
    assert parse_snr_levels("20, 10dB 5 -5 10") == [20.0, 10.0, 5.0, -5.0]
    assert parse_snr_levels("  ") == []
    with pytest.raises(ValueError):
        parse_snr_levels("loud")


@pytest.mark.parametrize(("modality", "model", "expected"), [
    ("embedding", "text-embedding-3-small", True),
    ("embedding", "gemini-embedding-2", True),
    ("embedding", "gpt-4o", False),
    ("stt", "whisper-1", True),
    ("stt", "tts-1", False),
    ("tts", "tts-1-hd", True),
    ("tts", "gpt-4o-mini", False),
    ("vision", "gpt-4o", True),
    ("vision", "o3-mini", False),
    ("vision", "deepseek/deepseek-chat", False),
    ("vision", "qwen/qwen2.5-vl-72b-instruct", True),
    ("vision", "text-embedding-3-large", False),
    ("unknown", "gpt-4o", False),
])
def test_cloud_model_matches(modality: str, model: str, expected: bool) -> None:
    assert cloud_model_matches(modality, model) is expected


def test_unique_targets_keep_labels_distinct() -> None:
    backends = [Backend("local", "a", "Same", True), Backend("openai", "b", "Same", False, "api.openai.com"),
                Backend("local", "c", "Other", True)]
    targets = unique_targets(backends)
    assert [t.label for t in targets] == ["Same", "Same #2", "Other"]
    assert [(t.provider_id, t.model_id) for t in targets] == [("local", "a"), ("openai", "b"), ("local", "c")]
