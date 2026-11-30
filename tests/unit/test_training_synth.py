"""Synthetic data: fake generator backend, filters, dedupe, ChatML output and cloud consent."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from noelle.training import synth
from noelle.training.dataset import analyze_dataset
from noelle.training.synth import (
    CloudConsentError,
    CloudGenerator,
    SynthCancelled,
    SynthError,
    SynthOptions,
    WorkerGenerator,
    generate_dataset,
    parse_pairs,
)

PARAGRAPH = ("Noelle is a desktop studio for running language models locally. It keeps models, datasets and "
             "training runs on the user's machine and only contacts the network when the user downloads a model. "
             "The training studio fine-tunes text models with LoRA and records every checkpoint in a manifest.")


class FakeGenerator:
    """Scripted replies; records how many prompts it saw (never inspected by the pipeline's logs)."""

    name = "fake"
    is_local = True

    def __init__(self, replies: list[str], weak: str = "Something vague about software.") -> None:
        self.replies = list(replies)
        self.weak = weak
        self.calls = 0
        self.cancelled = False

    def generate(self, messages: list[dict[str, str]], *, max_new_tokens: int, temperature: float) -> str:
        self.calls += 1
        if messages[0]["content"] == synth.REJECTED_SYSTEM:
            return self.weak
        return self.replies.pop(0) if self.replies else "[]"

    def cancel(self) -> None:
        self.cancelled = True


def _documents(tmp_path: Path, count: int = 2) -> list[Path]:
    paths = []
    for index in range(count):
        path = tmp_path / f"doc{index}.md"
        path.write_text(f"# Part {index}\n\n{PARAGRAPH}\n", encoding="utf-8")
        paths.append(path)
    return paths


def _pairs(*items: tuple[str, str]) -> str:
    return json.dumps([{"question": q, "answer": a} for q, a in items])


def test_generates_deduped_filtered_chatml(tmp_path: Path) -> None:
    replies = [
        "```json\n" + _pairs(("What does Noelle keep on the user's machine?",
                              "Models, datasets and training runs stay on the user's machine."),
                             ("Is it?", "Yes."),  # too short
                             ("When does Noelle contact the network?",
                              "I'm sorry, but I cannot answer questions about that excerpt.")) + "\n```",
        _pairs(("What does noelle keep on the user's machine?!",  # duplicate after normalization
                "It keeps models and datasets locally."),
               ("How does the training studio fine-tune text models?",
                "It fine-tunes text models with LoRA and records each checkpoint in a manifest.")),
    ]
    generator = FakeGenerator(replies)
    output = tmp_path / "out" / "synthetic.jsonl"
    progress: list[dict[str, Any]] = []
    report = generate_dataset(_documents(tmp_path), output, generator,
                              SynthOptions(pairs_per_chunk=3, min_chunk_chars=50), on_progress=progress.append)
    assert report.chunks == 2 and report.processed_chunks == 2
    assert report.accepted == 2
    assert report.rejected == {"too_short": 1, "refusal": 1, "duplicate": 1}
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert all(row["source"] == "synthetic" and [m["role"] for m in row["messages"]] == ["user", "assistant"]
               for row in rows)
    analysis = analyze_dataset(output)  # compatible with `noelle train prepare`
    assert analysis.valid == 2 and analysis.invalid == 0 and analysis.schema == "chat"
    assert progress[-1] == {"stage": "generating", "chunk": 2, "chunks": 2, "accepted": 2, "pairs": 0, "rejected": 3}
    for update in progress:  # progress carries counts only, never sample text
        assert all(isinstance(value, (int, str)) for value in update.values())
        assert "Noelle" not in json.dumps(update)


def test_preference_pairs_and_language_filter(tmp_path: Path) -> None:
    replies = [_pairs(("What does the training studio record for every run?",
                       "It records every checkpoint of a run in a manifest."),
                      ("¿Qué guarda Noelle en la máquina del usuario y cómo lo hace?",
                       "Guarda los modelos y los datos en la máquina del usuario, sin enviarlos a la red."))]
    generator = FakeGenerator(replies, weak="It records some things somewhere, probably.")
    output = tmp_path / "synthetic.jsonl"
    report = generate_dataset(_documents(tmp_path, 1), output, generator,
                              SynthOptions(min_chunk_chars=50, preference_pairs=True, language="en",
                                           system_prompt="You are Noelle's assistant."))
    assert report.accepted == 1 and report.pairs == 1 and report.rejected == {"language": 1}
    pairs_path = Path(report.pairs_path or "")
    assert pairs_path.name == "synthetic.dpo.jsonl"
    pair = json.loads(pairs_path.read_text(encoding="utf-8").splitlines()[0])
    assert pair["prompt"][0] == {"role": "system", "content": "You are Noelle's assistant."}
    assert pair["chosen"][0]["content"] != pair["rejected"][0]["content"]
    dpo_report = analyze_dataset(pairs_path, mode="dpo")
    assert dpo_report.valid == 1 and dpo_report.invalid == 0


def test_cancel_keeps_partial_results(tmp_path: Path) -> None:
    cancel = threading.Event()
    generator = FakeGenerator([_pairs(("What does Noelle keep locally on the machine?",
                                       "Models, datasets and training runs are kept locally."))] * 2)

    def progress(update: dict[str, Any]) -> None:
        cancel.set()

    output = tmp_path / "partial.jsonl"
    report = generate_dataset(_documents(tmp_path), output, generator, SynthOptions(min_chunk_chars=50),
                              on_progress=progress, cancel_event=cancel)
    assert report.cancelled and report.processed_chunks == 1 and report.accepted == 1
    assert len(output.read_text(encoding="utf-8").splitlines()) == 1


def test_repeated_generation_failures_abort(tmp_path: Path) -> None:
    class Broken(FakeGenerator):
        def generate(self, messages: list[dict[str, str]], **_: Any) -> str:
            raise SynthError("runtime unavailable")

    docs = [tmp_path / f"d{i}.txt" for i in range(4)]
    for path in docs:
        path.write_text(PARAGRAPH, encoding="utf-8")
    with pytest.raises(SynthError, match="keeps failing"):
        generate_dataset(docs, tmp_path / "x.jsonl", Broken([]), SynthOptions(min_chunk_chars=50))


def test_documents_errors_are_reported_without_content(tmp_path: Path) -> None:
    (tmp_path / "notes.xyz").write_text("ignored", encoding="utf-8")
    with pytest.raises(SynthError, match="No readable text"):
        generate_dataset([tmp_path / "notes.xyz", tmp_path / "missing.md"], tmp_path / "o.jsonl",
                         FakeGenerator([]), SynthOptions())


def test_parse_pairs_accepts_common_reply_shapes() -> None:
    assert parse_pairs('Sure! [{"question": "A?", "answer": "B."}]') == [("A?", "B.")]
    lines = '{"q": "One?", "a": "Uno."},\n{"instruction": "Two?", "response": "Dos."}'
    assert parse_pairs(lines) == [("One?", "Uno."), ("Two?", "Dos.")]
    blocks = "1. Q: First question?\nA: First answer.\n2. Q: Second?\nA: Second answer."
    assert parse_pairs(blocks) == [("First question?", "First answer."), ("Second?", "Second answer.")]
    assert parse_pairs("no pairs here") == []


def test_language_detection_is_conservative() -> None:
    assert synth.detect_language("What is the capital of the country and how is it governed today") == "en"
    assert synth.detect_language("Apa yang dimaksud dengan model bahasa dan bagaimana cara kerjanya") == "id"
    assert synth.detect_language("Short text") is None


# ------------------------------------------------------------------ backends


def test_cloud_generation_refuses_without_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    import noelle.providers.registry as registry

    def forbidden(_provider_id: str) -> Any:
        raise AssertionError("no provider may be built without consent")

    monkeypatch.setattr(registry, "get_provider", forbidden)
    with pytest.raises(CloudConsentError, match="Opt in explicitly"):
        CloudGenerator("openai", "gpt-4o-mini")
    with pytest.raises(CloudConsentError, match="Local only"):
        CloudGenerator("openai", "gpt-4o-mini", allow_cloud=True, local_only=True)


def test_cloud_generation_with_consent_uses_the_provider() -> None:
    class Provider:
        is_local = False

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def chat(self, messages: list[dict[str, str]], **params: Any) -> str:
            self.calls.append(params)
            return "[]"

    provider = Provider()
    with pytest.raises(SynthError, match="No API key"):
        CloudGenerator("openai", "m", allow_cloud=True, provider=provider, key_check=lambda _p: False)
    generator = CloudGenerator("openai", "gpt-4o-mini", allow_cloud=True, provider=provider,
                               key_check=lambda _p: True)
    assert not generator.is_local and generator.name == "cloud:openai"
    assert generator.generate([{"role": "user", "content": "x"}], max_new_tokens=64, temperature=0.2) == "[]"
    assert provider.calls == [{"model": "gpt-4o-mini", "max_tokens": 64, "temperature": 0.2}]


class FakeClient:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.messages = messages
        self.requests: list[tuple[str, dict[str, Any], str | None]] = []
        self.stopped: list[str] = []

    def stream(self, cmd: str, payload: dict[str, Any], *, timeout: float | None = None,
               request_id: str | None = None) -> Any:
        self.requests.append((cmd, payload, request_id))
        yield from self.messages

    def stop(self, target_id: str | None = None) -> dict[str, Any]:
        self.stopped.append(str(target_id))
        return {}


def test_worker_generator_streams_generate_stream_events() -> None:
    client = FakeClient([{"event": "STATUS", "payload": {"stage": "load"}},
                         {"event": "TOKEN_STREAM", "payload": {"text": "Hel"}},
                         {"event": "TOKEN_STREAM", "payload": {"text": "lo"}},
                         {"event": "GENERATION_COMPLETE", "payload": {"metrics": {}}}])
    generator = WorkerGenerator({"model_id": "org/tiny", "task": "text-generation"}, client=client)
    text = generator.generate([{"role": "user", "content": "Hi"}], max_new_tokens=32, temperature=0.5)
    assert text == "Hello"
    command, payload, request_id = client.requests[0]
    assert command == "GENERATE_STREAM" and request_id
    assert payload["model_id"] == "org/tiny" and payload["params"] == {"max_new_tokens": 32, "temperature": 0.5}


def test_worker_generator_errors_and_cancellation() -> None:
    failing = WorkerGenerator({"model_id": "m"}, client=FakeClient([{"event": "ERROR",
                                                                     "payload": {"message": "OOM"}}]))
    with pytest.raises(SynthError, match="OOM"):
        failing.generate([], max_new_tokens=8, temperature=0.1)
    cancelled = WorkerGenerator({"model_id": "m"}, client=FakeClient([{"event": "ERROR",
                                                                       "payload": {"code": "CANCELLED"}}]))
    with pytest.raises(SynthCancelled):
        cancelled.generate([], max_new_tokens=8, temperature=0.1)

    class Blocking(FakeClient):
        def stream(self, cmd: str, payload: dict[str, Any], **kwargs: Any) -> Any:
            self.requests.append((cmd, payload, kwargs.get("request_id")))
            generator.cancel()  # the UI's Cancel button while a request is in flight
            yield {"event": "GENERATION_COMPLETE", "payload": {"text": "partial"}}

    client = Blocking([])
    generator = WorkerGenerator({"model_id": "m"}, client=client)
    assert generator.generate([], max_new_tokens=8, temperature=0.1) == "partial"
    assert client.stopped == [client.requests[0][2]]
    with pytest.raises(SynthError, match="model runtime is not running"):
        WorkerGenerator({"model_id": "m"})
    with pytest.raises(SynthError, match="Choose a local"):
        WorkerGenerator({}, client=client)


def test_options_validation() -> None:
    with pytest.raises(SynthError, match="Pairs per chunk"):
        SynthOptions(pairs_per_chunk=0).validate()
    with pytest.raises(SynthError, match="Language check"):
        SynthOptions(language="xx").validate()
