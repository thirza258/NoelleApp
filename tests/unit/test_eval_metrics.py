"""Evaluation Lab quality metrics: perplexity with a fake causal LM, the hallucination heuristic,
summaries, thresholds, reports and the RUN_EVAL executor with fake engines (no real models)."""

from __future__ import annotations

import json
import math
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from noelle.runtime import evaluation as E
from noelle.runtime import evaluation_runner as R
from noelle.runtime.generation import GenerationResult
from noelle.runtime.preflight import MemoryBudget

# Next-token logits of a bigram model over a 4-word vocabulary: row = current token.
TABLE = [[2.0, 1.0, 0.0, -1.0],
         [0.0, 2.0, 1.0, 0.5],
         [1.0, 1.0, 1.0, 1.0],
         [-1.0, 0.0, 3.0, 0.0]]
VOCAB = {"<s>": 0, "red": 1, "green": 2, "blue": 3}


def log_softmax(row: list[float], index: int) -> float:
    return row[index] - math.log(sum(math.exp(v) for v in row))


def hand_perplexity(tokens: list[int], prefix: int | None = 0) -> float:
    sequence = ([prefix] if prefix is not None else []) + tokens
    logps = [log_softmax(TABLE[sequence[i - 1]], sequence[i]) for i in range(1, len(sequence))]
    return math.exp(-sum(logps) / len(logps))


@pytest.fixture()
def torch() -> Any:
    return pytest.importorskip("torch")


class BigramLM:
    """A causal LM whose logits at position t depend only on token t (so any window gives the same answer)."""

    def __init__(self, torch: Any, table: list[list[float]] = TABLE, keep_support: bool = True) -> None:
        self.torch = torch
        self.table = torch.tensor(table, dtype=torch.float32)
        self.device = torch.device("cpu")
        self.keep_support = keep_support
        self.calls: list[tuple[int, int | None]] = []

    def __call__(self, input_ids: Any, use_cache: bool = False, **kwargs: Any) -> Any:
        keep = kwargs.pop("logits_to_keep", None)
        if kwargs or (keep is not None and not self.keep_support):
            raise TypeError("unexpected keyword argument")
        self.calls.append((int(input_ids.shape[-1]), keep))
        logits = self.table[input_ids]  # [1, T, V]
        if keep:
            logits = logits[:, -keep:, :]
        return SimpleNamespace(logits=logits)


class WordTokenizer:
    def __init__(self, bos: int | None = 0, eos: int | None = None) -> None:
        self.bos_token_id = bos
        self.eos_token_id = eos

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, Any]:
        assert add_special_tokens is False
        return {"input_ids": [VOCAB[word] for word in text.split()]}


def engine(torch: Any, name: str = "transformers", **extra: Any) -> SimpleNamespace:
    values = {"engine": name, "model": BigramLM(torch), "tokenizer": WordTokenizer(), "config": {},
              "context_window": None}
    values.update(extra)
    return SimpleNamespace(**values)


# =========================================================================== perplexity
def test_perplexity_matches_the_hand_computed_value(torch: Any) -> None:
    text = "red green blue green"
    expected = hand_perplexity([1, 2, 3, 2])
    assert R.compute_perplexity(engine(torch), text) == pytest.approx(expected, rel=1e-6)
    # first prediction: p(red | <s>) = exp(1) / (e^2 + e^1 + e^0 + e^-1)
    assert R.compute_perplexity(engine(torch), "red") == pytest.approx(
        math.exp(-(1.0 - math.log(sum(math.exp(v) for v in TABLE[0])))), rel=1e-6)


@pytest.mark.parametrize(("window", "stride"), [(2, None), (3, 1), (3, 2), (4, None), (1024, None)])
def test_sliding_window_scores_every_token_once(torch: Any, window: int, stride: int | None) -> None:
    tokens = [1, 2, 3, 2, 1, 1, 3, 3, 2, 1, 2, 3]
    model = BigramLM(torch)
    value = R.perplexity_from_ids(model, tokens, prefix_id=0, window=window, stride=stride)
    assert value == pytest.approx(hand_perplexity(tokens), rel=1e-6)
    assert all(length <= window for length, _keep in model.calls)


def test_window_two_runs_one_forward_pass_per_token(torch: Any) -> None:
    model = BigramLM(torch)
    R.perplexity_from_ids(model, [1, 2, 3, 2], prefix_id=0, window=2)
    assert model.calls == [(2, 2)] * 4  # one context token + one target, last two logit rows kept


def test_context_window_caps_the_window_and_logits_to_keep_is_optional(torch: Any) -> None:
    capped = engine(torch, context_window=3)
    assert R.compute_perplexity(capped, "red green blue green blue") == pytest.approx(
        hand_perplexity([1, 2, 3, 2, 3]), rel=1e-6)
    assert max(length for length, _ in capped.model.calls) <= 3
    legacy = engine(torch, model=BigramLM(torch, keep_support=False))
    assert R.compute_perplexity(legacy, "red green blue") == pytest.approx(hand_perplexity([1, 2, 3]), rel=1e-6)


def test_prefix_token_falls_back_to_eos_then_to_none(torch: Any) -> None:
    eos_only = engine(torch, tokenizer=WordTokenizer(bos=None, eos=2))
    assert R.compute_perplexity(eos_only, "red green") == pytest.approx(hand_perplexity([1, 2], prefix=2), rel=1e-6)
    bare = engine(torch, tokenizer=WordTokenizer(bos=None, eos=None))
    assert R.compute_perplexity(bare, "red green blue") == pytest.approx(hand_perplexity([1, 2, 3], prefix=None))
    assert R.compute_perplexity(bare, "red") is None  # one token and no prefix: nothing to predict


def test_non_transformers_engines_are_not_measured(torch: Any) -> None:
    for name in ("llama_cpp", "llama_server", "mlx"):
        assert not R.supports_perplexity(engine(torch, name=name))
        assert R.compute_perplexity(engine(torch, name=name), "red green") is None
    assert R.compute_perplexity(engine(torch, config={"is_encoder_decoder": True}), "red") is None
    assert R.compute_perplexity(engine(torch, model=None), "red") is None
    assert R.compute_perplexity(engine(torch), "") is None


def test_stop_event_abandons_the_measurement(torch: Any) -> None:
    stop = threading.Event()
    stop.set()
    assert R.perplexity_from_ids(BigramLM(torch), [1, 2, 3], prefix_id=0, stop_event=stop) is None


def test_perplexity_reference_text() -> None:
    def case(**kw: Any) -> E.EvalCase:
        return E.EvalCase.from_dict({"id": "x", "prompt": "q", **kw})

    assert E.perplexity_reference(case(expected=391, scorer="numeric")) == "391"
    assert E.perplexity_reference(case(expected=2.5, scorer="numeric")) == "2.5"
    assert E.perplexity_reference(case(expected=["Toba", "Danau Toba"], scorer="contains")) == "Toba"
    assert E.perplexity_reference(case(expected=["red", "blue"], scorer="contains_all")) == "red blue"
    assert E.perplexity_reference(case(expected=["^YES$"], scorer="regex")) is None
    assert E.perplexity_reference(case(expected={"type": "object"}, scorer="json")) is None
    assert E.perplexity_reference(case()) is None
    assert E.perplexity_reference(case(expected="x", perplexity_text=" A long passage. ")) == "A long passage."


# ======================================================================== hallucination
def qa(prompt: str, expected: Any = "x", **kw: Any) -> E.EvalCase:
    return E.EvalCase.from_dict({"id": "c", "prompt": prompt, "expected": expected,
                                 "scorer": kw.pop("scorer", "contains"), **kw})


def unsupported(case: E.EvalCase, output: str) -> list[tuple[str, str]]:
    result = E.check_hallucination(case, output)
    assert result is not None and result["checked"] is True
    assert result["flagged"] is bool(result["unsupported"])
    return [(item["kind"], item["text"]) for item in result["unsupported"]]


def test_supported_numbers_pass_including_reformatted_ones() -> None:
    case = qa("The plant produced 1234 units and 2.5 tonnes in 2021.", expected="1234")
    assert unsupported(case, "It produced 1,234 units.") == []
    assert unsupported(case, "About 1234 units, 2,5 tonnes, in 2021.") == []  # decimal comma
    assert unsupported(case, "1. First point\n2. Second point: 1234") == []  # list markers are not claims
    indonesian = qa("Harga tiket Rp 1.500.000 untuk 3 orang.", expected="Rp 1.500.000")
    assert unsupported(indonesian, "Harganya 1500000 rupiah untuk 3 orang.") == []


def test_unsupported_numbers_dates_quantities_and_names_are_flagged() -> None:
    case = qa("The company sold 1234 units in March 2021 in New York City. How many units?", expected="1234")
    assert unsupported(case, "They sold 1,500 units in Los Angeles on 12 March 2021.") == [
        ("date", "12 March 2021"), ("number", "1,500"), ("entity", "Los Angeles")]
    assert unsupported(case, "In New York City they sold 1234 units in March 2021.") == []
    assert unsupported(case, "Roughly 1.2 million units, said Barack Obama.") == [
        ("quantity", "1.2 million"), ("entity", "Barack Obama")]
    assert unsupported(case, "Sold on 2021-03-12.") == [("date", "2021-03-12")]  # the 12th is never mentioned


def test_names_are_matched_word_by_word_and_sentence_starts_are_not_names() -> None:
    toba = qa("Danau vulkanik terbesar di Indonesia bernama apa?", expected=["Toba"])
    assert unsupported(toba, "Danau Toba.") == []
    assert unsupported(toba, "Thank You. Here Is The Answer: Toba") == []
    assert unsupported(toba, "Lake Superior, not Toba.") == [("entity", "Lake Superior")]


def test_code_urls_headings_and_reasoning_are_ignored() -> None:
    case = qa("Write add(a, b).", expected="def add")
    output = ("<think>Maybe 42 or Grace Hopper</think>## Final Answer Section\n```python\nx = 99\n```\n"
              "See https://example.com/v2/page-77 and `range(10)`.")
    assert unsupported(case, output) == []


def test_which_cases_are_checked() -> None:
    assert E.check_hallucination(E.EvalCase.from_dict({"id": "a", "prompt": "Write a haiku"}), "Kyoto 1999") is None
    regex = E.EvalCase.from_dict({"id": "b", "prompt": "Code", "expected": ["def"], "scorer": "regex"})
    assert E.check_hallucination(regex, "def f(): return 99") is None
    forced = E.EvalCase.from_dict({"id": "c", "prompt": "Write", "hallucination_check": True})
    assert E.check_hallucination(forced, "In 1999 Ada Lovelace") == {
        "checked": True, "flagged": True, "claims": 2,
        "unsupported": [{"kind": "number", "text": "1999"}, {"kind": "entity", "text": "Ada Lovelace"}]}
    grounded = E.EvalCase.from_dict({"id": "d", "prompt": "Summarize.", "context": ["Ada Lovelace was born in 1815."]})
    assert E.check_hallucination(grounded, "Ada Lovelace, born 1815.")["flagged"] is False
    skipped = qa("Q?", expected="1", hallucination_check=False)
    assert E.check_hallucination(skipped, "Grace Hopper 1906") is None
    with pytest.raises(E.DatasetError, match="context"):
        E.EvalCase.from_dict({"id": "e", "prompt": "q", "context": 5})
    with pytest.raises(E.DatasetError, match="hallucination_check"):
        E.EvalCase.from_dict({"id": "e", "prompt": "q", "hallucination_check": "yes"})


def test_system_prompt_counts_as_support_and_items_are_bounded() -> None:
    case = qa("What year?", expected="x")
    assert unsupported(case, "1969") == [("number", "1969")]
    assert E.check_hallucination(case, "1969", system_prompt="Apollo 11 landed in 1969.")["flagged"] is False
    many = " ".join(str(1000 + i) for i in range(40))
    assert len(E.check_hallucination(case, many)["unsupported"]) == E.MAX_UNSUPPORTED_ITEMS


def test_new_dataset_fields_keep_old_digests() -> None:
    plain = {"id": "a", "prompt": "q", "expected": "x", "scorer": "contains"}
    assert E.EvalCase.from_dict(plain).to_dict() == {**plain, "flags": ["i", "m"]}  # unset quality fields omitted
    extended = E.EvalCase.from_dict({**plain, "context": "c", "perplexity_text": "p", "hallucination_check": False})
    again = E.EvalCase.from_dict(extended.to_dict())
    assert (again.context, again.perplexity_text, again.hallucination_check) == (["c"], "p", False)


# ============================================================ summaries and thresholds
def test_summary_thresholds_and_markdown() -> None:
    rows = [{"case_id": "a", "score": 1.0, "passed": True, "perplexity": 4.0,
             "hallucination": {"checked": True, "flagged": False, "claims": 1, "unsupported": []}},
            {"case_id": "b", "score": 0.0, "passed": False, "perplexity": 8.0,
             "hallucination": {"checked": True, "flagged": True, "claims": 2,
                               "unsupported": [{"kind": "number", "text": "1999"}]}},
            {"case_id": "c", "score": None, "passed": None, "perplexity": None, "hallucination": None},
            {"case_id": "d", "error": "boom", "perplexity": 100.0}]
    summary = E.summarize(rows)
    assert summary["perplexity"] == 6.0 and summary["perplexity_cases"] == 2
    assert summary["hallucination_rate"] == 0.5
    assert (summary["hallucination_checked"], summary["hallucination_flagged"]) == (2, 1)
    assert summary["hallucination_cases"] == {"b": [{"kind": "number", "text": "1999"}]}
    empty = E.summarize([{"case_id": "x", "score": 1.0, "passed": True}])
    assert empty["perplexity"] is None and empty["hallucination_rate"] is None

    assert E.parse_threshold("perplexity<=20") == E.Threshold("perplexity", "<=", 20.0)
    assert E.parse_threshold("ppl < 9.5") == E.Threshold("perplexity", "<", 9.5)
    assert E.parse_threshold("hallucination_rate<=0.1") == E.Threshold("hallucination_rate", "<=", 0.1)
    assert E.parse_threshold("halluc<=0.1").metric == "hallucination_rate"
    failures = E.check_thresholds(summary, [E.parse_threshold("perplexity<=5"), E.parse_threshold("halluc<=0.6")])
    assert failures == ["perplexity = 6 (needs <= 5)"]
    assert E.check_thresholds(empty, [E.parse_threshold("perplexity<=50")]) == ["perplexity was not measured"]

    experiment = {"runs": [{"api_name": "org/a|b", "summary": summary},
                           {"api_name": "org/gguf", "summary": empty}]}
    markdown = E.quality_markdown(experiment)
    assert markdown.startswith(E.QUALITY_HEADING)
    assert "| org/a\\|b | 6.00 | 50.0% | 1 / 2 |" in markdown
    assert "| org/gguf | not measured | not measured | 0 / 0 |" in markdown
    assert "Hallucination rate (heuristic)" in markdown and "heuristic" in E.HALLUCINATION_NOTE
    assert "| org/a\\|b | b | 1999 (number) |" in markdown


# ========================================================================= the executor
def char_tokenizer() -> Any:
    class CharTokenizer:
        bos_token_id = 0
        eos_token_id = None

        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, Any]:
            return {"input_ids": [1 + (ord(ch) % 3) for ch in text]}

    return CharTokenizer()


class FakeEngine:
    def __init__(self, name: str, answer: Any, model: Any = None, tokenizer: Any = None) -> None:
        self.engine = name
        self.answer = answer
        self.model = model
        self.tokenizer = tokenizer
        self.config: dict[str, Any] = {}
        self.context_window = None

    def stream_chat(self, messages: list[dict[str, Any]], params: Any, *, stop_event: threading.Event,
                    on_text: Any, system_prompt: str | None = None) -> GenerationResult:
        text = self.answer(messages[-1]["content"])
        return GenerationResult(text=text, prompt_tokens=7, completion_tokens=3, ttft_ms=12.0,
                                tokens_per_second=40.0, total_ms=80.0, peak_memory_bytes=None, finish_reason="stop")


class FakeManager:
    """The parts of ModelManager that run_evaluation uses, with engines chosen by model id."""

    device = "cpu"

    def __init__(self, engines: dict[str, FakeEngine]) -> None:
        self.engines = engines
        self.loaded: dict[str, Any] = {}

    def resident_sizes(self) -> dict[str, int]:
        return {}

    def resolve_device(self, _spec: Any) -> str:
        return "cpu"

    def resolve_source(self, _spec: Any) -> str:
        return "/fake"

    def estimate_bytes(self, _spec: Any, _source: str, _device: str) -> int:
        return 1000

    def budget(self) -> MemoryBudget:
        return MemoryBudget(10**10, 0.1, 10**10, "cpu")

    def ensure(self, spec: Any, on_status: Any = None) -> Any:
        engine = self.engines[spec.model_id]
        loaded = SimpleNamespace(key=spec.key("cpu"), engine=engine, engine_name=engine.engine, device="cpu",
                                 memory_bytes=1000, load_ms=5.0)
        self.loaded[loaded.key] = loaded
        return loaded

    def get(self, key: str) -> Any:
        return self.loaded.get(key)

    @contextmanager
    def pinned(self, *_keys: str) -> Iterator[None]:
        yield

    def touch(self, _key: str) -> None:
        return None

    def unload(self, key: str) -> bool:
        return self.loaded.pop(key, None) is not None

    def unload_matching(self, _model_id: str | None = None) -> list[str]:
        return []


CASES = [
    {"id": "capital", "prompt": "What is the capital of France?", "expected": "Paris", "scorer": "contains"},
    {"id": "apples", "prompt": "Tom has 12 apples and buys 8 more. How many apples?", "expected": 20,
     "scorer": "numeric"},
    {"id": "format", "prompt": "Say YES.", "expected": ["^YES$"], "scorer": "regex"},
]
GOOD = {"What is the capital of France?": "Paris", "Say YES.": "YES"}
BAD = {"What is the capital of France?": "Lyon, home of the Lumiere Brothers since 1895.", "Say YES.": "no"}


def run(torch: Any, payload_extra: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[Any]]:
    good = FakeEngine("transformers", lambda prompt: GOOD.get(prompt, "20"), BigramLM(torch), char_tokenizer())
    bad = FakeEngine("llama_cpp", lambda prompt: BAD.get(prompt, "Tom has 23 apples."))
    manager = FakeManager({"org/good": good, "org/bad": bad})
    events: list[Any] = []
    payload = {"models": [{"model_id": "org/good"}, {"model_id": "org/bad"}], "cases": CASES,
               **(payload_extra or {})}
    result = R.run_evaluation(manager, payload, stop_event=threading.Event(),
                              emit=lambda event, data: events.append((str(event), data)))
    return result, events


def test_run_evaluation_measures_perplexity_and_hallucinations(torch: Any) -> None:
    result, events = run(torch)
    good, bad = result["models"]
    reference = FakeEngine("transformers", str, BigramLM(torch), char_tokenizer())
    expected = [R.compute_perplexity(reference, "Paris"), R.compute_perplexity(reference, "20")]
    assert [row["perplexity"] for row in good["cases"]] == pytest.approx(expected + [None])  # regex: no reference
    assert good["summary"]["perplexity"] == pytest.approx(sum(expected) / 2)
    assert good["metrics"]["perplexity_supported"] is True
    assert bad["summary"]["perplexity"] is None and bad["metrics"]["perplexity_supported"] is False
    assert all(row["perplexity"] is None for row in bad["cases"])

    assert good["summary"]["hallucination_rate"] == 0.0 and good["summary"]["hallucination_checked"] == 2
    assert bad["summary"]["hallucination_rate"] == 1.0 and bad["summary"]["hallucination_flagged"] == 2
    assert bad["summary"]["hallucination_cases"] == {
        "capital": [{"kind": "number", "text": "1895"}, {"kind": "entity", "text": "Lumiere Brothers"}],
        "apples": [{"kind": "number", "text": "23"}]}
    assert bad["cases"][2]["hallucination"] is None  # regex cases are not checked
    progress = [data["case"] for event, data in events if event == "PROGRESS" and data.get("case")]
    assert len(progress) == 6 and all({"perplexity", "hallucination"} <= set(row) for row in progress)

    thresholds = [E.parse_threshold("perplexity<=1000"), E.parse_threshold("hallucination_rate<=0.1")]
    assert E.check_thresholds(good["summary"], thresholds) == []
    assert E.check_thresholds(bad["summary"], thresholds) == ["perplexity was not measured",
                                                              "hallucination_rate = 1 (needs <= 0.1)"]


def test_perplexity_can_be_switched_off(torch: Any) -> None:
    result, _events = run(torch, {"perplexity": False})
    assert result["models"][0]["summary"]["perplexity"] is None
    assert result["models"][0]["metrics"]["perplexity_supported"] is False
    with pytest.raises(Exception, match="perplexity"):
        run(torch, {"perplexity": {"window": "wide"}})


def test_a_failing_measurement_does_not_fail_the_case(torch: Any) -> None:
    class Exploding(BigramLM):
        def __call__(self, input_ids: Any, use_cache: bool = False, **kwargs: Any) -> Any:
            raise RuntimeError("kaboom")

    flaky = FakeEngine("transformers", lambda _p: "Paris", Exploding(torch), char_tokenizer())
    manager = FakeManager({"org/flaky": flaky})
    result = R.run_evaluation(manager, {"models": [{"model_id": "org/flaky"}], "cases": CASES[:1]},
                              stop_event=threading.Event(), emit=lambda *_a: None)
    (model,) = result["models"]
    assert model["status"] == "finished" and model["cases"][0]["passed"] is True
    assert model["cases"][0]["perplexity"] is None and model["summary"]["perplexity"] is None


def test_metrics_survive_storage_and_reach_both_reports(torch: Any, tmp_path: Path) -> None:
    from noelle.app.services import experiments
    from noelle.app.services.model_registry import ModelRegistry

    result, _events = run(torch)
    registry = ModelRegistry(tmp_path / "registry.db")
    try:
        experiment_id = experiments.record_evaluation(
            registry, result, dataset={"name": "quality", "cases": 3}, params={"temperature": 0.0},
            hardware={"device": "cpu"}, models=[{"model_id": "org/good"}, {"model_id": "org/bad"}],
            records=[None, None])
        stored = registry.get_experiment(experiment_id)
    finally:
        registry.close()
    assert stored is not None
    good, bad = stored["runs"]
    assert good["summary"]["perplexity"] == pytest.approx(result["models"][0]["summary"]["perplexity"])
    assert bad["summary"]["hallucination_cases"]["apples"] == [{"kind": "number", "text": "23"}]
    report = json.loads(experiments.export_json(stored))
    assert {"perplexity", "hallucination_rate"} <= set(report["runs"][0]["summary"])
    markdown = E.quality_markdown(stored)
    assert "org/good" in markdown and "org/bad" in markdown and "not measured" in markdown
    assert E.format_perplexity(good["summary"]["perplexity"]) in markdown
    assert "| org/bad | apples | 23 (number) |" in markdown and "Lumiere Brothers (entity)" in markdown
