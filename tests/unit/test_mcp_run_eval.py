"""noelle mcp: run_eval through a fake private worker, the PRD aliases list_models / ask_model and the
knowledge-base retrieval mode (no models, no real worker, no network)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
import pytest

from noelle.app.services.model_registry import ModelRecord, get_registry
from noelle.runtime import evaluation as E
from noelle.runtime import mcp_server as mcp


def req(msg_id: Any, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def session(*messages: Any, **kwargs: Any) -> list[dict[str, Any]]:
    text = "".join(json.dumps(m) + "\n" for m in messages)
    out = io.StringIO()
    assert mcp.serve(io.StringIO(text), out, **kwargs) == 0
    raw = out.getvalue()
    assert raw.isascii()
    return [json.loads(line) for line in raw.splitlines()]


def call(name: str, arguments: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    [reply] = session(req(1, "tools/call", {"name": name, "arguments": arguments}), **kwargs)
    return reply


def ok(reply: dict[str, Any]) -> dict[str, Any]:
    assert "result" in reply, reply
    result = reply["result"]
    assert not result.get("isError"), result
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    return result["structuredContent"]


def failed(reply: dict[str, Any]) -> str:
    assert "result" in reply, reply
    assert reply["result"].get("isError") is True, reply
    return reply["result"]["content"][0]["text"]


class FakeWorker:
    """Answers RUN_EVAL like the worker: scores the cases with the real scorers and summaries."""

    def __init__(self, answer: Callable[[int, E.EvalCase], str], *, perplexity: dict[int, float] | None = None,
                 error: dict[str, Any] | None = None, complete: bool = True, statuses: dict[int, str] | None = None
                 ) -> None:
        self.answer = answer
        self.perplexity = perplexity or {}
        self.error = error
        self.complete = complete
        self.statuses = statuses or {}
        self.requests: list[tuple[str, dict[str, Any], float | None]] = []
        self.stopped = 0

    def client(self) -> FakeWorker:
        return self

    def stop(self) -> None:
        self.stopped += 1

    def stream(self, cmd: Any, payload: dict[str, Any], *, timeout: float | None = None) -> Iterator[dict[str, Any]]:
        self.requests.append((str(cmd), payload, timeout))
        yield {"event": "ACK", "payload": {"queued": False}}
        if self.error:
            yield {"event": "ERROR", "payload": self.error}
            return
        cases = [E.EvalCase.from_dict(c, i) for i, c in enumerate(payload["cases"])]
        models = []
        for view, model in enumerate(payload["models"], start=1):
            rows = []
            for case in cases:
                output = self.answer(view, case)
                score = E.score_case(case, output)
                rows.append({"view": view, "case_id": case.id, "output": output, "score": score.score,
                             "passed": score.passed, "detail": score.detail, "error": None, "ttft_ms": 50.0 * view,
                             "tokens_per_second": 30.0 / view, "completion_tokens": 4, "latency_ms": 200.0,
                             "perplexity": self.perplexity.get(view), "hallucination": E.check_hallucination(case,
                                                                                                             output)})
                yield {"event": "PROGRESS", "payload": {"case": rows[-1]}}
            status = self.statuses.get(view, "finished")
            models.append({"view": view, "model_id": model["model_id"], "precision": model.get("precision"),
                           "status": status, "summary": E.summarize(rows),
                           "metrics": {"engine": "transformers" if view in self.perplexity else "llama_cpp",
                                       "device": "cpu", "peak_bytes": 1234, "load_ms": 10.0},
                           "error": {"code": "OOM", "message": "out of memory", "hint": "Try 4-bit."}
                           if status == "error" else None, "cases": rows})
        if self.complete:
            yield {"event": "GENERATION_COMPLETE", "payload": {"models": models, "cases": len(cases),
                                                               "total_ms": 999.0}}


@pytest.fixture()
def models(tmp_path: Path) -> list[str]:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    registry = get_registry()
    for repo in ("acme/smart-1B", "acme/dull-1B"):
        registry.upsert_model(ModelRecord(repo_id=repo, pipeline_tag="text-generation", local_path=str(snapshot)))
    return ["acme/smart-1B", "acme/dull-1B"]


def right_then_wrong(view: int, case: E.EvalCase) -> str:
    return str(case.expected) if view == 1 else "It is 31337."


# =========================================================================== run_eval
def test_run_eval_returns_metrics_and_threshold_verdicts(models: list[str]) -> None:
    worker = FakeWorker(right_then_wrong, perplexity={1: 7.25})
    data = ok(call("run_eval", {"models": models, "dataset": "reasoning-math", "max_cases": 4, "max_new_tokens": 64,
                                "thresholds": ["accuracy>=0.75", "perplexity<=20", "hallucination_rate<=0.1"]},
                   worker_factory=lambda: worker))
    (cmd, payload, timeout), = worker.requests
    assert cmd == "RUN_EVAL" and worker.stopped == 1 and timeout == mcp.EVAL_EVENT_TIMEOUT_S
    assert len(payload["cases"]) == 4 and payload["params"] == {"temperature": 0.0, "max_new_tokens": 64}
    assert [m["model_id"] for m in payload["models"]] == models

    assert data["dataset"]["name"] == "reasoning-math" and data["dataset"]["source"] == "builtin:reasoning-math"
    assert data["dataset"]["cases"] == 4 and data["dataset"]["max_cases"] == 4
    summary = data["summary"]
    assert summary["verdict"] == "fail" and summary["models"] == 2 and summary["finished"] == 2
    assert summary["best_model"] == "acme/smart-1B" and summary["best_accuracy"] == 1.0
    assert summary["cases_run"] == 4 and summary["cases_in_dataset"] == 10 and "heuristic" in summary[
        "hallucination_note"]
    smart, dull = data["models"]
    assert smart["metrics"]["accuracy"] == 1.0 and smart["metrics"]["perplexity"] == 7.25
    assert smart["metrics"]["hallucination_rate"] == 0.0 and smart["passed"] is True
    assert [check["passed"] for check in smart["thresholds"]] == [True, True, True]
    assert dull["metrics"]["accuracy"] == 0.0 and dull["metrics"]["perplexity"] is None
    assert dull["metrics"]["hallucination_rate"] == 1.0 and dull["passed"] is False
    assert [check["threshold"] for check in dull["thresholds"]] == ["accuracy>=0.75", "perplexity<=20",
                                                                    "hallucination_rate<=0.1"]
    assert dull["thresholds"][1]["detail"] == "perplexity was not measured"
    assert dull["failed_total"] == 4 and dull["failed_cases"][0]["output"] == "It is 31337."
    assert dull["hallucinations"][0]["unsupported"] == [{"kind": "number", "text": "31337"}]
    assert data["experiment_id"] is None and get_registry().list_experiments() == []  # nothing written


def test_run_eval_passes_and_can_save_the_experiment(models: list[str]) -> None:
    worker = FakeWorker(lambda _view, case: str(case.expected), perplexity={1: 3.0, 2: 4.0})
    data = ok(call("run_eval", {"models": models, "dataset": "builtin:sentiment", "thresholds": ["acc>=0.9"],
                                "save": True}, worker_factory=lambda: worker))
    assert data["summary"]["verdict"] == "pass" and data["experiment_id"]
    stored = get_registry().get_experiment(data["experiment_id"])
    assert stored is not None and stored["kind"] == "mcp" and len(stored["runs"]) == 2
    assert stored["runs"][0]["summary"]["perplexity"] == 3.0
    assert "max_cases" not in data["dataset"]  # the whole dataset ran


def test_run_eval_without_thresholds_and_with_a_failed_run(models: list[str]) -> None:
    worker = FakeWorker(right_then_wrong, statuses={2: "error"})
    data = ok(call("run_eval", {"models": models, "dataset": "reasoning-math", "max_cases": 2},
                   worker_factory=lambda: worker))
    assert data["summary"]["verdict"] == "not_checked" and data["summary"]["finished"] == 1
    assert data["models"][1]["error"] == {"code": "OOM", "message": "out of memory", "hint": "Try 4-bit."}
    gated = ok(call("run_eval", {"models": models, "dataset": "reasoning-math", "max_cases": 2,
                                 "thresholds": ["errors<=5"]}, worker_factory=lambda: FakeWorker(
                                     right_then_wrong, statuses={2: "error"})))
    assert gated["summary"]["verdict"] == "fail"
    assert gated["models"][1]["thresholds"] == [{"threshold": "errors<=5", "passed": False, "detail": "run error"}]


def test_run_eval_reads_a_local_jsonl_dataset(models: list[str], tmp_path: Path) -> None:
    dataset = tmp_path / "mine.jsonl"
    dataset.write_text('{"_dataset": {"name": "mine", "title": "Mine"}}\n'
                       '{"id": "x", "prompt": "Say 7", "expected": 7, "scorer": "numeric"}\n', encoding="utf-8")
    worker = FakeWorker(lambda _view, _case: "7")
    data = ok(call("run_eval", {"models": models[:1], "dataset": str(dataset)}, worker_factory=lambda: worker))
    assert data["dataset"]["name"] == "mine" and data["dataset"]["source"] == str(dataset)
    assert data["models"][0]["metrics"]["accuracy"] == 1.0


def test_run_eval_output_is_bounded(models: list[str], tmp_path: Path) -> None:
    dataset = tmp_path / "many.jsonl"
    dataset.write_text("".join(json.dumps({"id": f"c{i}", "prompt": f"Q{i}", "expected": "yes",
                                           "scorer": "exact"}) + "\n" for i in range(60)), encoding="utf-8")
    worker = FakeWorker(lambda _view, _case: "In 1999 Ada Lovelace said " + "no " * 500)
    data = ok(call("run_eval", {"models": models[:1], "dataset": str(dataset)}, worker_factory=lambda: worker))
    (model,) = data["models"]
    assert model["failed_total"] == 60 and len(model["failed_cases"]) == mcp.EVAL_LISTED_CASES
    assert all(len(case["output"]) <= mcp.EVAL_OUTPUT_CHARS for case in model["failed_cases"])
    assert len(model["hallucinations"]) == mcp.EVAL_LISTED_CASES
    assert len(json.dumps(data)) < 20_000


@pytest.mark.parametrize(("arguments", "message"), [
    ({"dataset": "reasoning-math"}, "missing required argument: models"),
    ({"models": [], "dataset": "reasoning-math"}, "models must not be empty"),
    ({"models": ["m"] * 9, "dataset": "reasoning-math"}, "models must have at most 8 items"),
    ({"models": ["m"], "dataset": "reasoning-math", "max_cases": 0}, "max_cases must be between 1 and 1000"),
    ({"models": ["m"], "dataset": "reasoning-math", "thresholds": ["vibes>=3"]}, "unknown metric 'vibes'"),
    ({"models": ["m"], "dataset": "reasoning-math", "thresholds": ["fast please"]}, "invalid threshold"),
    ({"models": ["m"], "dataset": "reasoning-math", "save": "yes"}, "save must be true or false"),
    ({"models": ["m"], "dataset": "reasoning-math", "output_path": "/tmp/x"}, "unexpected argument: output_path"),
])
def test_run_eval_rejects_invalid_arguments(arguments: dict[str, Any], message: str) -> None:
    worker = FakeWorker(right_then_wrong)
    reply = call("run_eval", arguments, worker_factory=lambda: worker)
    assert reply["error"]["code"] == mcp.INVALID_PARAMS and message in reply["error"]["message"]
    assert worker.requests == []


def test_run_eval_reports_dataset_model_and_worker_problems(models: list[str], tmp_path: Path) -> None:
    worker = FakeWorker(right_then_wrong)
    factory = lambda: worker  # noqa: E731
    assert "built-in dataset" in failed(call("run_eval", {"models": models, "dataset": "/etc/hosts"},
                                             worker_factory=factory))
    assert "not found" in failed(call("run_eval", {"models": models, "dataset": str(tmp_path / "nope.jsonl")},
                                      worker_factory=factory))
    assert "no built-in dataset" in failed(call("run_eval", {"models": models, "dataset": "builtin:nope"},
                                                worker_factory=factory))
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json\n", encoding="utf-8")
    assert "line 1" in failed(call("run_eval", {"models": models, "dataset": str(broken)}, worker_factory=factory))
    assert "is not downloaded" in failed(call("run_eval", {"models": ["acme/missing-7B"], "dataset": "sentiment"},
                                              worker_factory=factory))
    assert worker.requests == []

    erroring = FakeWorker(right_then_wrong, error={"code": "BAD_REQUEST", "message": "Invalid dataset",
                                                   "hint": "Fix it."})
    assert failed(call("run_eval", {"models": models, "dataset": "sentiment"}, worker_factory=lambda: erroring)) == \
        "The evaluation failed: Invalid dataset. Fix it."
    assert erroring.stopped == 1
    silent = FakeWorker(right_then_wrong, complete=False)
    assert "without a result" in failed(call("run_eval", {"models": models, "dataset": "sentiment"},
                                             worker_factory=lambda: silent))
    assert silent.stopped == 1

    def no_runtime() -> Any:
        raise RuntimeError("worker exited during startup (code 1)")

    assert "could not be started" in failed(call("run_eval", {"models": models, "dataset": "sentiment"},
                                                 worker_factory=no_runtime))

    class Hanging(FakeWorker):
        def stream(self, *_args: Any, **_kwargs: Any) -> Iterator[dict[str, Any]]:
            raise TimeoutError("no reply")
            yield {}  # pragma: no cover

    hanging = Hanging(right_then_wrong)
    assert "sent nothing" in failed(call("run_eval", {"models": models, "dataset": "sentiment"},
                                         worker_factory=lambda: hanging))
    assert hanging.stopped == 1


# =========================================================================== aliases
def test_aliases_are_listed_with_the_original_schemas() -> None:
    [reply] = session(req(1, "tools/list"))
    tools = {tool["name"]: tool for tool in reply["result"]["tools"]}
    for alias, original in mcp.ALIASES.items():
        assert tools[alias]["inputSchema"] == tools[original]["inputSchema"]
        assert tools[alias]["annotations"] == tools[original]["annotations"]
        assert f"Same as {original}" in tools[alias]["description"]
    assert tools["run_eval"]["inputSchema"]["required"] == ["models", "dataset"]
    assert tools["run_eval"]["annotations"] == {"readOnlyHint": False, "destructiveHint": False,
                                                "openWorldHint": False}
    for name in ("list_models", "ask_model", "run_eval"):
        assert name in mcp.INSTRUCTIONS


def test_list_models_alias_returns_the_local_models(models: list[str]) -> None:
    assert ok(call("list_models", {})) == ok(call("list_local_models", {}))
    assert {m["api_name"] for m in ok(call("list_models", {}))["models"]} == set(models)


def test_ask_model_alias_chats_through_the_local_api_server() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "acme/chat-1B", "choices": [
            {"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})

    transport = httpx.MockTransport(handler)
    data = ok(call("ask_model", {"model": "acme/chat-1B", "prompt": "Hi", "max_tokens": 8},
                   api_url="http://127.0.0.1:9", transport=transport))
    assert data == ok(call("chat", {"model": "acme/chat-1B", "prompt": "Hi", "max_tokens": 8},
                           api_url="http://127.0.0.1:9", transport=transport))
    assert data["content"] == "Hello!" and bodies[0] == bodies[1]
    assert bodies[0] == {"model": "acme/chat-1B", "messages": [{"role": "user", "content": "Hi"}], "stream": False,
                         "max_tokens": 8}
    reply = call("ask_model", {"model": "acme/chat-1B"}, api_url="http://127.0.0.1:9", transport=transport)
    assert reply["error"]["code"] == mcp.INVALID_PARAMS and "ask_model" in reply["error"]["message"]


def test_query_knowledge_base_passes_the_retrieval_mode() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"object": "list", "collection": "kb", "data": []})

    transport = httpx.MockTransport(handler)
    ok(call("query_knowledge_base", {"collection": "kb", "query": "E4471", "retrieval_mode": "keyword"},
            api_url="http://127.0.0.1:9", transport=transport))
    assert bodies[-1] == {"collection": "kb", "query": "E4471", "top_k": 4, "retrieval_mode": "keyword"}
    reply = call("query_knowledge_base", {"collection": "kb", "query": "q", "retrieval_mode": "psychic"},
                 api_url="http://127.0.0.1:9", transport=transport)
    assert reply["error"]["code"] == mcp.INVALID_PARAMS and "retrieval_mode must be one of" in reply["error"]["message"]
