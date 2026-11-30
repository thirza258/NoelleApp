"""Evaluation Lab executor (worker side): every case for one model, then the next model.

Model-major order loads each model once. Before the run, the combined footprint of
the selected models is planned with :func:`noelle.runtime.preflight.plan_queue`
(retain them all, or hot-swap: unload the previous model before loading the next).
Each case is generated greedily by default (temperature 0) so runs are repeatable,
scored locally with :mod:`noelle.runtime.evaluation`, and streamed back as a
``PROGRESS`` event; the terminal ``GENERATION_COMPLETE`` carries every result.

Besides the score, every case gets two quality metrics:

* ``perplexity`` of the model on the case's reference text — transformers engines only
  (the engine exposes the Hugging Face model and tokenizer); ``None`` for llama.cpp, MLX
  and other engines. No gradients, batch of one, a sliding window for long texts.
* ``hallucination`` — the heuristic of :func:`noelle.runtime.evaluation.check_hallucination`.

The payload may carry ``"perplexity": false`` (skip it) or ``{"window": 1024, "stride": 512}``.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import replace
from typing import Any, Callable, Sequence

from noelle.runtime import devices, evaluation
from noelle.runtime.errors import BadRequest, NoelleRuntimeError
from noelle.runtime.model_manager import ModelManager, ModelSpec
from noelle.runtime.preflight import plan_queue
from noelle.runtime.protocol import ErrorCode, Event, GenerationParams

Emit = Callable[[Event, dict[str, Any]], None]
MAX_MODELS = 8
RESULT_OUTPUT_CHARS = 4000
PERPLEXITY_WINDOW = 1024  # tokens per forward pass (capped by the model's context window)
PERPLEXITY_MAX_TOKENS = 8192  # longer reference texts are measured on their first 8192 tokens
_CE_BLOCK = 128  # logit rows upcast to float32 at a time
log = logging.getLogger("noelle.worker")


def run_evaluation(manager: ModelManager, payload: dict[str, Any], *, stop_event: threading.Event,
                   emit: Emit) -> dict[str, Any]:
    models = payload.get("models") or []
    if not models:
        raise BadRequest("Select at least one model.")
    if len(models) > MAX_MODELS:
        raise BadRequest(f"At most {MAX_MODELS} models per evaluation.")
    raw_cases = payload.get("cases") or []
    if not raw_cases:
        raise BadRequest("The dataset has no cases.")
    if len(raw_cases) > evaluation.MAX_CASES:
        raise BadRequest(f"At most {evaluation.MAX_CASES} cases per evaluation.")
    try:
        cases = [evaluation.EvalCase.from_dict(case, index) for index, case in enumerate(raw_cases)]
    except evaluation.DatasetError as exc:
        raise BadRequest(f"Invalid dataset: {exc}") from exc
    params = GenerationParams.from_dict({"temperature": 0.0, **(payload.get("params") or {})})
    system_prompt = payload.get("system_prompt") or None
    perplexity = _perplexity_options(payload.get("perplexity"))

    specs: list[ModelSpec] = []
    jobs: list[tuple[int, str, int]] = []
    resident = manager.resident_sizes()
    for index, entry in enumerate(models, start=1):
        spec = ModelSpec.from_payload({**entry, "task": entry.get("task") or "text-generation"})
        specs.append(spec)
        device = manager.resolve_device(spec)
        key = spec.key(device)
        size = resident.get(key)
        if size is None:
            size = manager.estimate_bytes(spec, manager.resolve_source(spec), device)
        jobs.append((index, key, size))
    plan = plan_queue(jobs, manager.budget().usable_bytes, resident=resident)
    plan_data = {**plan.to_dict(), "device": manager.device}
    emit(Event.QUEUE_PLAN, plan_data)

    total = len(cases) * len(specs)
    progress = {"done": 0}
    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    for step in plan.steps:
        spec = specs[step.view - 1]
        if stop_event.is_set():
            results.append(_model_result(step.view, spec, "cancelled", [], {}))
            continue
        emit(Event.VIEW_STARTED, {"view": step.view, "model_id": spec.model_id, "key": step.key,
                                  "evict_before": step.evict_before, "reuse_loaded": step.reuse_loaded})
        for victim in step.evict_before:
            if manager.unload(victim):
                emit(Event.STATUS, {"view": step.view, "stage": "evict", "message": f"Unloaded {victim.split('|')[0]}"})
        result = _run_model(manager, spec, step.view, cases, params, system_prompt, stop_event, emit, progress, total,
                            perplexity)
        results.append(result)
        emit(Event.VIEW_COMPLETE, {k: v for k, v in result.items() if k != "cases"})
    return {"models": results, "plan": plan_data, "cases": len(cases),
            "total_ms": (time.perf_counter() - started) * 1000.0, "params": params.to_dict()}


def _run_model(manager: ModelManager, spec: ModelSpec, view: int, cases: list[evaluation.EvalCase],
               params: GenerationParams, system_prompt: str | None, stop_event: threading.Event, emit: Emit,
               progress: dict[str, int], total: int,
               perplexity: dict[str, Any] | None = None) -> dict[str, Any]:
    device = manager.resolve_device(spec)
    was_loaded = manager.get(spec.key(device)) is not None
    try:
        loaded = manager.ensure(spec, on_status=lambda msg: emit(Event.STATUS, {"view": view, "stage": "load",
                                                                               "message": msg}))
        if not hasattr(loaded.engine, "stream_chat"):
            raise BadRequest(f"{spec.model_id} is not a text-generation model.")
    except Exception as exc:
        progress["done"] += len(cases)
        emit(Event.PROGRESS, {"current": progress["done"], "total": total, "view": view, "model_id": spec.model_id})
        return _model_result(view, spec, "error", [], {}, error=_error(manager, spec, device, exc))

    measure_ppl = perplexity is not None and supports_perplexity(loaded.engine)
    metrics: dict[str, Any] = {"engine": loaded.engine_name, "device": loaded.device, "precision": spec.precision,
                               "memory_bytes": loaded.memory_bytes, "load_ms": 0.0 if was_loaded else loaded.load_ms,
                               "perplexity_supported": measure_ppl}
    allocated_before = int(devices.memory_snapshot(device).get("allocated") or 0)
    rows: list[dict[str, Any]] = []
    peak = 0
    error: dict[str, Any] | None = None
    with manager.pinned(loaded.key):
        for case in cases:
            if stop_event.is_set():
                break
            case_params = replace(params, max_new_tokens=case.max_new_tokens) if case.max_new_tokens else params
            try:
                generated = loaded.engine.stream_chat(case.chat_messages(), case_params, stop_event=stop_event,
                                                      on_text=lambda _text: None,
                                                      system_prompt=case.system or system_prompt)
            except Exception as exc:
                row = _row(view, case, error=str(exc) or type(exc).__name__)
                if devices.is_oom(exc):
                    error = _error(manager, spec, device, exc)
                    rows.append(row)
                    progress["done"] += 1
                    break
            else:
                peak = max(peak, int(generated.peak_memory_bytes or 0))
                score = evaluation.score_case(case, generated.text)
                ppl = None
                if measure_ppl and not stop_event.is_set():
                    ppl = _case_perplexity(loaded.engine, case, perplexity or {}, stop_event, device)
                row = _row(view, case, output=generated.text, score=score, ttft_ms=generated.ttft_ms,
                           tokens_per_second=generated.tokens_per_second,
                           completion_tokens=generated.completion_tokens, prompt_tokens=generated.prompt_tokens,
                           latency_ms=generated.total_ms, finish_reason=generated.finish_reason, perplexity=ppl,
                           hallucination=evaluation.check_hallucination(case, generated.text,
                                                                        system_prompt=system_prompt))
            rows.append(row)
            progress["done"] += 1
            emit(Event.PROGRESS, {"current": progress["done"], "total": total, "view": view,
                                  "model_id": spec.model_id, "case": row})
    manager.touch(loaded.key)
    if peak and loaded.engine_name != "mlx":
        metrics["peak_bytes"] = int(loaded.memory_bytes + max(peak - allocated_before, 0))
    else:
        metrics["peak_bytes"] = peak or loaded.memory_bytes
    skipped = len(cases) - len(rows)
    if skipped:
        progress["done"] += skipped
        emit(Event.PROGRESS, {"current": progress["done"], "total": total, "view": view, "model_id": spec.model_id})
    status = "error" if error else "cancelled" if stop_event.is_set() and skipped else "finished"
    return _model_result(view, spec, status, rows, metrics, error=error)


def _row(view: int, case: evaluation.EvalCase, *, output: str = "", score: evaluation.CaseScore | None = None,
         error: str | None = None, **metrics: Any) -> dict[str, Any]:
    return {
        "view": view,
        "case_id": case.id,
        "prompt": case.display_prompt()[:2000],
        "expected": case.expected,
        "output": output[:RESULT_OUTPUT_CHARS],
        "score": score.score if score else None,
        "passed": score.passed if score else None,
        "detail": score.detail if score else (error or ""),
        "tags": case.tags,
        "error": error,
        **metrics,
    }


def _model_result(view: int, spec: ModelSpec, status: str, rows: list[dict[str, Any]], metrics: dict[str, Any],
                  error: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"view": view, "model_id": spec.model_id, "precision": spec.precision, "status": status,
            "summary": evaluation.summarize(rows), "metrics": metrics, "error": error, "cases": rows}


# ---------------------------------------------------------------------------
# perplexity (transformers engines)
# ---------------------------------------------------------------------------


def _perplexity_options(value: Any) -> dict[str, Any] | None:
    """None disables perplexity; otherwise ``{"window", "stride"}`` (stride None = half the window)."""
    if value is False or (isinstance(value, dict) and value.get("enabled") is False):
        return None
    options = value if isinstance(value, dict) else {}
    try:
        window = int(options.get("window") or PERPLEXITY_WINDOW)
        stride = int(options["stride"]) if options.get("stride") else None
    except (TypeError, ValueError) as exc:
        raise BadRequest("'perplexity' must be false or {\"window\": int, \"stride\": int}.") from exc
    return {"window": max(2, window), "stride": stride}


def supports_perplexity(engine: Any) -> bool:
    """Perplexity needs the Hugging Face causal LM and tokenizer of a transformers engine."""
    if getattr(engine, "engine", None) != "transformers":
        return False
    if getattr(engine, "model", None) is None or getattr(engine, "tokenizer", None) is None:
        return False
    config = getattr(engine, "config", None)
    return not (isinstance(config, dict) and config.get("is_encoder_decoder"))


def _case_perplexity(engine: Any, case: evaluation.EvalCase, options: dict[str, Any], stop_event: threading.Event,
                     device: str) -> float | None:
    text = evaluation.perplexity_reference(case)
    if not text:
        return None
    try:
        return compute_perplexity(engine, text, stop_event=stop_event, window=options.get("window", PERPLEXITY_WINDOW),
                                  stride=options.get("stride"))
    except Exception as exc:  # a failed measurement must not fail the case; the text is never logged
        if devices.is_oom(exc):
            devices.empty_cache(device)
        log.warning("perplexity of case %s failed (%s)", case.id, type(exc).__name__)
        return None


def compute_perplexity(engine: Any, text: str, *, stop_event: threading.Event | None = None,
                       window: int = PERPLEXITY_WINDOW, stride: int | None = None) -> float | None:
    """Perplexity of a transformers engine's model on ``text``; None for other engines or empty text.

    The text is scored after a single prefix token (BOS, else EOS — as lm-evaluation-harness
    does), so even a one-token answer has a prediction to score.
    """
    if not supports_perplexity(engine):
        return None
    tokenizer = engine.tokenizer
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):  # a batched encoding
        ids = ids[0]
    ids = [int(token) for token in ids][:PERPLEXITY_MAX_TOKENS]
    if not ids:
        return None
    prefix = getattr(tokenizer, "bos_token_id", None)
    if prefix is None:
        prefix = getattr(tokenizer, "eos_token_id", None)
    limit = int(window)
    context = getattr(engine, "context_window", None)
    if isinstance(context, int) and context > 1:
        limit = min(limit, context)
    return perplexity_from_ids(engine.model, ids, prefix_id=prefix, window=limit, stride=stride, stop_event=stop_event)


def perplexity_from_ids(model: Any, ids: Sequence[int], *, prefix_id: int | None = None, window: int = PERPLEXITY_WINDOW,
                        stride: int | None = None, stop_event: threading.Event | None = None) -> float | None:
    """``exp(mean negative log-likelihood)`` of ``ids`` under a causal LM, with a sliding window.

    Windows of ``window`` tokens start every ``stride`` tokens (default: half a window);
    each scores only the tokens the previous window did not, so every token is predicted
    once, from at least ``window - stride`` tokens of context. Returns None when stopped.
    """
    import torch

    sequence = ([int(prefix_id)] if prefix_id is not None else []) + [int(token) for token in ids]
    length = len(sequence)
    if length < 2:
        return None
    window = max(2, int(window))
    stride = max(1, min(int(stride or window // 2), window - 1))
    device = getattr(model, "device", None) or "cpu"
    nll, count = 0.0, 0
    begin, scored_until = 0, 1  # the first token has no prediction
    with torch.inference_mode():
        while True:
            if stop_event is not None and stop_event.is_set():
                return None
            end = min(begin + window, length)
            targets = end - scored_until
            if targets > 0:
                chunk = torch.tensor([sequence[begin:end]], dtype=torch.long, device=device)
                rows = _last_logits(model, chunk, targets + 1)[:-1]  # predictions of the last `targets` tokens
                labels = torch.tensor(sequence[end - targets:end], dtype=torch.long, device=rows.device)
                for start in range(0, targets, _CE_BLOCK):
                    block = rows[start:start + _CE_BLOCK].float()
                    nll += float(torch.nn.functional.cross_entropy(block, labels[start:start + _CE_BLOCK],
                                                                   reduction="sum"))
                count += targets
                scored_until = end
            if end >= length:
                break
            begin += stride
    if not count or not math.isfinite(nll):
        return None
    return float(math.exp(min(nll / count, 700.0)))


def _last_logits(model: Any, input_ids: Any, keep: int) -> Any:
    """Logits ``[keep, vocab]`` of the last ``keep`` positions (``logits_to_keep`` spares memory when supported)."""
    try:
        output = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep)
    except TypeError:  # older or custom models without logits_to_keep
        output = model(input_ids=input_ids)
    logits = getattr(output, "logits", None)
    if logits is None:
        logits = output[0]
    return logits[0, -keep:, :]


def _error(manager: ModelManager, spec: ModelSpec, device: str, exc: BaseException) -> dict[str, Any]:
    oom = devices.is_oom(exc)
    if oom:
        manager.unload_matching(spec.model_id)
        devices.empty_cache(device)
    code = ErrorCode.OOM if oom else getattr(exc, "code", ErrorCode.INTERNAL)
    hint = getattr(exc, "hint", None) if isinstance(exc, NoelleRuntimeError) else (
        "Out of memory: try a 4-bit build or fewer models." if oom else None)
    return {"code": str(code), "message": getattr(exc, "message", None) or str(exc) or type(exc).__name__,
            "hint": hint}
