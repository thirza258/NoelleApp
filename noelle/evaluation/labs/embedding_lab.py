"""Empirical Embedding Evaluation Lab (PRD §5.1).

Benchmarks on-device embedding models (BGE-M3, E5, Jina...) against hosted APIs (OpenAI
text-embedding-3-small...) on the same corpus and queries. Scales to many thousands of passages:

* texts are embedded in batches (``batch_size``), with progress after every batch and cancellation
  between batches;
* vectors are kept in one preallocated float32 matrix (``documents x dimension``) and queries are
  scored in blocks (``Q_block @ D.T``), so memory stays bounded by the matrix plus one score block;
* every relevant document gets its exact rank (ties broken by corpus order), from which Recall@K,
  hit rate@K, Precision@K, nDCG@K, MRR and a Recall@K curve follow without truncation.

Metric definitions (binary relevance, macro average over queries):
``recall@k`` = relevant documents in the top k / relevant documents;
``hit_rate@k`` = 1 if any relevant document is in the top k;
``precision@k`` = relevant documents in the top k / k;
``ndcg@k`` = sum(1/log2(rank+1) for relevant ranks <= k) / ideal DCG;
``mrr`` = 1 / rank of the first relevant document (whole ranking).

Charts: :func:`precision_recall_points` gives the precision-recall curve traced by growing the
cut-off K, and :func:`similarity_histogram` the distribution of every query's top-1 cosine score,
split by whether that top-1 document is relevant (well-separated peaks mean a usable threshold).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from noelle.evaluation import stats
from noelle.evaluation.labs.common import (
    LabCancelled,
    LabError,
    ModelTarget,
    ProgressFn,
    check_cancel,
    default_power_monitor,
    emit,
    ensure_consent,
    is_local,
    md_table,
    require_numpy,
    resolve_provider,
    timed_call,
)
from noelle.evaluation.labs.corpus import Corpus, DocumentItem, QueryItem
from noelle.providers.base import Modality, NodeRequest

DEFAULT_K_VALUES = (1, 3, 5, 10)
DEFAULT_CURVE_KS = (1, 2, 3, 5, 10, 20, 50, 100)
PER_QUERY_DETAIL = 50  # queries whose ranks/top hits are kept in the report
SIMILARITY_BINS = 40  # top-1 cosine histogram bins over [-1, 1]

__all__ = ["DocumentItem", "QueryItem", "EmbeddingBenchmarkResult", "EmbeddingLabReport", "EmbeddingEvaluationLab",
           "retrieval_metrics", "precision_recall_points", "similarity_histogram"]


@dataclass
class EmbeddingBenchmarkResult:
    provider_id: str
    model_id: str
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    mrr: float
    avg_latency_ms: float
    total_cost_usd: float
    vram_mb: float
    ndcg_at_k: dict[int, float] = field(default_factory=dict)
    cost_known: bool = True
    hit_rate_at_k: dict[int, float] = field(default_factory=dict)
    recall_curve: dict[int, float] = field(default_factory=dict)
    num_documents: int = 0
    num_queries: int = 0
    dimension: int = 0
    batches: int = 0
    batch_size: int = 0
    total_latency_ms: float = 0.0
    batch_latency_p50_ms: float | None = None
    batch_latency_p95_ms: float | None = None
    throughput_items_s: float | None = None
    energy_wh: float = 0.0
    power_source: str = ""
    is_local: bool = False
    wall_time_s: float = 0.0
    per_query: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    label: str = ""
    pr_curve: list[dict[str, float]] = field(default_factory=list)
    similarity: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.label or f"{self.provider_id}:{self.model_id}"

    def to_dict(self) -> dict[str, Any]:
        def keyed(values: dict[int, float]) -> dict[str, float]:
            return {str(k): v for k, v in sorted(values.items())}

        return {"provider_id": self.provider_id, "model_id": self.model_id, "label": self.name,
                "deployment": "local" if self.is_local else "cloud", "error": self.error,
                "recall_at_k": keyed(self.recall_at_k), "precision_at_k": keyed(self.precision_at_k),
                "hit_rate_at_k": keyed(self.hit_rate_at_k), "ndcg_at_k": keyed(self.ndcg_at_k),
                "recall_curve": keyed(self.recall_curve), "mrr": self.mrr,
                "num_documents": self.num_documents, "num_queries": self.num_queries, "dimension": self.dimension,
                "batches": self.batches, "batch_size": self.batch_size,
                "avg_latency_ms": self.avg_latency_ms, "total_latency_ms": round(self.total_latency_ms, 2),
                "batch_latency_p50_ms": self.batch_latency_p50_ms, "batch_latency_p95_ms": self.batch_latency_p95_ms,
                "throughput_items_s": self.throughput_items_s, "wall_time_s": round(self.wall_time_s, 3),
                "total_cost_usd": self.total_cost_usd, "cost_known": self.cost_known, "vram_mb": self.vram_mb,
                "energy_wh": round(self.energy_wh, 6), "power_source": self.power_source,
                "pr_curve": [dict(point) for point in self.pr_curve], "similarity": dict(self.similarity),
                "per_query": self.per_query}


@dataclass
class EmbeddingLabReport:
    corpus: dict[str, Any]
    k_values: tuple[int, ...]
    results: list[EmbeddingBenchmarkResult]
    batch_size: int
    cancelled: bool = False
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"lab": "embedding_retrieval", "created_at": self.created_at, "corpus": self.corpus,
                "k_values": list(self.k_values), "batch_size": self.batch_size, "cancelled": self.cancelled,
                "results": [r.to_dict() for r in self.results]}

    def to_markdown(self) -> str:
        corpus = self.corpus
        lines = [f"# Embedding Retrieval Lab — {corpus.get('name') or 'corpus'}", "",
                 f"{corpus.get('documents', 0):,} documents · {corpus.get('queries', 0):,} queries · "
                 f"batch size {self.batch_size}" + (" · **cancelled**" if self.cancelled else ""), ""]
        for note in corpus.get("notes") or []:
            lines.append(f"> {note}")
        ks = list(self.k_values)
        headers = ["Model", "Deployment"] + [f"Recall@{k}" for k in ks] + [
            "MRR", f"nDCG@{max(ks)}", "Avg latency / item", "Batch p95", "Cost", "Energy"]
        rows = []
        for r in self.results:
            if r.error:
                rows.append([r.name, "local" if r.is_local else "cloud"] + ["—"] * (len(ks) + 5) + [f"error: {r.error}"])
                continue
            energy = f"{r.energy_wh:.6f} Wh ({r.power_source})" if r.power_source else "—"
            rows.append([r.name, "local" if r.is_local else "cloud"]
                        + [stats.fmt_pct(r.recall_at_k.get(k)) for k in ks]
                        + [f"{r.mrr:.4f}", f"{r.ndcg_at_k.get(max(ks), 0.0):.4f}", stats.fmt_ms(r.avg_latency_ms),
                           stats.fmt_ms(r.batch_latency_p95_ms), stats.fmt_cost(r.total_cost_usd, r.cost_known),
                           energy])
        lines += ["", md_table(headers, rows), ""]
        curve_ks = sorted({k for r in self.results for k in r.recall_curve})
        if curve_ks:
            lines += ["## Recall@K curve", "",
                      md_table(["Model"] + [f"@{k}" for k in curve_ks],
                               [[r.name] + [stats.fmt_pct(r.recall_curve.get(k)) for k in curve_ks]
                                for r in self.results if not r.error]), ""]
        pr_ks = sorted({int(p["k"]) for r in self.results if not r.error for p in r.pr_curve})
        if pr_ks:
            def point(result: EmbeddingBenchmarkResult, k: int) -> str:
                found = next((p for p in result.pr_curve if int(p["k"]) == k), None)
                if found is None:
                    return "—"
                return f"P {stats.fmt_pct(found['precision'])} · R {stats.fmt_pct(found['recall'])}"

            lines += ["## Precision–recall by cut-off K", "",
                      md_table(["Model"] + [f"@{k}" for k in pr_ks],
                               [[r.name] + [point(r, k) for k in pr_ks] for r in self.results if not r.error]), ""]
        similar = [r for r in self.results if not r.error and r.similarity]
        if similar:
            def score(value: Any) -> str:
                return "—" if value is None else f"{value:.4f}"

            lines += ["## Top-1 cosine similarity", "",
                      "Each query's best-scoring document, split by whether it is relevant.", "",
                      md_table(["Model", "Top-1 relevant", "Mean score", "Top-1 not relevant", "Mean score"],
                               [[r.name, r.similarity.get("relevant_count", 0),
                                 score(r.similarity.get("relevant_mean")), r.similarity.get("non_relevant_count", 0),
                                 score(r.similarity.get("non_relevant_mean"))] for r in similar]), ""]
        return "\n".join(lines) + "\n"


def retrieval_metrics(ranks_per_query: Sequence[Sequence[int]], k_values: Iterable[int]) -> dict[str, Any]:
    """Metrics from the 1-based ranks of every relevant document of every query."""
    ks = sorted({int(k) for k in k_values if int(k) >= 1})
    n = len(ranks_per_query)
    recall = {k: 0.0 for k in ks}
    hit = {k: 0.0 for k in ks}
    precision = {k: 0.0 for k in ks}
    ndcg = {k: 0.0 for k in ks}
    rr = 0.0
    for ranks in ranks_per_query:
        ordered = sorted(ranks)
        if not ordered:
            continue
        rr += 1.0 / ordered[0]
        for k in ks:
            inside = [r for r in ordered if r <= k]
            recall[k] += len(inside) / len(ordered)
            hit[k] += 1.0 if inside else 0.0
            precision[k] += len(inside) / k
            ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(ordered), k) + 1))
            ndcg[k] += sum(1.0 / math.log2(r + 1) for r in inside) / ideal
    if n == 0:
        return {"recall": recall, "hit_rate": hit, "precision": precision, "ndcg": ndcg, "mrr": 0.0}

    def avg(values: dict[int, float]) -> dict[int, float]:
        return {k: round(v / n, 6) for k, v in values.items()}

    return {"recall": avg(recall), "hit_rate": avg(hit), "precision": avg(precision), "ndcg": avg(ndcg),
            "mrr": round(rr / n, 6)}


def precision_recall_points(ranks_per_query: Sequence[Sequence[int]],
                            k_values: Iterable[int]) -> list[dict[str, float]]:
    """Points of the precision-recall curve traced by growing the cut-off: ``{k, recall, precision}`` per K.

    Recall and precision are the macro averages of :func:`retrieval_metrics` at each K, so recall never
    decreases as K grows while precision usually falls.
    """
    metrics = retrieval_metrics(ranks_per_query, k_values)
    return [{"k": k, "recall": round(metrics["recall"][k], 4), "precision": round(metrics["precision"][k], 4)}
            for k in sorted(metrics["recall"])]


def similarity_histogram(relevant: Iterable[float], non_relevant: Iterable[float], *, bins: int = SIMILARITY_BINS,
                         low: float = -1.0, high: float = 1.0) -> dict[str, Any]:
    """Counts of two score samples over the same ``bins`` equal-width bins of ``[low, high]``.

    Values outside the range land in the first/last bin and NaN values are ignored. Returns the bin
    ``edges`` (``bins + 1`` values), the counts of each sample, and each sample's size and mean.
    """
    bins = max(1, int(bins))
    if not high > low:
        raise ValueError("high must be greater than low")
    width = (high - low) / bins

    def count(values: Iterable[float]) -> tuple[list[int], list[float]]:
        counts = [0] * bins
        kept: list[float] = []
        for raw in values:
            value = float(raw)
            if math.isnan(value):
                continue
            kept.append(value)
            index = int((min(max(value, low), high) - low) / width)
            counts[min(index, bins - 1)] += 1
        return counts, kept

    rel_counts, rel = count(relevant)
    other_counts, other = count(non_relevant)
    return {"edges": [round(low + width * i, 6) for i in range(bins + 1)],
            "relevant": rel_counts, "non_relevant": other_counts,
            "relevant_count": len(rel), "non_relevant_count": len(other),
            "relevant_mean": round(sum(rel) / len(rel), 6) if rel else None,
            "non_relevant_mean": round(sum(other) / len(other), 6) if other else None}


class EmbeddingEvaluationLab:
    """Corpus ingestion, batched embedding, exact ranking and comparative metric scoring."""

    def __init__(self, batch_size: int = 64, *, provider_lookup: Callable[[str], Any] | None = None,
                 power_monitor: Any | None = None, score_block_elements: int = 4_000_000) -> None:
        self.batch_size = max(1, int(batch_size))
        self.documents: list[DocumentItem] = []
        self.queries: list[QueryItem] = []
        self.corpus_info: dict[str, Any] = {}
        self._lookup = provider_lookup
        self._monitor = power_monitor
        self._monitor_resolved = power_monitor is not None
        self.score_block_elements = max(1, int(score_block_elements))

    # ------------------------------------------------------------ corpus
    def load_corpus(self, documents: list[dict[str, Any]], queries: list[dict[str, Any]]) -> None:
        """Ingest document passages and queries with ground-truth relevance (``relevant_doc_ids``)."""
        self.set_corpus(Corpus.from_dicts(documents, queries).validate())

    def set_corpus(self, corpus: Corpus) -> None:
        self.documents = list(corpus.documents)
        self.queries = list(corpus.queries)
        self.corpus_info = corpus.stats()

    def _power_monitor(self) -> Any | None:
        if not self._monitor_resolved:
            self._monitor = default_power_monitor()
            self._monitor_resolved = True
        return self._monitor

    # ------------------------------------------------------------ embed
    def _embed(self, provider: Any, model_id: str, texts: list[str], *, stage: str, batch_size: int,
               progress: ProgressFn | None, cancel: threading.Event | None, done_before: int, total: int,
               on_batch: Callable[[int, list[list[float]]], None], meter: dict[str, Any]) -> int:
        done = done_before
        for start in range(0, len(texts), batch_size):
            check_cancel(cancel)
            chunk = texts[start:start + batch_size]
            t0 = time.perf_counter()
            response, sample = timed_call(provider, NodeRequest(modality=Modality.EMBEDDING, texts=chunk,
                                                                prompt=chunk[0] if chunk else "", model=model_id),
                                          self._power_monitor())
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if response.is_error:
                raise LabError(f"embedding {stage} failed: {response.error_message}")
            vectors = _as_matrix(response.output, len(chunk))
            on_batch(start, vectors)
            telemetry = response.telemetry
            latency = float(telemetry.latency_ms) if telemetry.latency_ms > 0 else wall_ms
            meter["latencies"].append(latency)
            meter["cost"] += float(telemetry.cost_usd or 0.0)
            meter["cost_known"] = meter["cost_known"] and getattr(telemetry, "cost_known", True) is not False
            meter["vram"] = max(meter["vram"], float(telemetry.vram_mb or 0.0))
            if sample is not None:
                meter["samples"].append(sample)
            done += len(chunk)
            emit(progress, stage=stage, done=done, total=total, batch=len(meter["latencies"]))
        return done

    def benchmark_model(self, provider_id: str, model_id: str, k_values: tuple[int, ...] = DEFAULT_K_VALUES, *,
                        batch_size: int | None = None, progress: ProgressFn | None = None,
                        cancel: threading.Event | None = None, allow_cloud: bool = False,
                        curve_ks: Iterable[int] = DEFAULT_CURVE_KS, label: str = "") -> EmbeddingBenchmarkResult:
        """Run the complete retrieval benchmark for one model over the ingested corpus."""
        provider = resolve_provider(provider_id, self._lookup)
        if not self.documents or not self.queries:
            raise ValueError("Corpus or queries must not be empty. Call load_corpus() first.")
        ensure_consent(provider, allow_cloud)
        np = require_numpy("The Embedding Lab")
        size = max(1, int(batch_size or self.batch_size))
        ks = tuple(sorted({int(k) for k in k_values if int(k) >= 1}))
        if not ks:
            raise ValueError("k_values must contain at least one k >= 1")
        n_docs, n_queries = len(self.documents), len(self.queries)
        total = n_docs + n_queries
        meter: dict[str, Any] = {"latencies": [], "cost": 0.0, "cost_known": True, "vram": 0.0, "samples": []}
        wall0 = time.perf_counter()
        state: dict[str, Any] = {"queries": None, "docs": None}

        def store(kind: str, count: int) -> Callable[[int, list[list[float]]], None]:
            def put(start: int, vectors: list[list[float]]) -> None:
                block = np.asarray(vectors, dtype=np.float32)
                if block.ndim != 2:
                    raise LabError("the provider returned malformed embeddings")
                matrix = state[kind]
                if matrix is None:
                    matrix = state[kind] = np.zeros((count, block.shape[1]), dtype=np.float32)
                if block.shape[1] != matrix.shape[1]:
                    raise LabError(f"inconsistent embedding size: {block.shape[1]} vs {matrix.shape[1]}")
                norms = np.linalg.norm(block, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                matrix[start:start + block.shape[0]] = block / norms
            return put

        emit(progress, stage="queries", done=0, total=total, batch=0)
        done = self._embed(provider, model_id, [q.text for q in self.queries], stage="queries", batch_size=size,
                           progress=progress, cancel=cancel, done_before=0, total=total,
                           on_batch=store("queries", n_queries), meter=meter)
        if state["queries"] is not None:
            self._check_dimension(state["queries"].shape[1])
        self._embed(provider, model_id, [d.text for d in self.documents], stage="documents", batch_size=size,
                    progress=progress, cancel=cancel, done_before=done, total=total,
                    on_batch=store("docs", n_docs), meter=meter)
        queries, docs = state["queries"], state["docs"]
        if queries.shape[1] != docs.shape[1]:
            raise LabError(f"query and document embeddings differ in size ({queries.shape[1]} vs {docs.shape[1]})")

        emit(progress, stage="scoring", done=total, total=total, batch=len(meter["latencies"]))
        index_of = {doc.doc_id: i for i, doc in enumerate(self.documents)}
        all_ranks: list[list[int]] = []
        per_query: list[dict[str, Any]] = []
        top1_relevant: list[float] = []
        top1_other: list[float] = []
        block = max(1, self.score_block_elements // max(1, n_docs))
        for start in range(0, n_queries, block):
            check_cancel(cancel)
            scores = queries[start:start + block] @ docs.T
            for offset in range(scores.shape[0]):
                row = scores[offset]
                query = self.queries[start + offset]
                ranks = []
                for doc_id in query.relevant_doc_ids:
                    position = index_of[doc_id]
                    value = row[position]
                    ranks.append(1 + int(np.count_nonzero(row > value)) + int(np.count_nonzero(row[:position] == value)))
                all_ranks.append(ranks)
                best_index = int(np.argmax(row))  # first maximum: ties go to corpus order, like the ranks
                (top1_relevant if self.documents[best_index].doc_id in query.relevant_doc_ids
                 else top1_other).append(float(row[best_index]))
                if len(per_query) < PER_QUERY_DETAIL:
                    top = min(3, n_docs)
                    best = np.argpartition(-row, top - 1)[:top] if top < n_docs else np.arange(n_docs)
                    best = sorted(best.tolist(), key=lambda i: (-float(row[i]), i))[:top]
                    per_query.append({"query_id": query.query_id, "first_relevant_rank": min(ranks),
                                      "top": [self.documents[i].doc_id for i in best]})
        metrics = retrieval_metrics(all_ranks, set(ks) | set(int(k) for k in curve_ks))
        curve = {k: v for k, v in metrics["recall"].items() if k in set(int(c) for c in curve_ks) and k <= max(
            n_docs, 1)}
        pr_curve = precision_recall_points(all_ranks, curve.keys() or ks)
        latencies = meter["latencies"]
        total_latency = float(sum(latencies))
        wall = time.perf_counter() - wall0
        from noelle.runtime.power import sum_samples

        energy = sum_samples(meter["samples"])
        return EmbeddingBenchmarkResult(
            provider_id=provider_id,
            model_id=model_id,
            label=label,
            recall_at_k={k: round(metrics["recall"][k], 4) for k in ks},
            precision_at_k={k: round(metrics["precision"][k], 4) for k in ks},
            mrr=round(metrics["mrr"], 4),
            avg_latency_ms=round(total_latency / total, 2) if total else 0.0,
            total_cost_usd=round(meter["cost"], 6),
            cost_known=meter["cost_known"],
            vram_mb=meter["vram"],
            ndcg_at_k={k: round(metrics["ndcg"][k], 4) for k in ks},
            hit_rate_at_k={k: round(metrics["hit_rate"][k], 4) for k in ks},
            recall_curve={k: round(v, 4) for k, v in curve.items()},
            num_documents=n_docs,
            num_queries=n_queries,
            dimension=int(docs.shape[1]),
            batches=len(latencies),
            batch_size=size,
            total_latency_ms=total_latency,
            batch_latency_p50_ms=stats.percentile(latencies, 50),
            batch_latency_p95_ms=stats.percentile(latencies, 95),
            throughput_items_s=(total / (total_latency / 1000.0)) if total_latency > 0 else None,
            energy_wh=energy.energy_wh,
            power_source=energy.source,
            is_local=is_local(provider),
            wall_time_s=wall,
            per_query=per_query,
            pr_curve=pr_curve,
            similarity=similarity_histogram(top1_relevant, top1_other),
        )

    def _check_dimension(self, dimension: int) -> None:
        if dimension < 1:
            raise LabError("the provider returned empty embeddings")

    def compare(self, targets: Sequence[ModelTarget], k_values: tuple[int, ...] = DEFAULT_K_VALUES, *,
                batch_size: int | None = None, progress: ProgressFn | None = None,
                cancel: threading.Event | None = None, allow_cloud: bool = False,
                curve_ks: Iterable[int] = DEFAULT_CURVE_KS) -> EmbeddingLabReport:
        """Benchmark several models one after another (local models never overlap in memory)."""
        report = EmbeddingLabReport(corpus=dict(self.corpus_info) or {"documents": len(self.documents),
                                                                      "queries": len(self.queries)},
                                    k_values=tuple(sorted(set(k_values))), results=[],
                                    batch_size=int(batch_size or self.batch_size))
        for index, target in enumerate(targets):
            def scoped(payload: dict[str, Any], _i: int = index, _t: ModelTarget = target) -> None:
                emit(progress, model=_t.name, model_index=_i, models=len(targets), **payload)

            try:
                report.results.append(self.benchmark_model(
                    target.provider_id, target.model_id, k_values, batch_size=batch_size, progress=scoped,
                    cancel=cancel, allow_cloud=allow_cloud, curve_ks=curve_ks, label=target.label))
            except LabCancelled:
                report.cancelled = True
                break
            except (LabError, ValueError) as exc:
                provider = None
                try:
                    provider = resolve_provider(target.provider_id, self._lookup)
                except LabError:
                    pass
                report.results.append(EmbeddingBenchmarkResult(
                    provider_id=target.provider_id, model_id=target.model_id, label=target.label, recall_at_k={},
                    precision_at_k={}, mrr=0.0, avg_latency_ms=0.0, total_cost_usd=0.0, vram_mb=0.0,
                    is_local=is_local(provider), error=str(exc)))
        return report


def _as_matrix(output: Any, expected: int) -> list[list[float]]:
    """Provider output as one vector per text (OpenAI returns a flat vector for a single input)."""
    if hasattr(output, "tolist"):
        output = output.tolist()
    if isinstance(output, dict):
        output = output.get("embeddings") or output.get("data") or []
    if not isinstance(output, list) or not output:
        raise LabError("the provider returned no embeddings")
    if not isinstance(output[0], (list, tuple)):
        if expected == 1 and all(isinstance(v, (int, float)) for v in output):
            output = [output]
        else:
            raise LabError("the provider returned malformed embeddings")
    if len(output) != expected:
        raise LabError(f"the provider returned {len(output)} embeddings for {expected} texts")
    return [list(vector) for vector in output]
