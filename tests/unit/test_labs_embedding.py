"""Embedding Retrieval Lab: 5,000-passage batched runs, exact metrics, cancellation, corpus loaders."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import pytest

from noelle.evaluation.labs.common import LabCancelled, LabConsentError, ModelTarget, write_report
from noelle.evaluation.labs.corpus import (
    Corpus,
    DocumentItem,
    HashingEmbeddingProvider,
    QueryItem,
    load_corpus,
    synthetic_corpus,
)
from noelle.evaluation.labs.embedding_lab import EmbeddingEvaluationLab, retrieval_metrics
from noelle.providers.base import NodeResponse, TelemetryRecord
from noelle.runtime.power import EnergySample

RANK_PATTERN = ([1], [2], [3], [5], [8], [11], [20], [150], [2, 5], [1, 4, 30])


class LookupEmbedder:
    """Fake embedding model: a fixed vector per text, batches recorded (local, free)."""

    def __init__(self, vectors: dict[str, list[float]], *, provider_id: str = "fake-embed", local: bool = True,
                 flat_single: bool = False) -> None:
        self.vectors = vectors
        self.id = provider_id
        self.name = "Fake embedder"
        self.is_local = local
        self.flat_single = flat_single
        self.batches: list[int] = []

    def execute(self, request: Any) -> NodeResponse:
        self.batches.append(len(request.texts))
        output: Any = [self.vectors[text] for text in request.texts]
        if self.flat_single and len(output) == 1:
            output = output[0]  # like OpenAI for a one-text request
        return NodeResponse(output=output, telemetry=TelemetryRecord(latency_ms=4.0, cost_usd=0.0001),
                            provider_id=self.id, model_id=request.model)


class ConstantMonitor:
    def start(self) -> Any:
        class Meter:
            def stop(self) -> EnergySample:
                return EnergySample(0.01, 36.0, 1.0, "measured", ("nvidia-smi",))

        return Meter()


def _constructed_corpus(num_docs: int = 5000) -> tuple[Corpus, dict[str, list[float]], list[list[int]]]:
    """Each query owns one basis direction; docs of its group sit at designed ranks, the rest score 0."""
    queries = len(RANK_PATTERN)
    dim = queries + 1
    filler = [0.0] * queries + [1.0]
    vectors: dict[str, list[float]] = {}
    documents: list[DocumentItem] = []
    query_items: list[QueryItem] = []
    expected_ranks: list[list[int]] = []
    for j, ranks in enumerate(RANK_PATTERN):
        relevant: set[str] = set()
        for position in range(1, max(ranks) + 1):
            cos = 1.0 - position / 1000.0
            vec = [0.0] * dim
            vec[j], vec[-1] = cos, math.sqrt(1.0 - cos * cos)
            doc_id = f"g{j}-p{position}"
            text = f"doc {doc_id}"
            vectors[text] = vec
            documents.append(DocumentItem(doc_id, text))
            if position in ranks:
                relevant.add(doc_id)
        q_vec = [0.0] * dim
        q_vec[j] = 1.0
        vectors[f"query {j}"] = q_vec
        query_items.append(QueryItem(f"q{j}", f"query {j}", relevant))
        expected_ranks.append(sorted(ranks))
    index = 0
    while len(documents) < num_docs:
        text = f"filler {index}"
        vectors[text] = filler
        documents.append(DocumentItem(f"filler-{index}", text))
        index += 1
    return Corpus(documents, query_items, name="constructed").validate(), vectors, expected_ranks


def _expected(ranks_per_query: list[list[int]], k: int) -> dict[str, float]:
    n = len(ranks_per_query)
    recall = sum(sum(1 for r in ranks if r <= k) / len(ranks) for ranks in ranks_per_query) / n
    hit = sum(1.0 for ranks in ranks_per_query if min(ranks) <= k) / n
    ndcg = 0.0
    for ranks in ranks_per_query:
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(ranks), k) + 1))
        ndcg += sum(1 / math.log2(r + 1) for r in ranks if r <= k) / ideal
    mrr = sum(1.0 / min(ranks) for ranks in ranks_per_query) / n
    return {"recall": recall, "hit": hit, "ndcg": ndcg / n, "mrr": mrr}


def test_5000_passages_batched_with_exact_metrics() -> None:
    corpus, vectors, expected_ranks = _constructed_corpus(5000)
    assert len(corpus.documents) == 5000
    provider = LookupEmbedder(vectors)
    lab = EmbeddingEvaluationLab(batch_size=256, provider_lookup=lambda _pid: provider,
                                 power_monitor=ConstantMonitor())
    lab.set_corpus(corpus)
    events: list[dict[str, Any]] = []
    result = lab.benchmark_model("fake-embed", "fake-model", (1, 3, 5, 10), progress=events.append)

    assert provider.batches == [len(RANK_PATTERN)] + [256] * 19 + [5000 - 19 * 256]
    assert result.batches == 21 and result.num_documents == 5000 and result.dimension == len(RANK_PATTERN) + 1
    dones = [e["done"] for e in events]
    assert dones == sorted(dones) and dones[-1] == 5000 + len(RANK_PATTERN)
    assert {"queries", "documents", "scoring"} <= {e["stage"] for e in events}
    for k in (1, 3, 5, 10):
        want = _expected(expected_ranks, k)
        assert result.recall_at_k[k] == pytest.approx(want["recall"], abs=1e-4)
        assert result.hit_rate_at_k[k] == pytest.approx(want["hit"], abs=1e-4)
        assert result.ndcg_at_k[k] == pytest.approx(want["ndcg"], abs=1e-4)
    assert result.mrr == pytest.approx(_expected(expected_ranks, 10)["mrr"], abs=1e-4)
    assert result.recall_curve[100] == pytest.approx(_expected(expected_ranks, 100)["recall"], abs=1e-4)
    assert result.per_query[0]["first_relevant_rank"] == 1
    assert result.per_query[7]["first_relevant_rank"] == 150
    assert result.total_cost_usd == pytest.approx(21 * 0.0001)
    assert result.energy_wh == pytest.approx(0.21) and result.power_source == "measured"
    assert result.batch_latency_p95_ms == pytest.approx(4.0)


def test_cancel_stops_between_batches() -> None:
    corpus, vectors, _ = _constructed_corpus(5000)
    provider = LookupEmbedder(vectors)
    lab = EmbeddingEvaluationLab(batch_size=256, provider_lookup=lambda _pid: provider, power_monitor=ConstantMonitor())
    lab.set_corpus(corpus)
    cancel = threading.Event()

    def progress(event: dict[str, Any]) -> None:
        if event["stage"] == "documents" and event["batch"] == 3:
            cancel.set()

    with pytest.raises(LabCancelled):
        lab.benchmark_model("fake-embed", "m", progress=progress, cancel=cancel)
    assert len(provider.batches) == 3  # 1 query batch + 2 document batches, then stop

    cancel.clear()
    report = lab.compare([ModelTarget("fake-embed", "m")], progress=progress, cancel=cancel)
    assert report.cancelled and report.results == []


def test_single_text_batches_and_compare_report(tmp_path: Path) -> None:
    docs = [{"id": f"d{i}", "text": f"t{i}"} for i in range(3)]
    queries = [{"id": "q", "text": "tq", "relevant_doc_ids": ["d2"]}]
    vectors = {"t0": [1.0, 0.0], "t1": [0.0, 1.0], "t2": [0.6, 0.8], "tq": [0.6, 0.8]}
    local = LookupEmbedder(vectors, flat_single=True)
    cloud = LookupEmbedder(vectors, provider_id="fake-cloud", local=False)
    lookup = {"fake-embed": local, "fake-cloud": cloud}.get
    lab = EmbeddingEvaluationLab(batch_size=2, provider_lookup=lookup, power_monitor=ConstantMonitor())
    lab.load_corpus(docs, queries)
    report = lab.compare([ModelTarget("fake-embed", "m", "Local fake"), ModelTarget("fake-cloud", "c")], (1, 2))
    local_result, cloud_result = report.results
    assert local_result.error is None and local_result.recall_at_k[1] == 1.0
    assert local.batches == [1, 2, 1]
    assert cloud_result.error and "cloud" in cloud_result.error  # no consent given
    assert cloud.batches == []
    with pytest.raises(LabConsentError):
        lab.benchmark_model("fake-cloud", "c")
    allowed = lab.benchmark_model("fake-cloud", "c", allow_cloud=True)
    assert allowed.power_source == "" and allowed.is_local is False

    markdown = write_report(tmp_path / "report.md", report).read_text(encoding="utf-8")
    assert "Recall@1" in markdown and "Local fake" in markdown and "Energy" in markdown
    assert allowed.cost_known is True

    class Unpriced(LookupEmbedder):
        def execute(self, request: Any) -> NodeResponse:
            response = super().execute(request)
            response.telemetry.cost_known = False
            return response

    lab_unpriced = EmbeddingEvaluationLab(batch_size=2, provider_lookup=lambda _p: Unpriced(vectors, local=False),
                                          power_monitor=None)
    lab_unpriced.load_corpus(docs, queries)
    unpriced = lab_unpriced.compare([ModelTarget("x", "y", "Unpriced")], (1,), allow_cloud=True)
    assert unpriced.results[0].cost_known is False
    assert "| Unpriced | cloud |" in unpriced.to_markdown() and "| unknown |" in unpriced.to_markdown()
    data = json.loads(write_report(tmp_path / "report.json", report).read_text(encoding="utf-8"))
    assert data["results"][0]["recall_at_k"]["1"] == 1.0
    assert data["corpus"]["documents"] == 3


def test_retrieval_metrics_by_hand() -> None:
    metrics = retrieval_metrics([[1], [3], [2, 4]], [1, 3])
    assert metrics["recall"][1] == pytest.approx((1 + 0 + 0) / 3)
    assert metrics["recall"][3] == pytest.approx((1 + 1 + 0.5) / 3)
    assert metrics["precision"][3] == pytest.approx((1 / 3 + 1 / 3 + 1 / 3) / 3)
    assert metrics["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 2) / 3)
    ideal_two = 1 + 1 / math.log2(3)
    assert metrics["ndcg"][3] == pytest.approx((1 + 1 / math.log2(4) + (1 / math.log2(3)) / ideal_two) / 3)


def test_synthetic_corpus_runs_at_scale_with_hashing_baseline() -> None:
    corpus = synthetic_corpus(5000, 100, seed=3)
    assert len(corpus.documents) == 5000 and len(corpus.queries) == 100
    assert synthetic_corpus(50, 5, seed=3).queries[0].text == synthetic_corpus(50, 5, seed=3).queries[0].text
    provider = HashingEmbeddingProvider(dimension=1024)
    lab = EmbeddingEvaluationLab(batch_size=500, provider_lookup=lambda _pid: provider, power_monitor=ConstantMonitor())
    lab.set_corpus(corpus)
    result = lab.benchmark_model("hashing", "hashing-1024", (1, 10))
    assert provider.calls == 1 + 10
    assert result.recall_at_k[10] >= 0.9
    grouped = synthetic_corpus(100, 10, seed=1, relevant_per_query=2)
    assert all(len(q.relevant_doc_ids) == 2 for q in grouped.queries)


# ------------------------------------------------------------------- loaders
def test_corpus_loaders_beir_jsonl_json_csv(tmp_path: Path) -> None:
    beir = tmp_path / "beir"
    (beir / "qrels").mkdir(parents=True)
    (beir / "corpus.jsonl").write_text(
        "\n".join(json.dumps({"_id": f"doc_{i}", "title": f"T{i}", "text": f"body {i}"}) for i in (1, 10, 2)),
        encoding="utf-8")
    (beir / "queries.jsonl").write_text(json.dumps({"_id": "q1", "text": "find one"}) + "\n" +
                                        json.dumps({"_id": "q2", "text": "orphan"}) + "\n", encoding="utf-8")
    (beir / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\tdoc_1\t1\nq1\tdoc_2\t0\n"
                                             "q2\tmissing\t1\n", encoding="utf-8")
    corpus = load_corpus(beir)
    assert [d.doc_id for d in corpus.documents] == ["doc_1", "doc_10", "doc_2"]
    assert corpus.documents[0].text == "T1. body 1"
    assert [(q.query_id, q.relevant_doc_ids) for q in corpus.queries] == [("q1", {"doc_1"})]
    assert corpus.skipped_queries == 1 and corpus.notes

    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text("\n".join(json.dumps(r) for r in [
        {"id": "doc_1", "text": "alpha"}, {"id": "doc_10", "text": "beta"},
        {"id": "q", "text": "alpha?", "relevant_doc_ids": ["doc_1"]}]), encoding="utf-8")
    loaded = load_corpus(mixed)
    assert len(loaded.documents) == 2 and loaded.queries[0].relevant_doc_ids == {"doc_1"}

    combined = tmp_path / "combined.json"
    combined.write_text(json.dumps({"documents": [{"id": "a", "text": "x"}],
                                    "queries": [{"id": "q", "text": "y", "relevant": "a"}]}), encoding="utf-8")
    assert load_corpus(combined).queries[0].relevant_doc_ids == {"a"}

    docs_csv, queries_csv = tmp_path / "docs.csv", tmp_path / "queries.csv"
    docs_csv.write_text("id,text\nd1,first passage\nd2,second passage\n", encoding="utf-8")
    queries_csv.write_text("id,text,relevant_doc_ids\nq1,which one,d1|d2\n", encoding="utf-8")
    csv_corpus = load_corpus(docs_csv, queries_csv)
    assert csv_corpus.queries[0].relevant_doc_ids == {"d1", "d2"}

    from noelle.evaluation.labs.common import LabInputError

    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"id": "d", "text": "x"}\nnot json\n', encoding="utf-8")
    with pytest.raises(LabInputError, match="line 2"):
        load_corpus(broken)
    duplicate = tmp_path / "dup.jsonl"
    duplicate.write_text('{"id": "d", "text": "x"}\n{"id": "d", "text": "y"}\n'
                         '{"id": "q", "text": "z", "relevant_doc_ids": ["d"]}\n', encoding="utf-8")
    with pytest.raises(LabInputError, match="duplicate"):
        load_corpus(duplicate)
