"""Retrieval corpora for the Embedding Lab: loaders, a synthetic benchmark and a hashing baseline.

Accepted layouts:

* **BEIR folder**: ``corpus.jsonl`` (``_id``, ``title``, ``text``), ``queries.jsonl`` (``_id``,
  ``text``) and ``qrels/<split>.tsv`` (``query-id  corpus-id  score``; score > 0 is relevant).
* **One JSONL file** mixing documents and queries: a line with ``relevant_doc_ids`` (or
  ``relevant``) is a query, any other line a document; ``type: doc|query`` may make it explicit.
* **One JSON file**: ``{"documents": [...], "queries": [...]}``.
* **Two files** (documents + queries), each JSONL, JSON list or CSV.
* **CSV**: columns ``id``, ``text`` and optionally ``type`` and ``relevant_doc_ids`` (ids separated
  by ``|``, ``;`` or ``,``).

Ids are compared exactly (``doc_1`` never matches ``doc_10``).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from noelle.app.i18n import tr
from noelle.evaluation.labs.common import LabInputError

_ID_KEYS = ("id", "_id", "doc_id", "query_id", "qid", "pid")
_TEXT_KEYS = ("text", "passage", "content", "body", "query", "question")
_REL_KEYS = ("relevant_doc_ids", "relevant", "relevant_ids", "positives", "positive_ids")


@dataclass
class DocumentItem:
    doc_id: str
    text: str


@dataclass
class QueryItem:
    query_id: str
    text: str
    relevant_doc_ids: set[str]


@dataclass
class Corpus:
    documents: list[DocumentItem]
    queries: list[QueryItem]
    name: str = ""
    source: str = ""
    skipped_queries: int = 0
    notes: list[str] = field(default_factory=list)

    def validate(self) -> Corpus:
        """Drop relevance ids that are not in the corpus and queries left without any; reject duplicates."""
        seen: set[str] = set()
        for doc in self.documents:
            if doc.doc_id in seen:
                raise LabInputError(tr("corpus.duplicate_document_id", "duplicate document id '{doc_id}'",
                                       doc_id=doc.doc_id))
            seen.add(doc.doc_id)
        if not self.documents:
            raise LabInputError(tr("corpus.no_documents", "the corpus has no documents"))
        kept: list[QueryItem] = []
        unknown = 0
        for query in self.queries:
            known = {d for d in query.relevant_doc_ids if d in seen}
            unknown += len(query.relevant_doc_ids) - len(known)
            if known:
                kept.append(QueryItem(query.query_id, query.text, known))
            else:
                self.skipped_queries += 1
        if unknown:
            self.notes.append(f"{unknown} relevance id(s) are not in the corpus and were ignored")
        if self.skipped_queries:
            self.notes.append(f"{self.skipped_queries} query(ies) without a relevant document in the corpus "
                              "were skipped")
        self.queries = kept
        if not self.queries:
            raise LabInputError(tr("corpus.no_query_with_relevant_document",
                                   "no query has a relevant document in the corpus"))
        return self

    def stats(self) -> dict[str, Any]:
        rel = [len(q.relevant_doc_ids) for q in self.queries]
        return {"name": self.name, "source": self.source, "documents": len(self.documents),
                "queries": len(self.queries), "skipped_queries": self.skipped_queries,
                "avg_relevant_per_query": (sum(rel) / len(rel)) if rel else 0.0, "notes": list(self.notes)}

    @classmethod
    def from_dicts(cls, documents: Iterable[dict[str, Any]], queries: Iterable[dict[str, Any]],
                   name: str = "") -> Corpus:
        docs = [_document(d, i) for i, d in enumerate(documents, start=1)]
        qs = [_query(q, i) for i, q in enumerate(queries, start=1)]
        return cls(docs, qs, name=name)


# ============================================================================
# loaders
# ============================================================================


def _first(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    return None


def _document(record: dict[str, Any], line: int) -> DocumentItem:
    doc_id = _first(record, _ID_KEYS)
    text = _first(record, _TEXT_KEYS)
    if doc_id is None or text is None:
        raise LabInputError(tr("corpus.document_needs_id_and_text", "document {line}: needs an 'id' and a 'text'",
                               line=line))
    title = record.get("title")
    body = f"{title}. {text}" if title else str(text)
    return DocumentItem(str(doc_id), body)


def _relevant_ids(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {part.strip() for part in re.split(r"[|;,]", value) if part.strip()}
    if isinstance(value, dict):  # {"doc_1": 1, "doc_2": 0}
        return {str(k) for k, v in value.items() if _positive(v)}
    if isinstance(value, (list, tuple, set)):
        return {str(v) for v in value if str(v).strip()}
    return {str(value)}


def _positive(value: Any) -> bool:
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return bool(value)


def _query(record: dict[str, Any], line: int) -> QueryItem:
    query_id = _first(record, _ID_KEYS)
    text = _first(record, ("query", "question", "text"))
    if query_id is None or text is None:
        raise LabInputError(tr("corpus.query_needs_id_and_text", "query {line}: needs an 'id' and a 'text'",
                               line=line))
    return QueryItem(str(query_id), str(text), _relevant_ids(_first(record, _REL_KEYS)))


def _is_query(record: dict[str, Any]) -> bool:
    kind = str(record.get("type") or record.get("kind") or "").lower()
    if kind:
        return kind.startswith("q")
    return any(key in record for key in _REL_KEYS)


def _read_records(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise LabInputError(tr("labs_engine_common.cannot_read", "cannot read {path}: {error}", path=path,
                               error=exc)) from exc
    suffix = path.suffix.lower()
    if suffix == ".csv" or suffix == ".tsv":
        reader = csv.DictReader(io.StringIO(text), delimiter="\t" if suffix == ".tsv" else ",")
        return [{k.strip().lower(): (v or "").strip() for k, v in row.items() if k} for row in reader]
    if suffix == ".json":
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise LabInputError(tr("corpus.invalid_json", "{file}: invalid JSON: {error}", file=path.name,
                                   error=exc)) from exc
        if isinstance(data, dict):
            records: list[dict[str, Any]] = []
            for doc in data.get("documents") or data.get("corpus") or []:
                records.append({**doc, "type": "doc"})
            for query in data.get("queries") or []:
                records.append({**query, "type": "query"})
            return records
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
        raise LabInputError(tr("corpus.expected_object_or_list", "{file}: expected an object or a list",
                               file=path.name))
    records = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            record = json.loads(stripped)
        except ValueError as exc:
            raise LabInputError(tr("labs_engine_common.line_invalid_json", "{file} line {line}: invalid JSON "
                                   "({error})", file=path.name, line=number, error=exc.msg)) from exc
        if not isinstance(record, dict):
            raise LabInputError(tr("labs_engine_common.line_expected_object", "{file} line {line}: expected a "
                                   "JSON object", file=path.name, line=number))
        records.append(record)
    return records


def load_beir(directory: str | Path, split: str = "test") -> Corpus:
    root = Path(directory).expanduser()
    corpus_file, queries_file = root / "corpus.jsonl", root / "queries.jsonl"
    qrels = root / "qrels" / f"{split}.tsv"
    if not qrels.is_file():
        candidates = sorted((root / "qrels").glob("*.tsv")) if (root / "qrels").is_dir() else []
        if not candidates:
            raise LabInputError(tr("corpus.no_qrels", "{folder}: no qrels/<split>.tsv found (BEIR layout)",
                                   folder=root.name))
        qrels = candidates[0]
    documents = [_document(r, i) for i, r in enumerate(_read_records(corpus_file), start=1)]
    texts = {str(_first(r, _ID_KEYS)): str(_first(r, ("text", "query")) or "") for r in _read_records(queries_file)}
    relevant: dict[str, set[str]] = {}
    with qrels.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            parts = line.strip().split("\t") if "\t" in line else line.split()
            if len(parts) < 2 or (number == 1 and not parts[-1].replace(".", "").lstrip("-").isdigit()):
                continue  # header or blank
            query_id, doc_id = parts[0], parts[1]
            score = parts[2] if len(parts) > 2 else "1"
            if _positive(score):
                relevant.setdefault(query_id, set()).add(doc_id)
    queries = [QueryItem(qid, texts[qid], rel) for qid, rel in relevant.items() if qid in texts]
    return Corpus(documents, queries, name=root.name, source=str(root)).validate()


def load_corpus(path: str | Path, queries_path: str | Path | None = None, *, split: str = "test") -> Corpus:
    """Load any supported layout (see the module docstring) and validate it."""
    source = Path(path).expanduser()
    if source.is_dir():
        return load_beir(source, split)
    if not source.is_file():
        raise LabInputError(tr("corpus.does_not_exist", "{path} does not exist", path=source))
    records = _read_records(source)
    if queries_path:
        query_records = _read_records(Path(queries_path).expanduser())
        documents = [_document(r, i) for i, r in enumerate(records, start=1)]
        queries = [_query(r, i) for i, r in enumerate(query_records, start=1)]
    else:
        documents = [_document(r, i) for i, r in enumerate(records, start=1) if not _is_query(r)]
        queries = [_query(r, i) for i, r in enumerate(records, start=1) if _is_query(r)]
    return Corpus(documents, queries, name=source.stem, source=str(source)).validate()


# ============================================================================
# synthetic benchmark corpus
# ============================================================================

_FILLER = ("quarterly", "regional", "logistics", "invoice", "warehouse", "network", "latency", "budget", "policy",
           "supplier", "audit", "storage", "customer", "contract", "forecast", "compliance", "service", "hardware",
           "pipeline", "dataset", "summary", "incident", "review", "schedule", "capacity", "margin", "inventory")
_SYLLABLES = ("ka", "lo", "mi", "ne", "ru", "sa", "to", "vi", "ze", "qua", "dri", "fen", "gor", "hul", "jex", "pli")


def synthetic_corpus(num_docs: int = 5000, num_queries: int = 200, *, seed: int = 0,
                     relevant_per_query: int = 1, filler_words: int = 8) -> Corpus:
    """A reproducible corpus with exact ground truth for pipeline-scale tests and smoke benchmarks.

    Every relevance group shares a unique pseudo-word code (repeated so it outweighs the shared
    filler vocabulary); its query asks for that code, so any lexical or semantic embedder should
    rank the group first.
    """
    if num_docs < 1 or num_queries < 1:
        raise ValueError("num_docs and num_queries must be positive")
    rng = random.Random(seed)
    group = max(1, int(relevant_per_query))
    codes: list[str] = []
    used: set[str] = set()
    while len(codes) < math.ceil(num_docs / group):
        code = "".join(rng.choice(_SYLLABLES) for _ in range(4))
        if code not in used:
            used.add(code)
            codes.append(code)
    documents = []
    for index in range(num_docs):
        words = " ".join(rng.choice(_FILLER) for _ in range(filler_words))
        code = codes[index // group]
        documents.append(DocumentItem(f"doc-{index:05d}", f"Record {index}: {words}. Reference code {code} "
                                                          f"(filed as {code}, indexed as {code})."))
    queries = []
    groups = math.ceil(num_docs / group)
    targets = rng.sample(range(groups), k=min(num_queries, groups))
    for number, target in enumerate(targets):
        members = {f"doc-{i:05d}" for i in range(target * group, min(num_docs, (target + 1) * group))}
        filler = " ".join(rng.choice(_FILLER) for _ in range(3))
        queries.append(QueryItem(f"q-{number:04d}", f"Which {filler} record is filed as {codes[target]}, "
                                                    f"reference code {codes[target]}?", members))
    return Corpus(documents, queries, name=f"synthetic-{num_docs}", source=f"synthetic(seed={seed})").validate()


# ============================================================================
# hashing baseline embedder (no ML): a lexical reference point and a test double
# ============================================================================


def hashed_vector(text: str, dimension: int = 256) -> list[float]:
    """Signed feature hashing of lowercase word tokens (L2-normalized)."""
    vector = [0.0] * dimension
    for token in re.findall(r"\w+", text.lower()):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dimension
        vector[bucket] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else vector


class HashingEmbeddingProvider:
    """A local, dependency-free "embedding model" for pipeline checks (lexical overlap only)."""

    is_local = True

    def __init__(self, provider_id: str = "hashing", dimension: int = 256) -> None:
        self.id = provider_id
        self.name = "Hashing baseline (lexical)"
        self.dimension = dimension
        self.calls = 0

    def get_capabilities(self) -> Any:
        from noelle.providers.base import ProviderCapabilities

        return ProviderCapabilities(provider_id=self.id, display_name=self.name, is_local=True,
                                    modalities={"embedding"}, supported_models=["hashing-256"])

    def estimate_cost(self, _request: Any) -> float:
        return 0.0

    def execute(self, request: Any) -> Any:
        from noelle.providers.base import NodeResponse, TelemetryRecord

        start = time.perf_counter()
        self.calls += 1
        texts = list(request.texts or [request.prompt])
        vectors = [hashed_vector(text, self.dimension) for text in texts]
        latency = (time.perf_counter() - start) * 1000.0
        return NodeResponse(output=vectors, telemetry=TelemetryRecord(latency_ms=latency), provider_id=self.id,
                            model_id=request.model or "hashing-256")
