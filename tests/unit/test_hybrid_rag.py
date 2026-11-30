"""Hybrid retrieval: the FTS5 keyword index, Reciprocal Rank Fusion, retrieval modes, lazy backfill of
older collections and keeping the keyword index in sync with ingest and deletes (fake embedders only)."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from noelle.runtime import rag_engine
from noelle.runtime.errors import BadRequest
from noelle.runtime.rag_engine import RRF_K, RagEngine, keyword_query, reciprocal_rank_fusion

# A "semantic" embedder that knows topic words only: like a small dense model, it has no idea
# what an error code or a part number is, which is exactly where keyword search helps.
TOPICS = {"router": 0, "internet": 0, "network": 0, "wifi": 0, "modem": 0, "reset": 1, "restart": 1,
          "reboot": 1, "error": 2, "problem": 2, "fault": 2, "light": 3, "blinking": 3, "led": 3,
          "password": 4, "login": 4, "account": 4}
DOCS = {
    "reset.txt": "To reset the router, hold the reset button for ten seconds.",
    "lights.txt": "If the internet light is blinking, restart the router and the modem.",
    "codes.txt": "Error E4471 means the firmware update failed; reinstall the firmware.",
    "network.txt": "Network problems are often fixed by a reboot.",
    "wifi.txt": "Change the wifi password from the account login page.",
}
QUESTION = "what does code E4471 mean on my router"


class TopicEmbedder:
    dimension = 8

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(self, texts: list[str], normalize: bool = True, **_kwargs: Any) -> np.ndarray:
        self.encoded.extend(texts)
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                if word in TOPICS:
                    out[row, TOPICS[word]] += 1.0
        if normalize:
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return out


@pytest.fixture()
def docs(tmp_path: Path) -> dict[str, str]:
    folder = tmp_path / "docs"
    folder.mkdir()
    paths = {}
    for name, text in DOCS.items():
        (folder / name).write_text(text, encoding="utf-8")
        paths[name] = str(folder / name)
    return paths


@pytest.fixture()
def store(tmp_path: Path) -> Path:
    return tmp_path / "store"


def ingest(engine: RagEngine, paths: dict[str, str], names: list[str] | None = None) -> None:
    files = [paths[name] for name in (names or list(paths))]
    assert engine.ingest("kb", files, TopicEmbedder(), embedding_model="topic")["documents_added"] == len(files)


def sources(hits: list[dict[str, Any]]) -> list[str]:
    return [hit["source"] for hit in hits]


def raw_rows(store: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(store / "rag.db")) as raw:
        return [tuple(row) for row in raw.execute(sql, params)]


def need_fts() -> None:
    if not RagEngine(Path("unused")).retrieval_modes == rag_engine.RETRIEVAL_MODES:
        pytest.skip("this SQLite build has no FTS5")


# =========================================================================== pure helpers
def test_reciprocal_rank_fusion_scores_and_order() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert [item for item, _ in fused] == [1, 3, 2, 4]
    scores = dict(fused)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62) and scores[3] == pytest.approx(1 / 63 + 1 / 61)
    assert scores[2] == pytest.approx(1 / 62) and scores[4] == pytest.approx(1 / 63)
    # equal scores: the better single rank wins, then the smaller id
    assert [item for item, _ in reciprocal_rank_fusion([[10, 20], [20, 10]])] == [10, 20]
    assert [item for item, _ in reciprocal_rank_fusion([[7], [5]])] == [5, 7]
    assert [item for item, _ in reciprocal_rank_fusion([[1, 2, 3], []])] == [1, 2, 3]
    assert reciprocal_rank_fusion([[9]], k=0) == [(9, 1.0)]


def test_keyword_query_quotes_every_term() -> None:
    assert keyword_query("What does E4471 mean?") == '"What" OR "does" OR "E4471" OR "mean"'
    assert keyword_query("ZX-9000 manual") == '"ZX 9000" OR "ZX" OR "9000" OR "manual"'
    assert keyword_query('NOT "x" AND title:y* NEAR(a b)') == '"NOT" OR "AND" OR "title" OR "NEAR"'
    assert keyword_query("a I ?! 7") == '"7"'  # single letters are dropped, digits kept
    assert keyword_query("") == "" and keyword_query("?!") == ""
    assert keyword_query(" ".join(f"w{i}" for i in range(100))).count(" OR ") == rag_engine.MAX_QUERY_TERMS - 1
    assert keyword_query("café CAFÉ cafe") == '"café" OR "cafe"'  # duplicates (case-insensitive) collapse


def test_keyword_query_is_valid_fts5_for_hostile_input() -> None:
    need_fts()
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(text)")
        conn.execute("INSERT INTO t (rowid, text) VALUES (1, 'the ZX-9000 widget')")
        for text in ('"', "*", "a:b", "NEAR(", "^x", "(-)", 'x" OR "y', "AND OR NOT", "zx-9000"):
            match = keyword_query(text)
            if match:
                conn.execute("SELECT rowid FROM t WHERE t MATCH ?", (match,)).fetchall()
        assert conn.execute("SELECT rowid FROM t WHERE t MATCH ?", (keyword_query("zx-9000"),)).fetchall() == [(1,)]


# ======================================================================== retrieval modes
def test_keyword_search_finds_the_exact_term_dense_search_misses(store: Path, docs: dict[str, str]) -> None:
    need_fts()
    engine = RagEngine(store)
    try:
        ingest(engine, docs)
        dense = engine.query("kb", QUESTION, TopicEmbedder(), top_k=3, retrieval_mode="dense")
        assert "codes.txt" not in sources(dense)  # the embedding knows "router", not "E4471"
        keyword = engine.query("kb", QUESTION, None, top_k=3, retrieval_mode="keyword")  # no embedder needed
        assert keyword[0]["source"] == "codes.txt" and keyword[0]["keyword_rank"] == 1
        assert keyword[0]["retrieval"] == "keyword" and keyword[0]["score"] > 0
        assert [h["score"] for h in keyword] == sorted((h["score"] for h in keyword), reverse=True)
        hybrid = engine.query("kb", QUESTION, TopicEmbedder(), top_k=3)  # hybrid is the default
        assert "codes.txt" in sources(hybrid) and {h["retrieval"] for h in hybrid} == {"hybrid"}
        assert engine.query("kb", "E4471", TopicEmbedder(), top_k=1)[0]["source"] == "codes.txt"  # zero query vector
    finally:
        engine.close()


def test_hybrid_ranking_is_the_rrf_of_both_rankings(store: Path, docs: dict[str, str]) -> None:
    need_fts()
    engine = RagEngine(store)
    try:
        ingest(engine, docs)
        dense = engine.query("kb", QUESTION, TopicEmbedder(), top_k=50, retrieval_mode="dense")
        keyword = engine.query("kb", QUESTION, None, top_k=50, retrieval_mode="keyword")
        fused = reciprocal_rank_fusion([[h["chunk_id"] for h in dense], [h["chunk_id"] for h in keyword]])
        hybrid = engine.query("kb", QUESTION, TopicEmbedder(), top_k=5, retrieval_mode="hybrid")
        assert [h["chunk_id"] for h in hybrid] == [chunk_id for chunk_id, _ in fused[:5]]
        best = 2 / (RRF_K + 1)
        assert [h["score"] for h in hybrid] == pytest.approx([round(s / best, 6) for _, s in fused[:5]])
        assert all(0 < h["score"] <= 1 for h in hybrid)
        by_source = {h["source"]: h for h in hybrid}
        dense_rank = {h["source"]: rank for rank, h in enumerate(dense, start=1)}
        keyword_rank = {h["source"]: rank for rank, h in enumerate(keyword, start=1)}
        for name, hit in by_source.items():
            assert hit["dense_rank"] == dense_rank.get(name) and hit["keyword_rank"] == keyword_rank.get(name)
    finally:
        engine.close()


def test_dense_mode_is_unchanged(store: Path, docs: dict[str, str]) -> None:
    need_fts()
    hybrid_engine = RagEngine(store)
    dense_only = RagEngine(store, use_fts=False)
    try:
        ingest(hybrid_engine, docs)
        for question in (QUESTION, "reset the router", "wifi password", "blinking light"):
            expected = dense_only.query("kb", question, TopicEmbedder(), top_k=4)
            got = hybrid_engine.query("kb", question, TopicEmbedder(), top_k=4, retrieval_mode="dense")
            assert got == expected
            assert all(set(hit) == {"source", "path", "chunk_id", "chunk_index", "page", "text", "score"}
                       for hit in got)
        assert dense_only.retrieval_modes == ("dense",) and dense_only.default_retrieval_mode == "dense"
        assert dense_only.resolve_mode("hybrid") == "dense"  # no FTS5: keyword modes fall back
        assert "retrieval" not in dense_only.query("kb", QUESTION, TopicEmbedder(), retrieval_mode="keyword")[0]
    finally:
        hybrid_engine.close()
        dense_only.close()


def test_mode_resolution_settings_and_aliases(store: Path, docs: dict[str, str]) -> None:
    need_fts()
    from noelle.config import get_settings

    engine = RagEngine(store)
    try:
        assert engine.default_retrieval_mode == "hybrid"
        get_settings().set("rag.retrieval_mode", "dense")
        assert engine.default_retrieval_mode == "dense"
        get_settings().set("rag.retrieval_mode", "bm25")
        assert engine.default_retrieval_mode == "keyword"
        get_settings().set("rag.retrieval_mode", "nonsense")  # a bad setting never breaks search
        assert engine.default_retrieval_mode == "hybrid"
        assert RagEngine(store, retrieval_mode="semantic").default_retrieval_mode == "dense"
        assert engine.resolve_mode("RRF") == "hybrid" and engine.resolve_mode(" Keyword ") == "keyword"
        ingest(engine, docs, ["codes.txt"])
        with pytest.raises(BadRequest, match="retrieval mode"):
            engine.query("kb", "E4471", TopicEmbedder(), retrieval_mode="telepathy")
    finally:
        engine.close()


def test_keyword_failure_falls_back_to_dense(store: Path, docs: dict[str, str],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    need_fts()
    engine = RagEngine(store)
    try:
        ingest(engine, docs)
        expected = engine.query("kb", "reset the router", TopicEmbedder(), top_k=3, retrieval_mode="dense")
        monkeypatch.setattr(rag_engine, "keyword_query", lambda _text: "NEAR(")  # an FTS5 syntax error
        assert engine.query("kb", "reset the router", TopicEmbedder(), top_k=3) == expected
        assert engine.query("kb", "reset the router", TopicEmbedder(), top_k=3, retrieval_mode="keyword") == expected
    finally:
        engine.close()


# ================================================================= backfill and syncing
def test_collections_from_before_keyword_search_are_backfilled_without_reembedding(
        store: Path, docs: dict[str, str]) -> None:
    need_fts()
    old = RagEngine(store, use_fts=False)  # stands in for a Noelle build without keyword search
    ingest(old, docs)
    old.close()
    with closing(sqlite3.connect(store / "rag.db")) as raw:  # and its schema: no fts_state, no FTS tables
        raw.execute("DROP TABLE fts_state")
        raw.commit()
    blobs = raw_rows(store, "SELECT id, embedding FROM chunks ORDER BY id")
    assert not raw_rows(store, "SELECT name FROM sqlite_master WHERE name LIKE 'fts_%'")

    engine = RagEngine(store)
    embedder = TopicEmbedder()
    try:
        hits = engine.query("kb", "E4471", embedder, retrieval_mode="keyword")
        assert hits[0]["source"] == "codes.txt" and embedder.encoded == []  # nothing was embedded
        assert raw_rows(store, "SELECT COUNT(*) FROM fts_chunks_1") == [(len(DOCS),)]
        assert raw_rows(store, "SELECT revision FROM fts_state") == raw_rows(store, "SELECT revision FROM collections")
        engine.query("kb", QUESTION, embedder)
        assert embedder.encoded == [QUESTION]  # hybrid embeds the question only
        assert raw_rows(store, "SELECT id, embedding FROM chunks ORDER BY id") == blobs
    finally:
        engine.close()


def test_changes_by_a_process_without_fts5_mark_the_index_stale(store: Path, docs: dict[str, str]) -> None:
    need_fts()
    engine = RagEngine(store)
    plain = RagEngine(store, use_fts=False)
    try:
        ingest(engine, docs, ["reset.txt", "lights.txt"])
        ingest(plain, docs, ["codes.txt"])  # bumps the revision; the keyword index does not see it
        assert raw_rows(store, "SELECT COUNT(*) FROM fts_chunks_1") == [(2,)]
        assert engine.query("kb", "E4471", None, retrieval_mode="keyword")[0]["source"] == "codes.txt"
        assert raw_rows(store, "SELECT COUNT(*) FROM fts_chunks_1") == [(3,)]
        assert plain.delete_document("kb", docs["codes.txt"])  # stale again: the row is gone from chunks only
        assert engine.query("kb", "E4471", None, retrieval_mode="keyword") == []
        assert raw_rows(store, "SELECT COUNT(*) FROM fts_chunks_1") == [(2,)]
    finally:
        engine.close()
        plain.close()


def test_ingest_and_deletes_keep_the_keyword_index_in_sync(store: Path, docs: dict[str, str],
                                                           tmp_path: Path) -> None:
    need_fts()
    engine = RagEngine(store)

    def in_sync() -> bool:
        chunks = raw_rows(store, "SELECT id, text FROM chunks ORDER BY id")
        indexed = raw_rows(store, "SELECT rowid, text FROM fts_chunks_1 ORDER BY rowid")
        state = raw_rows(store, "SELECT revision FROM fts_state WHERE collection_id = 1")
        return chunks == indexed and state == raw_rows(store, "SELECT revision FROM collections WHERE id = 1")

    try:
        ingest(engine, docs)
        assert in_sync()
        changed = Path(docs["codes.txt"])
        changed.write_text("Error E5582 means the fan stopped.", encoding="utf-8")
        assert engine.ingest("kb", [str(changed)], TopicEmbedder(), embedding_model="topic")["documents_replaced"] == 1
        assert in_sync()
        assert engine.query("kb", "E4471", None, retrieval_mode="keyword") == []
        assert engine.query("kb", "E5582", None, retrieval_mode="keyword")[0]["source"] == "codes.txt"

        assert engine.delete_document("kb", docs["wifi.txt"])
        assert in_sync() and engine.query("kb", "wifi password", None, retrieval_mode="keyword") == []

        assert engine.delete_collection("kb")
        assert not raw_rows(store, "SELECT name FROM sqlite_master WHERE name LIKE 'fts_chunks_1%'")
        assert raw_rows(store, "SELECT * FROM fts_state") == []
    finally:
        engine.close()


def test_orphan_keyword_index_is_dropped_by_the_next_engine(store: Path, docs: dict[str, str]) -> None:
    need_fts()
    engine = RagEngine(store)
    ingest(engine, docs)
    engine.close()
    plain = RagEngine(store, use_fts=False)
    assert plain.delete_collection("kb")  # cannot drop the FTS5 table: it is left behind
    plain.close()
    assert raw_rows(store, "SELECT name FROM sqlite_master WHERE name = 'fts_chunks_1'")
    reopened = RagEngine(store)
    try:
        assert reopened.list_collections() == []
        assert not raw_rows(store, "SELECT name FROM sqlite_master WHERE name LIKE 'fts_chunks%'")
    finally:
        reopened.close()


def test_empty_queries_and_collections(store: Path, docs: dict[str, str]) -> None:
    need_fts()
    engine = RagEngine(store)
    try:
        ingest(engine, docs)
        assert engine.query("kb", "   ", TopicEmbedder(), retrieval_mode="keyword") == []
        assert engine.query("kb", "?!", TopicEmbedder()) == []  # no terms and a zero vector
        assert engine.query("kb", "zebra", None, retrieval_mode="keyword") == []
        with pytest.raises(BadRequest):
            engine.query("missing", "E4471", None, retrieval_mode="keyword")
    finally:
        engine.close()
