#!/usr/bin/env python3
"""Benchmark: chat-history search over 10,000 messages in ``ConversationStore``.

Run by hand (pytest does not collect ``bench_*.py``)::

    python tests/perf/bench_history_search.py [--messages 10000] [--conversations 200] [--repeat 20]

Builds a throwaway ``chats.db`` in a temporary folder (never ``~/.noelle``), times the inserts,
then times ``list_conversations(search=...)`` for common, rare, multi-word, punctuated, missing
and hostile queries — through SQLite FTS5 and through the LIKE fallback — and prints a table.
No models are involved, so there is no ``--real`` mode.
"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORDS = ("the a to of and in is it you that for on with as this be are was have not or can my your "
         "router network firmware update model memory token speed answer question python function error "
         "install download server local offline document search result summary translate weather music "
         "travel recipe budget meeting project deadline invoice report chart table image voice audio camera "
         "battery laptop phone screen keyboard window folder file backup cloud privacy setting account").split()
RARE = (("E4471", 997), ("ZX-9000 widget", 3001), ("Kuala Lumpur", 499))  # term, every n-th message
QUERIES = ("router", "E4471", "zx-9000 widget", "firmware update", "kuala lumpur", "the", "nonexistentterm",
           '"quoted" OR NOT (x')


def build(store: object, messages: int, conversations: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    ids = [store.create_conversation(f"Chat {i}") for i in range(conversations)]  # type: ignore[attr-defined]
    timings = []
    for index in range(messages):
        words = [rng.choice(WORDS) for _ in range(rng.randint(8, 60))]
        for term, every in RARE:
            if index % every == 0:
                words.insert(rng.randint(0, len(words)), term)
        role = "user" if index % 2 == 0 else "assistant"
        started = time.perf_counter()
        store.add_message(ids[index % conversations], role, " ".join(words))  # type: ignore[attr-defined]
        timings.append((time.perf_counter() - started) * 1000.0)
    return timings


def time_search(store: object, query: str, repeat: int) -> tuple[int, list[float]]:
    samples, hits = [], 0
    for _ in range(repeat):
        started = time.perf_counter()
        hits = len(store.list_conversations(search=query, limit=1000))  # type: ignore[attr-defined]
        samples.append((time.perf_counter() - started) * 1000.0)
    return hits, samples


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round((len(ordered) - 1) * pct / 100.0)))]


def table(headers: list[str], rows: list[list[object]]) -> str:
    cells = [[str(c) for c in row] for row in [headers, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    lines = ["  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths)))
             for row in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--messages", type=int, default=10_000)
    parser.add_argument("--conversations", type=int, default=200)
    parser.add_argument("--repeat", type=int, default=20, help="timed runs per query")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="noelle-bench-") as scratch:
        os.environ.setdefault("NOELLE_HOME", str(Path(scratch) / "home"))
        from noelle.app.services.conversation_store import ConversationStore

        store = ConversationStore(Path(scratch) / "chats.db")
        try:
            started = time.perf_counter()
            inserts = build(store, args.messages, max(1, args.conversations), args.seed)
            build_s = time.perf_counter() - started
            size = (Path(scratch) / "chats.db").stat().st_size
            print(f"Inserted {args.messages:,} messages into {args.conversations} chats in {build_s:.2f} s "
                  f"(p50 {statistics.median(inserts):.3f} ms, p95 {percentile(inserts, 95):.3f} ms per message; "
                  f"database {size / 1e6:.1f} MB; FTS5 {'on' if store.fts else 'unavailable'})\n")
            rows: list[list[object]] = []
            engines = [("fts5", True), ("like", False)] if store.fts else [("like", False)]
            for name, fts in engines:
                store.fts = fts
                for query in QUERIES:
                    time_search(store, query, 2)  # warm the page cache
                    hits, samples = time_search(store, query, args.repeat)
                    rows.append([query, name, hits, f"{statistics.median(samples):.2f}",
                                 f"{percentile(samples, 95):.2f}", f"{max(samples):.2f}"])
            print(table(["query", "engine", "chats", "p50 ms", "p95 ms", "max ms"], rows))
        finally:
            store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
