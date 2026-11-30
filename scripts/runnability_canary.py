#!/usr/bin/env python3
"""Nightly runnability canary: which trending Hub models would Noelle refuse to run?

Lists the top N trending models of every Discover category (the category -> pipeline-tag mapping in
:mod:`noelle.runtime.tasks`, merged the way the Discover pager merges them), runs
:mod:`noelle.runtime.runnability` on the list metadata alone (``library_name``, ``tags``,
``pipeline_tag``, ``gated``; no downloads, no config reads, no runtime facts) and writes a Markdown
summary:

* the share of ``UNSUPPORTED_LIBRARY`` verdicts per category;
* every ``library_name`` that runnability's known-library table does not cover — the next "Kokoro"
  shows up here before users hit it.

Needs only ``huggingface_hub`` and Noelle's pure-Python runnability rules (no torch, no Qt). Uses no
token. Exit code 0 on success; 1 only when the script itself fails or every category's Hub query fails.

    python scripts/runnability_canary.py --limit 30 --output runnability-canary.md
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from noelle.runtime import runnability, tasks

EXPAND = ["pipeline_tag", "library_name", "tags", "gated", "trendingScore", "downloads"]
SORT = "trending_score"
DEFAULT_LIMIT = 30
EXAMPLES_PER_CATEGORY = 10


@dataclass
class ModelRow:
    model_id: str
    pipeline_tag: str | None
    library: str | None
    gated: bool
    verdict: str
    engine: str | None
    trending: float


@dataclass
class CategoryReport:
    key: str
    label: str
    pipeline_tags: tuple[str, ...]
    rows: list[ModelRow] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.rows)

    def count(self, verdict: str) -> int:
        return sum(1 for row in self.rows if row.verdict == verdict)

    @property
    def unsupported_share(self) -> float:
        return self.count(runnability.UNSUPPORTED_LIBRARY) / self.total if self.total else 0.0

    @property
    def failed(self) -> bool:
        return not self.rows and bool(self.errors)


@dataclass
class CanaryReport:
    limit: int
    generated_at: str
    categories: list[CategoryReport]

    def unknown_libraries(self) -> list[tuple[str, int, list[str], str]]:
        """``(library, models, categories, example id)`` for libraries runnability has no engine row for."""
        known = runnability.known_libraries()
        counts: Counter[str] = Counter()
        where: dict[str, list[str]] = {}
        example: dict[str, str] = {}
        for category in self.categories:
            for row in category.rows:
                if not row.library or row.library in known:
                    continue
                counts[row.library] += 1
                labels = where.setdefault(row.library, [])
                if category.label not in labels:
                    labels.append(category.label)
                example.setdefault(row.library, row.model_id)
        return [(library, count, where[library], example[library])
                for library, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]

    @property
    def all_failed(self) -> bool:
        return bool(self.categories) and all(category.failed for category in self.categories)


def _attr(info: Any, *names: str) -> Any:
    for name in names:
        value = info.get(name) if isinstance(info, dict) else getattr(info, name, None)
        if value is not None:
            return value
    return None


def _trending(info: Any) -> float:
    value = _attr(info, "trending_score", "trendingScore")
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _row(info: Any) -> ModelRow:
    model_id = str(_attr(info, "id", "modelId") or "?")
    pipeline_tag = _attr(info, "pipeline_tag")
    library = _attr(info, "library_name")
    gated_value = _attr(info, "gated")
    gated = bool(gated_value) and gated_value not in ("false", "False")
    # Metadata only: no siblings, no config, no worker facts. Deterministic on any runner.
    verdict = runnability.assess(family=tasks.task_family(pipeline_tag), library=library, files=(), config={},
                                 gated=gated, facts=None)
    return ModelRow(model_id, pipeline_tag, str(library).lower() if library else None, gated, verdict.verdict,
                    verdict.engine, _trending(info))


def scan_category(api: Any, modality: tasks.Modality, limit: int) -> CategoryReport:
    report = CategoryReport(modality.key, modality.label, tuple(modality.pipeline_tags))
    tags = modality.pipeline_tags
    per_tag = limit if len(tags) <= 1 else max(10, limit // len(tags))  # same split as Discover's pager
    seen: set[str] = set()
    rows: list[ModelRow] = []
    for tag in tags:
        try:
            for info in api.list_models(pipeline_tag=tag, sort=SORT, limit=per_tag, expand=list(EXPAND)):
                row = _row(info)
                if row.model_id not in seen:
                    seen.add(row.model_id)
                    rows.append(row)
        except Exception as exc:  # noqa: BLE001 - one failing tag must not hide the others
            report.errors.append(f"{tag}: {type(exc).__name__}: {str(exc)[:200]}")
    rows.sort(key=lambda row: row.trending, reverse=True)
    report.rows = rows[:limit]
    return report


def run_canary(api: Any, *, limit: int = DEFAULT_LIMIT,
               modalities: Iterable[tasks.Modality] = tasks.MODALITIES) -> CanaryReport:
    categories = [scan_category(api, modality, limit) for modality in modalities]
    return CanaryReport(limit, time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), categories)


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(report: CanaryReport) -> str:
    unsupported = runnability.UNSUPPORTED_LIBRARY
    lines = [
        "# Runnability canary",
        "",
        f"Generated {report.generated_at}. Top {report.limit} trending models per Discover category, judged by "
        "`noelle.runtime.runnability` from list metadata only (`library_name`, `tags`, `pipeline_tag`, `gated`; "
        "no downloads, no config, no runtime facts). Models that need a config read show as `UNKNOWN`.",
        "",
        "## UNSUPPORTED_LIBRARY share per category",
        "",
        "| Category | Pipeline tags | Models | UNSUPPORTED_LIBRARY | Share | RUNNABLE | NEEDS_COMPONENT | UNKNOWN | "
        "Other |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for category in report.categories:
        counted = (category.count(unsupported) + category.count(runnability.RUNNABLE)
                   + category.count(runnability.NEEDS_COMPONENT) + category.count(runnability.UNKNOWN))
        share = f"{category.unsupported_share:.1%}" if category.total else "n/a"
        lines.append(f"| {_cell(category.label)} | {', '.join(category.pipeline_tags)} | {category.total} | "
                     f"{category.count(unsupported)} | {share} | {category.count(runnability.RUNNABLE)} | "
                     f"{category.count(runnability.NEEDS_COMPONENT)} | {category.count(runnability.UNKNOWN)} | "
                     f"{category.total - counted} |")
    lines += ["", "## Libraries not in runnability's known-library table", ""]
    unknown = report.unknown_libraries()
    if unknown:
        lines += ["| library_name | Models | Categories | Example |", "|---|---:|---|---|"]
        lines += [f"| `{_cell(library)}` | {count} | {_cell(', '.join(labels))} | `{_cell(example)}` |"
                  for library, count, labels, example in unknown]
    else:
        lines.append("None: every `library_name` seen maps to a Noelle engine.")
    lines += ["", "## Unsupported models", ""]
    any_unsupported = False
    for category in report.categories:
        rows = [row for row in category.rows if row.verdict == unsupported][:EXAMPLES_PER_CATEGORY]
        if not rows:
            continue
        any_unsupported = True
        lines.append(f"**{_cell(category.label)}**: " + ", ".join(
            f"`{_cell(row.model_id)}` ({_cell(row.library or 'no library')})" for row in rows))
        lines.append("")
    if not any_unsupported:
        lines += ["None.", ""]
    errors = [(category.label, error) for category in report.categories for error in category.errors]
    if errors:
        lines += ["## Hub errors", ""]
        lines += [f"- {_cell(label)} / {_cell(error)}" for label, error in errors]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _positive_int(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 500:
        raise argparse.ArgumentTypeError("choose a limit between 1 and 500")
    return number


def main(argv: Sequence[str] | None = None, *, api: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=_positive_int, default=DEFAULT_LIMIT,
                        help="trending models per Discover category (default: %(default)s)")
    parser.add_argument("--output", default="runnability-canary.md", help="Markdown summary to write")
    parser.add_argument("--endpoint", default=None, help="Hub endpoint (default: huggingface.co)")
    args = parser.parse_args(argv)
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(endpoint=args.endpoint, token=False)  # public metadata only; never a token
    report = run_canary(api, limit=args.limit)
    text = render_markdown(report)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(text)
    if report.all_failed:
        print("error: every Hub query failed; see 'Hub errors' above.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
