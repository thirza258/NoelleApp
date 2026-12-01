"""Evaluation Lab core: datasets, deterministic local scorers and result summaries.

A dataset is a JSONL file. An optional first line describes it::

    {"_dataset": {"name": "reasoning-math", "title": "Arithmetic word problems", "category": "reasoning",
                  "description": "..."}}

Every other line is one case::

    {"id": "m1", "prompt": "What is 17 x 23? Answer with just the number.", "expected": 391, "scorer": "numeric"}

Fields: ``prompt`` or ``messages`` (OpenAI-style), optional ``system``, ``expected``,
``scorer`` (exact | contains | contains_all | regex | numeric | choice | json | none),
``choices`` (for ``choice``), ``forbid`` (regexes that must not match, for ``regex``),
``flags`` (regex flags, default ``["i", "m"]``), ``tolerance`` (``numeric``),
``tags`` and ``max_new_tokens``. Optional quality fields: ``context`` (a passage or a
list of passages the answer may draw on; it is *not* sent to the model, put it in the
prompt too when the model should see it), ``perplexity_text`` (the text perplexity is
measured on, instead of the reference answer) and ``hallucination_check`` (true/false
to force or skip the hallucination heuristic for the case).

Scoring is local and deterministic — no model judges another — so a run is
reproducible from the dataset digest, the model revision and the generation
parameters. Pure Python (no torch, no Qt): the worker scores cases as they
finish and the UI/CLI reuse the same summaries.

Two quality metrics complement the scorers:

* **Perplexity** of the model on each case's reference text (measured in the
  worker, transformers engines only; see :mod:`noelle.runtime.evaluation_runner`).
* **Hallucination rate** — a *heuristic*: the share of checked cases whose output
  contains numbers, dates, quantities or capitalised multi-word names that appear
  nowhere in the case's input, context or reference (:func:`check_hallucination`).
  It flags unsupported specifics; it cannot judge paraphrases or reasoning.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

BUILTIN_DIR = Path(__file__).resolve().parents[1] / "config" / "eval_datasets"
SCORERS = ("exact", "contains", "contains_all", "regex", "numeric", "choice", "json", "none")
MAX_CASES = 5000
MAX_OUTPUT_CHARS = 8000
_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_FLAG_MAP = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL, "x": re.VERBOSE}


class DatasetError(ValueError):
    pass


@dataclass
class EvalCase:
    id: str
    prompt: str | None = None
    messages: list[dict[str, Any]] | None = None
    system: str | None = None
    expected: Any = None
    scorer: str = "none"
    choices: list[str] = field(default_factory=list)
    forbid: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=lambda: ["i", "m"])
    tolerance: float | None = None
    tags: list[str] = field(default_factory=list)
    max_new_tokens: int | None = None
    context: list[str] = field(default_factory=list)
    perplexity_text: str | None = None
    hallucination_check: bool | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> EvalCase:
        if not isinstance(data, dict):
            raise DatasetError(f"case {index + 1}: expected an object")
        prompt = data.get("prompt")
        messages = _case_messages(data.get("messages"), index)
        if not (isinstance(prompt, str) and prompt.strip()) and not messages:
            raise DatasetError(f"case {index + 1}: needs a non-empty 'prompt' or 'messages'")
        if prompt is not None and not isinstance(prompt, str):
            raise DatasetError(f"case {index + 1}: 'prompt' must be a string")
        scorer = str(data.get("scorer") or ("none" if data.get("expected") is None else "contains"))
        if scorer not in SCORERS:
            raise DatasetError(f"case {index + 1}: unknown scorer '{scorer}' (use one of {', '.join(SCORERS)})")
        if scorer not in ("none",) and data.get("expected") is None:
            raise DatasetError(f"case {index + 1}: scorer '{scorer}' needs 'expected'")
        choices = _case_list(data, "choices", index)
        if scorer == "choice" and not choices:
            raise DatasetError(f"case {index + 1}: scorer 'choice' needs 'choices'")
        if scorer == "regex":
            for pattern in _as_list(data.get("expected")) + _as_list(data.get("forbid")):
                try:
                    re.compile(str(pattern))
                except re.error as exc:
                    raise DatasetError(f"case {index + 1}: invalid regex {pattern!r}: {exc}") from exc
        max_new = data.get("max_new_tokens")
        try:
            max_new_tokens = int(max_new) if max_new is not None else None
        except (TypeError, ValueError, OverflowError) as exc:
            raise DatasetError(f"case {index + 1}: 'max_new_tokens' must be an integer") from exc
        if max_new_tokens is not None and max_new_tokens < 1:
            raise DatasetError(f"case {index + 1}: 'max_new_tokens' must be at least 1")
        tolerance = data.get("tolerance")
        try:
            tolerance = float(tolerance) if tolerance is not None else None
        except (TypeError, ValueError, OverflowError) as exc:
            raise DatasetError(f"case {index + 1}: 'tolerance' must be a number") from exc
        if tolerance is not None and not math.isfinite(tolerance):
            raise DatasetError(f"case {index + 1}: 'tolerance' must be finite")
        context = data.get("context")
        if context is not None and not (isinstance(context, str) or (
                isinstance(context, list) and all(isinstance(item, str) for item in context))):
            raise DatasetError(f"case {index + 1}: 'context' must be a string or a list of strings")
        perplexity_text = data.get("perplexity_text")
        if perplexity_text is not None and not isinstance(perplexity_text, str):
            raise DatasetError(f"case {index + 1}: 'perplexity_text' must be a string")
        hallucination_check = data.get("hallucination_check")
        if hallucination_check is not None and not isinstance(hallucination_check, bool):
            raise DatasetError(f"case {index + 1}: 'hallucination_check' must be true or false")
        flags = _case_list(data, "flags", index, default=["i", "m"])
        tags = _case_list(data, "tags", index)
        if not all(isinstance(item, str) for item in flags):
            raise DatasetError(f"case {index + 1}: every 'flags' entry must be a string")
        if not all(isinstance(item, str) for item in tags):
            raise DatasetError(f"case {index + 1}: every 'tags' entry must be a string")
        return cls(
            id=str(data.get("id") or f"case-{index + 1}"),
            prompt=prompt if isinstance(prompt, str) else None,
            messages=messages,
            system=data.get("system") if isinstance(data.get("system"), str) else None,
            expected=data.get("expected"),
            scorer=scorer,
            choices=[str(c) for c in choices],
            forbid=[str(f) for f in _as_list(data.get("forbid"))],
            flags=list(flags),
            tolerance=tolerance,
            tags=list(tags),
            max_new_tokens=max_new_tokens,
            context=[context] if isinstance(context, str) else list(context or []),
            perplexity_text=perplexity_text or None,
            hallucination_check=hallucination_check,
        )

    def chat_messages(self) -> list[dict[str, Any]]:
        if self.messages:
            return [dict(m) for m in self.messages]
        return [{"role": "user", "content": self.prompt or ""}]

    def display_prompt(self) -> str:
        if self.prompt:
            return self.prompt
        for message in reversed(self.messages or []):
            if message.get("role") == "user":
                return str(message.get("content") or "")
        return ""

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, [], "") or k in ("id", "scorer")}


@dataclass
class EvalDataset:
    name: str
    title: str
    description: str
    category: str
    cases: list[EvalCase]
    source: str  # "builtin:<name>" or a file path
    digest: str

    def meta(self) -> dict[str, Any]:
        return {"name": self.name, "title": self.title, "description": self.description, "category": self.category,
                "source": self.source, "digest": self.digest, "cases": len(self.cases)}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def parse_dataset(text: str, *, source: str, default_name: str = "dataset") -> EvalDataset:
    meta: dict[str, Any] = {}
    cases: list[EvalCase] = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise DatasetError(f"line {number}: not valid JSON ({exc.msg})") from exc
        if isinstance(obj, dict) and "_dataset" in obj:
            if not isinstance(obj["_dataset"], dict):
                raise DatasetError(f"line {number}: '_dataset' must be an object")
            meta = obj["_dataset"]
            continue
        try:
            cases.append(EvalCase.from_dict(obj, len(cases)))
        except DatasetError as exc:
            raise DatasetError(f"line {number}: {exc}") from exc
        if len(cases) > MAX_CASES:
            raise DatasetError(f"more than {MAX_CASES} cases; split the dataset")
    if not cases:
        raise DatasetError("the dataset has no cases")
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        duplicate = next(i for i in ids if ids.count(i) > 1)
        raise DatasetError(f"duplicate case id '{duplicate}'")
    digest = hashlib.sha256(json.dumps([c.to_dict() for c in cases], sort_keys=True).encode()).hexdigest()
    name = str(meta.get("name") or default_name)
    return EvalDataset(name=name, title=str(meta.get("title") or name), description=str(meta.get("description") or ""),
                       category=str(meta.get("category") or "custom"), cases=cases, source=source, digest=digest)


def load_dataset(ref: str | Path) -> EvalDataset:
    """``builtin:<name>`` or a path to a ``.jsonl`` file."""
    text_ref = str(ref)
    if text_ref.startswith("builtin:"):
        name = text_ref.split(":", 1)[1]
        path = BUILTIN_DIR / f"{name}.jsonl"
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or not path.is_file():
            available = ", ".join(d["name"] for d in builtin_catalog())
            raise DatasetError(f"no built-in dataset '{name}' (available: {available})")
        return parse_dataset(path.read_text(encoding="utf-8"), source=text_ref, default_name=name)
    path = Path(text_ref).expanduser()
    if not path.is_file():
        raise DatasetError(f"dataset file not found: {path}")
    if path.stat().st_size > 50 * 1024 * 1024:
        raise DatasetError("dataset file is larger than 50 MB")
    return parse_dataset(path.read_text(encoding="utf-8"), source=str(path), default_name=path.stem)


def builtin_catalog() -> list[dict[str, Any]]:
    """Metadata of the datasets shipped with Noelle (cases are loaded on demand)."""
    items = []
    for path in sorted(BUILTIN_DIR.glob("*.jsonl")):
        try:
            dataset = parse_dataset(path.read_text(encoding="utf-8"), source=f"builtin:{path.stem}",
                                    default_name=path.stem)
        except (OSError, DatasetError):
            continue
        items.append(dataset.meta())
    return items


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


@dataclass
class CaseScore:
    score: float | None  # 0..1, None when the case is not scored
    passed: bool | None
    detail: str


def clean_output(text: str) -> str:
    """Drop reasoning blocks (``<think>…</think>``) that some models emit before the answer."""
    return _THINK.sub("", text or "").strip()


def score_case(case: EvalCase, output: str) -> CaseScore:
    text = clean_output(output)
    scorer = case.scorer
    if scorer == "none":
        return CaseScore(None, None, "not scored (performance only)")
    try:
        if scorer == "exact":
            ok = any(_normalize(text) == _normalize(str(e)) for e in _as_list(case.expected))
            return _binary(ok, "exact match" if ok else f"expected {_show(case.expected)}")
        if scorer in ("contains", "contains_all"):
            wanted = [str(e) for e in _as_list(case.expected)]
            haystack = _squash(text)
            found = [w for w in wanted if _squash(w) in haystack]
            ok = len(found) == len(wanted) if scorer == "contains_all" else bool(found)
            if scorer == "contains_all" and wanted:
                return CaseScore(len(found) / len(wanted), ok, f"found {len(found)}/{len(wanted)}: {_show(found)}")
            return _binary(ok, f"found {_show(found[0])}" if found else f"none of {_show(wanted)}")
        if scorer == "regex":
            flags = 0
            for flag in case.flags:
                flags |= _FLAG_MAP.get(flag, 0)
            patterns = [str(p) for p in _as_list(case.expected)]
            matched = [p for p in patterns if re.search(p, text, flags)]
            forbidden = [p for p in case.forbid if re.search(p, text, flags)]
            ok = len(matched) == len(patterns) and not forbidden
            detail = f"matched {len(matched)}/{len(patterns)} patterns" + (f"; forbidden {forbidden}" if forbidden else "")
            score = (len(matched) / len(patterns) if patterns else 1.0) * (0.0 if forbidden else 1.0)
            return CaseScore(score, ok, detail)
        if scorer == "numeric":
            value = last_number(text)
            if value is None:
                return _binary(False, "no number in the answer")
            expected = float(case.expected)
            tolerance = case.tolerance if case.tolerance is not None else max(1e-6, abs(expected) * 1e-6)
            ok = math.isclose(value, expected, abs_tol=tolerance)
            return _binary(ok, f"answered {value:g}, expected {expected:g}")
        if scorer == "choice":
            picked = first_choice(text, case.choices)
            ok = picked is not None and picked.lower() == str(case.expected).lower()
            return _binary(ok, f"picked {picked!r}, expected {case.expected!r}")
        if scorer == "json":
            return _score_json(text, case.expected)
    except (TypeError, ValueError, re.error) as exc:
        return CaseScore(0.0, False, f"scoring error: {exc}")
    return CaseScore(None, None, f"unknown scorer {scorer}")


def last_number(text: str) -> float | None:
    numbers = _NUMBER.findall(text)
    for raw in reversed(numbers):
        try:
            return float(raw.replace(",", ""))
        except ValueError:
            continue
    return None


def first_choice(text: str, choices: Iterable[str]) -> str | None:
    best: tuple[int, str] | None = None
    for choice in choices:
        match = re.search(rf"(?<![\w-]){re.escape(choice)}(?![\w-])", text, re.IGNORECASE)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), choice)
    return best[1] if best else None


def extract_json(text: str) -> Any:
    """The first JSON value in ``text`` (code fences and leading prose are tolerated)."""
    body = text.strip()
    fence = _FENCE.match(body)
    if fence:
        body = fence.group(1).strip()
    try:
        return json.loads(body)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(body):
        if char in "{[":
            try:
                value, _end = decoder.raw_decode(body, index)
                return value
            except ValueError:
                continue
    raise ValueError("no JSON value found")


_JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict,
               "null": type(None)}


def _json_equal(actual: Any, expected: Any, *, case_insensitive: bool = False) -> bool:
    """JSON-type-aware equality: ``true`` is not ``1``, and lists/objects compare recursively."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(expected, (int, float)) or isinstance(actual, (int, float)):
        return (isinstance(actual, (int, float)) and isinstance(expected, (int, float))
                and actual == expected)
    if isinstance(expected, str) or isinstance(actual, str):
        if not (isinstance(actual, str) and isinstance(expected, str)):
            return False
        return actual.strip().lower() == expected.strip().lower() if case_insensitive else actual == expected
    if isinstance(expected, list) or isinstance(actual, list):
        return (isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected)
                and all(_json_equal(a, e, case_insensitive=case_insensitive) for a, e in zip(actual, expected)))
    if isinstance(expected, dict) or isinstance(actual, dict):
        return (isinstance(actual, dict) and isinstance(expected, dict) and actual.keys() == expected.keys()
                and all(_json_equal(actual[key], expected[key], case_insensitive=case_insensitive)
                        for key in expected))
    return actual is expected


def _score_json(text: str, spec: Any) -> CaseScore:
    try:
        value = extract_json(text)
    except ValueError:
        return CaseScore(0.0, False, "output is not valid JSON")
    if not isinstance(spec, dict):
        ok = _json_equal(value, spec)
        return _binary(ok, "JSON equals the expected value" if ok else "JSON differs from the expected value")
    checks: list[tuple[bool, str]] = [(True, "valid JSON")]
    if "type" in spec:
        checks.append((_is_type(value, spec["type"]), f"type {spec['type']}"))
    if "value" in spec:
        checks.append((_json_equal(value, spec["value"]), "exact value"))
    obj = value if isinstance(value, dict) else {}
    for key in spec.get("required") or []:
        checks.append((key in obj, f"has '{key}'"))
    for key, kind in (spec.get("types") or {}).items():
        checks.append((key in obj and _is_type(obj[key], kind), f"'{key}' is {kind}"))
    for key, expected in (spec.get("equals") or {}).items():
        same = key in obj and _json_equal(obj.get(key), expected, case_insensitive=True)
        checks.append((same, f"'{key}' == {expected!r}"))
    for key, pattern in (spec.get("patterns") or {}).items():
        checks.append((key in obj and isinstance(obj[key], str) and re.search(pattern, obj[key]) is not None,
                       f"'{key}' matches {pattern}"))
    if "items" in spec:
        items = value if isinstance(value, list) else []
        for item in spec["items"]:
            checks.append((any(_json_equal(actual, item, case_insensitive=True) for actual in items),
                           f"contains {item!r}"))
    passed = sum(1 for ok, _ in checks if ok)
    failed = [label for ok, label in checks if not ok]
    return CaseScore(passed / len(checks), not failed, "all checks passed" if not failed else "failed: " + ", ".join(failed))


def _is_type(value: Any, kind: str) -> bool:
    expected = _JSON_TYPES.get(kind)
    if expected is None:
        return False
    if kind in ("integer", "number") and isinstance(value, bool):
        return False
    if kind == "integer" and isinstance(value, float):
        return value.is_integer()
    return isinstance(value, expected)


def _binary(ok: bool, detail: str) -> CaseScore:
    return CaseScore(1.0 if ok else 0.0, ok, detail)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _case_list(data: dict[str, Any], field: str, index: int, *,
               default: list[Any] | None = None) -> list[Any]:
    """A list-valued case field, or a DatasetError naming the case rather than a raw TypeError."""
    value = data.get(field)
    if value is None:
        return list(default or [])
    if not isinstance(value, list):
        raise DatasetError(f"case {index + 1}: '{field}' must be a list")
    return value


def _case_messages(value: Any, index: int) -> list[dict[str, Any]] | None:
    """Validated OpenAI-style messages (role + text content), or None when absent."""
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise DatasetError(f"case {index + 1}: 'messages' must be a non-empty list")
    for position, message in enumerate(value):
        if not isinstance(message, dict) or not isinstance(message.get("role"), str) \
                or not message["role"].strip() or not isinstance(message.get("content"), (str, list)):
            raise DatasetError(f"case {index + 1}: messages[{position}] needs a string 'role' and text content")
    return [dict(message) for message in value]


def _normalize(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text.strip(" \"'`.!?,;:")


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _show(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else repr(value)
    return text if len(text) <= 80 else text[:77] + "…"


# ---------------------------------------------------------------------------
# quality metrics: perplexity reference and the hallucination heuristic
# ---------------------------------------------------------------------------

MAX_UNSUPPORTED_ITEMS = 10  # per case, in results
SUMMARY_HALLUCINATION_CASES = 100  # flagged cases kept in a run summary (it is stored with the experiment)
SUMMARY_HALLUCINATION_ITEMS = 5


def perplexity_reference(case: EvalCase) -> str | None:
    """The text perplexity is measured on: ``perplexity_text``, else the reference answer when it is text.

    Regex patterns and JSON specs are not natural text, so those cases have no reference.
    """
    if case.perplexity_text and case.perplexity_text.strip():
        return case.perplexity_text.strip()
    expected = case.expected
    if case.scorer == "regex" or expected is None or isinstance(expected, dict):
        return None
    if isinstance(expected, bool):
        text = json.dumps(expected)
    elif isinstance(expected, (int, float)):
        text = f"{expected:g}" if isinstance(expected, float) else str(expected)
    elif isinstance(expected, str):
        text = expected
    elif isinstance(expected, list):
        items = [str(item) for item in expected if isinstance(item, (str, int, float)) and str(item).strip()]
        if not items:
            return None
        text = " ".join(items) if case.scorer == "contains_all" else items[0]
    else:
        return None
    return text.strip() or None


_CODE_BLOCK = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HEADING_LINE = re.compile(r"(?m)^[ \t]*#{1,6}[ \t].*$")
_LIST_MARKER = re.compile(r"(?m)^([ \t]*)(?:\d{1,3}[.)]|\(\d{1,3}\))(?=[ \t])")
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5,
    "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
    # Indonesian
    "januari": 1, "februari": 2, "maret": 3, "mei": 5, "juni": 6, "juli": 7, "agustus": 8, "agu": 8,
    "oktober": 10, "okt": 10, "desember": 12, "des": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)?"
_DATE_PATTERNS = (
    re.compile(r"(?<![\w.,/-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\w/-])"),  # 2021-03-12
    re.compile(r"(?<![\w.,/-])(\d{1,2})[/.](\d{1,2})[/.](\d{2,4})(?![\w/])"),  # 12/03/2021, 12.03.2021
    re.compile(rf"(?<![\w])(\d{{1,2}}){_ORD}\s+(?:of\s+)?({_MONTH_ALT})\.?(?:,?\s+(\d{{4}}))?(?![\w])", re.IGNORECASE),
    re.compile(rf"(?<![\w])({_MONTH_ALT})\.?\s+(\d{{1,2}}){_ORD}(?:,?\s+(\d{{4}}))?(?![\w])", re.IGNORECASE),
    re.compile(rf"(?<![\w])({_MONTH_ALT})\.?,?\s+(\d{{4}})(?![\w])", re.IGNORECASE),  # March 2021
)
_NUMBER_CORE = r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12,
           "ribu": 1e3, "rb": 1e3, "juta": 1e6, "jt": 1e6, "miliar": 1e9, "milyar": 1e9, "triliun": 1e12}
_UNITS = ("%", "percent", "per cent", "persen", "km/h", "km", "cm", "mm", "kg", "mg", "lbs", "lb", "oz", "ml", "m",
          "g", "l", "gb", "mb", "kb", "tb", "ghz", "mhz", "hz", "kw", "kwh", "w", "mph", "°c", "°f", "°", "years",
          "year", "months", "month", "weeks", "week", "days", "day", "hours", "hour", "minutes", "minute",
          "seconds", "second", "tahun", "bulan", "minggu", "hari", "jam", "menit", "detik", "people", "orang")
_SCALE_ALT = "|".join(sorted(_SCALES, key=len, reverse=True))
_UNIT_ALT = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
_QUANTITY = re.compile(
    rf"(?<![\w.,-])(?P<prefix>[$€£¥₹]|Rp\.?\s?|USD\s?|IDR\s?|EUR\s?)?(?P<num>{_NUMBER_CORE})"
    rf"(?:\s?(?P<scale>{_SCALE_ALT})(?![\w]))?(?:\s?(?P<unit>{_UNIT_ALT})(?![\w]))?", re.IGNORECASE)
_PLAIN_NUMBER = re.compile(rf"(?<![\w.,/-])({_NUMBER_CORE}){_ORD}(?![\w])")
_ANY_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[^\W\d_][\w'’-]*")
_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "dozen": 12,
    "nol": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6, "tujuh": 7, "delapan": 8,
    "sembilan": 9, "sepuluh": 10, "seratus": 100, "seribu": 1000,
}
# Lower-case words that are capitalised at the start of a sentence (or in titles) without being names.
_ENTITY_STOPWORDS = frozenset("""
a an the this that these those it its he she we they you i me my our your his her their them us
in on at to of for from by with as into onto over under about after before during since until while
and or but nor so yet if then than when where which who whom whose what why how because although though
is are was were be been being am do does did has have had can could will would shall should may might must
yes no not ok okay sure here there hello hi dear thanks thank please note answer question summary
conclusion example step steps first second third next finally also however therefore moreover overall
according today tomorrow yesterday all any some each every both either neither one two three
di ke dari yang ini itu dan atau untuk dengan pada dalam ya tidak jawaban adalah ialah bahwa juga
""".split())
_ENTITY_CONNECTORS = frozenset({"of", "the", "de", "del", "della", "der", "den", "van", "von", "da", "di", "du",
                                "la", "le", "bin", "binti", "al", "el", "and", "&", "y"})


def hallucination_sources(case: EvalCase, system_prompt: str | None = None) -> list[str]:
    """Everything an answer may legitimately draw on: the input, the context and the reference."""
    texts: list[str] = [t for t in (case.system, system_prompt) if t]
    if case.messages:
        for message in case.messages:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):  # OpenAI content parts
                texts.extend(str(part.get("text") or "") for part in content if isinstance(part, dict))
    if case.prompt:
        texts.append(case.prompt)
    texts.extend(case.context)
    if case.perplexity_text:
        texts.append(case.perplexity_text)
    if case.expected is not None:
        texts.append(case.expected if isinstance(case.expected, str)
                     else json.dumps(case.expected, ensure_ascii=False, default=str))
    texts.extend(case.choices)
    return texts


def should_check_hallucination(case: EvalCase) -> bool:
    """Explicit ``hallucination_check`` wins; otherwise a case needs grounding beyond a pattern.

    Regex-scored cases (format and code checks) and unscored cases without a context
    have nothing an answer could be checked against, so they are skipped by default.
    """
    if case.hallucination_check is not None:
        return case.hallucination_check
    if case.context or case.perplexity_text:
        return True
    return case.scorer not in ("regex", "none") and case.expected is not None


def check_hallucination(case: EvalCase, output: str, *, system_prompt: str | None = None) -> dict[str, Any] | None:
    """Heuristic hallucination check of one answer, or None when the case is not checked.

    Numbers (``1,234`` and ``1234`` are the same number; ``1.5`` may be written ``1,5``),
    dates, quantities and capitalised multi-word names in the answer must each appear
    in the case's input, context or reference. Code blocks, URLs, Markdown headings and
    list markers are ignored. Returns ``{"checked", "flagged", "claims", "unsupported"}``
    where ``unsupported`` lists ``{"kind", "text"}`` items (number, date, quantity, entity).
    """
    if not should_check_hallucination(case):
        return None
    support = _Support(hallucination_sources(case, system_prompt))
    claims = extract_claims(output)
    unsupported: list[dict[str, str]] = []
    seen: set[str] = set()
    for claim in claims:
        if support.covers(claim):
            continue
        key = f"{claim['kind']}:{claim['text'].casefold()}"
        if key in seen:
            continue
        seen.add(key)
        unsupported.append({"kind": claim["kind"], "text": claim["text"][:80]})
    return {"checked": True, "flagged": bool(unsupported), "claims": len(claims),
            "unsupported": unsupported[:MAX_UNSUPPORTED_ITEMS]}


def extract_claims(output: str) -> list[dict[str, Any]]:
    """Checkable specifics in an answer: dates, quantities, numbers and capitalised multi-word names."""
    text = clean_output(output)
    text = _CODE_BLOCK.sub(" ", text)
    text = _INLINE_CODE.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _HEADING_LINE.sub(" ", text)
    text = _LIST_MARKER.sub(lambda m: m.group(1) + " ", text)
    claims: list[dict[str, Any]] = []
    masked = list(text)

    def mask(start: int, end: int) -> None:
        masked[start:end] = " " * (end - start)

    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer("".join(masked)):
            parts = _date_parts(pattern, match)
            if parts is None:
                continue
            claims.append({"kind": "date", "text": match.group(0), **parts})
            mask(match.start(), match.end())
    for match in _QUANTITY.finditer("".join(masked)):
        if not (match.group("prefix") or match.group("scale") or match.group("unit")):
            continue
        values = _number_values(match.group("num"))
        scale = _SCALES.get((match.group("scale") or "").lower())
        if scale:
            values |= {_canon(v * scale) for v in values}
        claims.append({"kind": "quantity", "text": match.group(0).strip(), "values": values})
        mask(match.start(), match.end())
    for match in _PLAIN_NUMBER.finditer("".join(masked)):
        claims.append({"kind": "number", "text": match.group(1), "values": _number_values(match.group(1))})
        mask(match.start(), match.end())
    for entity in _entities("".join(masked)):
        claims.append({"kind": "entity", "text": entity, "tokens": _content_tokens(entity)})
    return claims


class _Support:
    """Numbers, months, words and the literal text of the source texts of one case.

    Deliberately lenient: every digit run in a source counts, so an answer is only
    flagged for specifics that appear nowhere in what the model was given.
    """

    def __init__(self, texts: Iterable[str]) -> None:
        self.numbers: set[float] = set()
        self.months: set[int] = set()
        self.words: set[str] = set()
        chunks: list[str] = []
        for text in texts:
            chunks.append(_squash(text))
            for raw in _ANY_NUMBER.findall(text):
                self.numbers |= _number_values(raw)
            self.numbers |= {_canon(int(raw)) for raw in re.findall(r"\d+", text)}
            for match in _QUANTITY.finditer(text):
                scale = _SCALES.get((match.group("scale") or "").lower())
                if scale:
                    self.numbers |= {_canon(v * scale) for v in _number_values(match.group("num"))}
            for pattern in _DATE_PATTERNS:
                for match in pattern.finditer(text):
                    parts = _date_parts(pattern, match)
                    if not parts:
                        continue
                    self.months.add(int(parts["month"] or 0))
                    self.numbers |= {_canon(parts[key]) for key in ("year", "day") if parts[key] is not None}
            for word in _WORD.findall(text):
                token = _fold(word)
                self.words.add(token)
                if token in _MONTHS:
                    self.months.add(_MONTHS[token])
                if token in _NUMBER_WORDS:
                    self.numbers.add(_canon(_NUMBER_WORDS[token]))
        self.text = "\n".join(chunks)

    def covers(self, claim: dict[str, Any]) -> bool:
        kind = claim["kind"]
        if kind in ("number", "quantity"):
            return bool(claim["values"] & self.numbers)
        if _squash(claim["text"]) in self.text:  # dates and names quoted verbatim
            return True
        if kind == "date":
            for part in ("year", "day"):
                if claim.get(part) is not None and _canon(claim[part]) not in self.numbers:
                    return False
            month = claim.get("month")
            return month is None or month in self.months or _canon(month) in self.numbers
        return all(token in self.words for token in claim["tokens"])


def _date_parts(pattern: re.Pattern[str], match: re.Match[str]) -> dict[str, int | None] | None:
    """``{"year", "month", "day"}`` of a date match, or None when it is not a plausible date.

    Month names must be capitalised: in running text "may 2020" is a verb more often than a date.
    """
    groups = match.groups()
    index = _DATE_PATTERNS.index(pattern)
    month_text: str | None = None
    try:
        if index == 0:
            year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
        elif index == 1:  # day/month order is ambiguous; both numbers must be supported anyway
            first, second, year = int(groups[0]), int(groups[1]), int(groups[2])
            if year < 100:
                year += 2000 if year < 50 else 1900
            day, month = (first, second) if second <= 12 else (second, first)
        elif index == 2:
            day, month_text = int(groups[0]), groups[1]
            year = int(groups[2]) if groups[2] else None
            month = _month(month_text)
        elif index == 3:
            month_text, day = groups[0], int(groups[1])
            year = int(groups[2]) if groups[2] else None
            month = _month(month_text)
        else:
            month_text, day, year = groups[0], None, int(groups[1])
            month = _month(month_text)
    except (TypeError, ValueError):
        return None
    if month_text is not None and not month_text[:1].isupper():
        return None
    if month is None or not 1 <= month <= 12 or (day is not None and not 1 <= day <= 31):
        return None
    return {"year": year, "month": month, "day": day}


def _month(text: str | None) -> int | None:
    return _MONTHS.get((text or "").lower().rstrip("."))


def _number_values(raw: str) -> set[float]:
    """Every reading of a written number (thousands separators and decimal commas are locale-dependent)."""
    values: set[float] = set()
    text = raw.strip()
    try:
        if "," in text and "." in text:
            if text.rfind(",") > text.rfind("."):  # 1.234,56
                values.add(float(text.replace(".", "").replace(",", ".")))
            else:  # 1,234.56
                values.add(float(text.replace(",", "")))
        elif "," in text or "." in text:
            separator = "," if "," in text else "."
            parts = text.split(separator)
            if len(parts) > 2:
                if all(len(part) == 3 for part in parts[1:]):
                    values.add(float("".join(parts)))
            else:
                head, tail = parts
                if len(tail) == 3 and head:
                    values.add(float(head + tail))  # 1,234 = 1234 (or 1.234 = 1234 in id/de/fr)
                values.add(float(f"{head or '0'}.{tail}"))  # 1,5 = 1.5
        else:
            values.add(float(text))
    except ValueError:
        return set()
    return {_canon(v) for v in values}


def _canon(value: float) -> float:
    return round(abs(float(value)), 6)


def _fold(word: str) -> str:
    """Case- and accent-insensitive form of a word, without a possessive ``'s``."""
    word = re.sub(r"['’]s$", "", word)
    decomposed = unicodedata.normalize("NFKD", word.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).strip("'’-")


def _content_tokens(entity: str) -> list[str]:
    tokens = [_fold(word) for word in _WORD.findall(entity)]
    return [t for t in tokens if t and t not in _ENTITY_STOPWORDS and t not in _ENTITY_CONNECTORS]


def _entities(text: str) -> list[str]:
    """Capitalised multi-word spans ("New York City", "Bank of Indonesia"), sentence-start words removed."""
    found: list[str] = []
    words = list(_WORD.finditer(text))
    run: list[re.Match[str]] = []

    def weak(match: re.Match[str]) -> bool:
        token = match.group(0)
        folded = _fold(token)
        return folded in _ENTITY_CONNECTORS or folded in _ENTITY_STOPWORDS or not token[:1].isupper()

    def flush() -> None:
        while run and weak(run[0]):
            run.pop(0)
        while run and weak(run[-1]):
            run.pop()
        names = [m for m in run if m.group(0)[:1].isupper() and _fold(m.group(0)) not in _ENTITY_STOPWORDS]
        if len(names) >= 2:
            found.append(text[run[0].start():run[-1].end()])
        run.clear()

    for word in words:
        token = word.group(0)
        if run:
            gap = text[run[-1].end():word.start()]
            if gap.strip() or "\n" in gap:  # punctuation or a line break ends the span
                flush()
        capitalised = token[:1].isupper()
        if capitalised or (run and token.lower() in _ENTITY_CONNECTORS):
            run.append(word)
        else:
            flush()
    flush()
    return found


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------


def summarize(results: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case results of one model."""
    rows = list(results)
    scored = [r for r in rows if r.get("score") is not None and not r.get("error")]
    ttft = [float(r["ttft_ms"]) for r in rows if r.get("ttft_ms") is not None and not r.get("error")]
    tps = [float(r["tokens_per_second"]) for r in rows if r.get("tokens_per_second") and not r.get("error")]
    latency = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None and not r.get("error")]
    tokens = [int(r.get("completion_tokens") or 0) for r in rows if not r.get("error")]
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for row in scored:
        for tag in row.get("tags") or []:
            by_tag.setdefault(tag, []).append(row)
    perplexities = [float(r["perplexity"]) for r in rows
                    if isinstance(r.get("perplexity"), (int, float)) and not isinstance(r.get("perplexity"), bool)
                    and math.isfinite(float(r["perplexity"])) and not r.get("error")]
    checked = [r for r in rows if isinstance(r.get("hallucination"), dict) and r["hallucination"].get("checked")
               and not r.get("error")]
    flagged = [r for r in checked if r["hallucination"].get("flagged")]
    return {
        "cases": len(rows),
        "scored": len(scored),
        "passed": sum(1 for r in scored if r.get("passed")),
        "accuracy": (sum(1 for r in scored if r.get("passed")) / len(scored)) if scored else None,
        "mean_score": statistics.fmean(float(r["score"]) for r in scored) if scored else None,
        "errors": sum(1 for r in rows if r.get("error")),
        "ttft_ms_p50": _percentile(ttft, 50),
        "ttft_ms_p95": _percentile(ttft, 95),
        "tokens_per_second": statistics.median(tps) if tps else None,
        "latency_ms_p50": _percentile(latency, 50),
        "completion_tokens": sum(tokens),
        "by_tag": {tag: sum(1 for r in items if r.get("passed")) / len(items) for tag, items in sorted(by_tag.items())},
        # mean perplexity over the cases it was measured on (None: not measured, e.g. llama.cpp or MLX)
        "perplexity": statistics.fmean(perplexities) if perplexities else None,
        "perplexity_cases": len(perplexities),
        # heuristic: share of checked cases with unsupported numbers, dates, quantities or names
        "hallucination_rate": len(flagged) / len(checked) if checked else None,
        "hallucination_checked": len(checked),
        "hallucination_flagged": len(flagged),
        # kept in the summary because the stored per-case rows have no column for them
        "hallucination_cases": {
            str(r.get("case_id")): [dict(item) for item in (r["hallucination"].get("unsupported") or [])
                                    [:SUMMARY_HALLUCINATION_ITEMS]]
            for r in flagged[:SUMMARY_HALLUCINATION_CASES]},
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


# ---------------------------------------------------------------------------
# thresholds (CI mode)
# ---------------------------------------------------------------------------

_THRESHOLD = re.compile(r"^\s*([a-z_0-9]+)\s*(>=|<=|>|<|==)\s*(-?[\d.]+)\s*$")
METRIC_ALIASES = {"accuracy": "accuracy", "acc": "accuracy", "score": "mean_score", "mean_score": "mean_score",
                  "tok_s": "tokens_per_second", "tokens_per_second": "tokens_per_second", "tps": "tokens_per_second",
                  "ttft_ms": "ttft_ms_p50", "ttft": "ttft_ms_p50", "ttft_ms_p50": "ttft_ms_p50",
                  "ttft_ms_p95": "ttft_ms_p95", "latency_ms": "latency_ms_p50", "errors": "errors",
                  "perplexity": "perplexity", "ppl": "perplexity",
                  "hallucination_rate": "hallucination_rate", "hallucination": "hallucination_rate",
                  "halluc": "hallucination_rate"}


@dataclass(frozen=True)
class Threshold:
    metric: str
    op: str
    value: float

    def check(self, summary: dict[str, Any]) -> tuple[bool, str]:
        actual = summary.get(self.metric)
        if actual is None:
            return False, f"{self.metric} was not measured"
        ok = {">=": actual >= self.value, "<=": actual <= self.value, ">": actual > self.value,
              "<": actual < self.value, "==": actual == self.value}[self.op]
        return ok, f"{self.metric} = {actual:.4g} (needs {self.op} {self.value:g})"


def parse_threshold(text: str) -> Threshold:
    """``accuracy>=0.8``, ``tok_s>=20``, ``ttft_ms<=1000``, ``perplexity<=20``, ``hallucination_rate<=0.1`` …"""
    match = _THRESHOLD.match(text)
    if not match:
        raise DatasetError(f"invalid threshold {text!r}; use e.g. accuracy>=0.8 or ttft_ms<=1000")
    name, op, value = match.groups()
    metric = METRIC_ALIASES.get(name)
    if metric is None:
        raise DatasetError(f"unknown metric '{name}' (use: {', '.join(sorted(METRIC_ALIASES))})")
    return Threshold(metric, op, float(value))


def check_thresholds(summary: dict[str, Any], thresholds: Iterable[Threshold]) -> list[str]:
    """Human-readable failures (empty when every threshold holds)."""
    failures = []
    for threshold in thresholds:
        ok, message = threshold.check(summary)
        if not ok:
            failures.append(message)
    return failures


# ---------------------------------------------------------------------------
# report section for the quality metrics
# ---------------------------------------------------------------------------

QUALITY_HEADING = "## Quality metrics"
HALLUCINATION_NOTE = ("Hallucination rate is a heuristic: the share of checked cases whose answer contains numbers, "
                      "dates, quantities or capitalised multi-word names that appear nowhere in the case's input, "
                      "context or reference. It flags unsupported specifics; it does not judge paraphrases.")
PERPLEXITY_NOTE = ("Perplexity is measured on each case's reference text (or its perplexity_text) with transformers "
                   "models; llama.cpp and MLX runs are not measured.")


def format_perplexity(value: float | None) -> str:
    if value is None:
        return "not measured"
    return f"{value:.1f}" if value >= 100 else f"{value:.2f}"


def format_rate(value: float | None) -> str:
    return "not measured" if value is None else f"{value * 100:.1f}%"


def quality_markdown(experiment: dict[str, Any], *, max_rows: int = 200) -> str:
    """Markdown section with perplexity and the (heuristic) hallucination rate of every run in an experiment."""

    def cell(value: Any) -> str:
        return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")

    lines = [QUALITY_HEADING, "", PERPLEXITY_NOTE, HALLUCINATION_NOTE, "",
             "| Model | Perplexity | Hallucination rate (heuristic) | Flagged / checked |",
             "|---|---:|---:|---:|"]
    flagged_rows: list[str] = []
    for run in experiment.get("runs") or []:
        summary = run.get("summary") or {}
        name = cell(run.get("api_name") or run.get("model_id"))
        checked = summary.get("hallucination_checked")
        lines.append(f"| {name} | {format_perplexity(summary.get('perplexity'))} | "
                     f"{format_rate(summary.get('hallucination_rate'))} | "
                     f"{summary.get('hallucination_flagged') or 0} / {checked or 0} |")
        details = summary.get("hallucination_cases") or {}
        if not details:  # live results carry the per-case rows instead
            details = {str(case.get("case_id")): (case.get("hallucination") or {}).get("unsupported") or []
                       for case in run.get("cases") or []
                       if isinstance(case.get("hallucination"), dict) and case["hallucination"].get("flagged")}
        for case_id, items in details.items():
            listed = ", ".join(f"{cell(item.get('text'))} ({item.get('kind')})" for item in items
                               if isinstance(item, dict))
            flagged_rows.append(f"| {name} | {cell(case_id)} | {listed} |")
    if flagged_rows:
        lines += ["", "### Unsupported claims (heuristic)", "", "| Model | Case | Unsupported |", "|---|---|---|"]
        lines += flagged_rows[:max_rows]
        if len(flagged_rows) > max_rows:
            lines.append(f"| … | {len(flagged_rows) - max_rows} more | |")
    return "\n".join(lines) + "\n"
