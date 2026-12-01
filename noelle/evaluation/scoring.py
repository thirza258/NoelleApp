"""Answer scoring rules shared by the test generators, batch workflow replay and the labs.

A rule is a name or a mapping with a ``type`` and options::

    "contains"                                   expected text appears in the output (default)
    "exact"                                      whole output equals the expected text
    {"type": "numeric", "tolerance": 0.01}       a number in the output equals the expected number
    {"type": "date"}                             the expected date string appears verbatim (strict format)
    {"type": "regex"}                            ``expected`` is a regular expression
    {"type": "any_of"}                           ``expected`` is a list; any one may appear
    {"type": "json_fields"}                      ``expected`` is an object; compared field by field
    {"type": "contains", "forbidden": ["1987"]}  ...and none of the forbidden strings may appear

Text comparisons ignore case, surrounding punctuation and repeated whitespace. Pure Python.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

RULES = ("contains", "exact", "numeric", "date", "regex", "any_of", "json_fields")


@dataclass(frozen=True)
class ScoreResult:
    passed: bool | None  # None: nothing to score (no expected answer, binary output)
    score: float
    rule: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "score": round(self.score, 4), "rule": self.rule, "detail": self.detail}


NOT_SCORED = ScoreResult(None, 0.0, "", "")


def normalize_text(text: Any) -> str:
    value = str(text).casefold()
    value = re.sub(r"\s+", " ", value)
    return value.strip().strip(".,;:!?\"'`()[]{}").strip()


_NUMBER = re.compile("[-+\u2212]?\\d[\\d.,\u00a0']*\\d|[-+\u2212]?\\d")


def _interpretations(token: str) -> list[float]:
    """Both readings of a localized number: ``1.234,5`` (id/eu) and ``1,234.5`` (en)."""
    raw = token.replace("\u00a0", "").replace("'", "").replace("\u2212", "-")
    candidates: list[str] = []
    if "," in raw and "." in raw:
        if raw.rfind(",") > raw.rfind("."):
            candidates.append(raw.replace(".", "").replace(",", "."))
        else:
            candidates.append(raw.replace(",", ""))
    elif "," in raw:
        candidates.append(raw.replace(",", ""))   # thousands separator
        candidates.append(raw.replace(",", "."))  # decimal comma
    elif raw.count(".") > 1:
        candidates.append(raw.replace(".", ""))
    else:
        candidates.append(raw)
        if "." in raw and len(raw.split(".")[-1]) == 3:
            candidates.append(raw.replace(".", ""))  # "17.845" may be seventeen thousand...
    values = []
    for text in candidates:
        try:
            value = float(Decimal(text))
        except (InvalidOperation, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def extract_numbers(text: Any) -> list[list[float]]:
    """Each number token in ``text`` with its possible values (see :func:`_interpretations`)."""
    return [vals for vals in (_interpretations(m.group(0)) for m in _NUMBER.finditer(str(text))) if vals]


def parse_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    found = extract_numbers(value)
    return found[0][0] if len(found) == 1 else None


def number_candidates(value: Any) -> list[float]:
    """Every reading of a single number (``"50.000"`` is 50000 in id/eu and 50.0 in en); empty if not one number."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    found = extract_numbers(value)
    return found[0] if len(found) == 1 else []


def numbers_close(a: float, b: float, tolerance: float = 1e-6, relative: float = 1e-9) -> bool:
    return abs(a - b) <= max(tolerance, relative * max(abs(a), abs(b)))


def extract_json_object(text: Any) -> dict[str, Any] | None:
    """The first JSON object in a model reply (code fences and surrounding prose are ignored)."""
    if isinstance(text, dict):
        return text
    body = str(text or "")
    fenced = re.search(r"```(?:json)?\s*(.*?)```", body, re.DOTALL | re.IGNORECASE)
    if fenced:
        body = fenced.group(1)
    start = body.find("{")
    while start >= 0:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(body)):
            char = body[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(body[start:index + 1])
                    except ValueError:
                        break
                    return value if isinstance(value, dict) else None
        start = body.find("{", start + 1)
    return None


def _rule_spec(rule: Any, expected: Any) -> tuple[str, Mapping[str, Any]]:
    if isinstance(rule, Mapping):
        name = str(rule.get("type") or "").strip().lower()
        options: Mapping[str, Any] = rule
    else:
        name = str(rule or "").strip().lower()
        options = {}
    if not name or name == "auto":
        if isinstance(expected, Mapping):
            name = "json_fields"
        elif isinstance(expected, (list, tuple)):
            name = "any_of"
        elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
            name = "numeric"
        else:
            name = "contains"
    if name not in RULES:
        raise ValueError(f"unknown scoring rule '{name}' (use: {', '.join(RULES)})")
    return name, options


def score_output(output: Any, expected: Any, rule: Any = None) -> ScoreResult:
    """Score one output against its expected answer (see the module docstring for rules)."""
    if expected is None or isinstance(output, (bytes, bytearray)):
        return NOT_SCORED
    name, options = _rule_spec(rule, expected)
    text = "" if output is None else str(output)
    result = _apply(name, text, expected, options)
    forbidden = [f for f in (options.get("forbidden") or []) if str(f).strip()]
    if result.passed and forbidden:
        hits = [str(f) for f in forbidden if mentions(text, f)]
        if hits:
            return ScoreResult(False, 0.0, name, f"contains a distractor answer: {', '.join(hits)}")
    return result


_NUMERIC_TEXT = re.compile(r"[-+]?\d[\d.,]*")


def mentions(text: Any, value: Any) -> bool:
    """Whether ``text`` states ``value``: numbers compared as numbers, words on word boundaries."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) or _NUMERIC_TEXT.fullmatch(str(value).strip()):
        number = parse_number(value)
        if number is not None:
            return any(numbers_close(v, number) for values in extract_numbers(text) for v in values)
    needle = normalize_text(value)
    return bool(needle) and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", normalize_text(text)) is not None


def _apply(name: str, text: str, expected: Any, options: Mapping[str, Any]) -> ScoreResult:
    if name == "exact":
        ok = normalize_text(text) == normalize_text(expected)
        return ScoreResult(ok, 1.0 if ok else 0.0, name)
    if name == "contains":
        needle = normalize_text(expected)
        ok = bool(needle) and needle in normalize_text(text)
        return ScoreResult(ok, 1.0 if ok else 0.0, name)
    if name == "any_of":
        options_list = expected if isinstance(expected, (list, tuple)) else [expected]
        normalized = normalize_text(text)
        ok = any(normalize_text(c) and normalize_text(c) in normalized for c in options_list)
        return ScoreResult(ok, 1.0 if ok else 0.0, name)
    if name == "regex":
        flags = 0 if options.get("case_sensitive") else re.IGNORECASE
        ok = re.search(str(expected), text, flags) is not None
        return ScoreResult(ok, 1.0 if ok else 0.0, name)
    if name == "date":
        ok = str(expected).strip() in text
        return ScoreResult(ok, 1.0 if ok else 0.0, name, "" if ok else f"expected the exact string {expected}")
    if name == "numeric":
        targets = number_candidates(expected)
        if not targets:
            raise ValueError(f"numeric rule needs a number as expected answer, got {expected!r}")
        tolerance = float(options.get("tolerance", 1e-6))
        tokens = extract_numbers(text)
        if options.get("match") == "last":
            tokens = tokens[-1:]
        ok = any(numbers_close(value, target, tolerance) for values in tokens for value in values
                 for target in targets)
        return ScoreResult(ok, 1.0 if ok else 0.0, name, "" if ok else "expected number not found")
    if name == "json_fields":
        if not isinstance(expected, Mapping):
            raise ValueError("json_fields rule needs an object as expected answer")
        parsed = extract_json_object(text)
        if parsed is None:
            return ScoreResult(False, 0.0, name, "no JSON object in the output")
        tolerance = float(options.get("tolerance", 1e-6))
        missing = object()
        matched = sum(1 for key, value in expected.items()
                      if (actual := parsed.get(key, missing)) is not missing
                      and values_match(actual, value, tolerance))
        total = len(expected)
        score = matched / total if total else 1.0
        return ScoreResult(matched == total, score, name, f"{matched}/{total} fields")
    raise ValueError(name)  # pragma: no cover - guarded by _rule_spec


def values_match(actual: Any, expected: Any, tolerance: float = 1e-6) -> bool:
    """Field equality used by ``json_fields`` and the Vision Lab: numbers with tolerance, text normalized."""
    if actual is None:
        return expected is None
    expected_number = parse_number(expected) if isinstance(expected, (int, float)) else None
    if expected_number is not None:
        return any(numbers_close(value, expected_number, tolerance) for value in number_candidates(actual))
    if isinstance(expected, (list, tuple)):
        return isinstance(actual, (list, tuple)) and len(actual) == len(expected) and all(
            values_match(a, e, tolerance) for a, e in zip(actual, expected))
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and all(values_match(actual.get(k), v, tolerance)
                                                   for k, v in expected.items())
    return normalize_text(actual) == normalize_text(expected)
