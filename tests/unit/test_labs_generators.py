"""PRD §8.1 generators (LLM numeric/entity precision, adversarial RAG, STT) and the shared scoring rules."""

from __future__ import annotations

import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import pytest

from noelle.evaluation import scoring
from noelle.evaluation.generators.llm_generator import MONTHS, WEEKDAYS, generate_llm_suite
from noelle.evaluation.generators.rag_generator import generate_rag_suite
from noelle.evaluation.generators.stt_generator import STT_CATEGORIES, generate_stt_suite


def test_numeric_rule_accepts_every_locale_reading() -> None:
    assert scoring.score_output("50000", "50.000", "numeric").passed
    assert scoring.score_output("1234", "1.234", "numeric").passed
    assert not scoring.score_output("49", "50.000", "numeric").passed


def test_json_fields_requires_present_keys_and_a_positive_score() -> None:
    assert scoring.score_output("{}", {"a": None}, {"type": "json_fields"}).passed is False
    empty = scoring.score_output("{}", {}, {"type": "json_fields"})
    assert empty.passed is True and empty.score == 1.0
    partial = scoring.score_output('{"a": 1}', {"a": 1, "b": 2}, {"type": "json_fields"})
    assert partial.passed is False and partial.score == 0.5


# ----------------------------------------------------------------- LLM suite
def test_llm_suite_is_deterministic_and_cycles_categories() -> None:
    first = [c.to_dict() for c in generate_llm_suite(count=9, seed=42)]
    again = [c.to_dict() for c in generate_llm_suite(count=9, seed=42)]
    other = [c.to_dict() for c in generate_llm_suite(count=9, seed=43)]
    assert first == again and first != other
    assert [c["category"] for c in first[:3]] == ["arithmetic", "tabular", "date_format"]
    assert all(c["id"].startswith("llm-") and c["text"] and c["expected"] for c in first)
    with pytest.raises(ValueError):
        generate_llm_suite(["poetry"])


@pytest.mark.parametrize("language", ["en", "id"])
def test_every_llm_case_scores_its_own_answer_and_rejects_wrong_ones(language: str) -> None:
    for case in generate_llm_suite(count=60, seed=7, language=language):
        assert scoring.score_output(case.expected, case.expected, case.scoring).passed, case.id
        rule = case.scoring["type"]
        if rule == "numeric":
            wrong = str(Decimal(case.expected) + Decimal(7))
            assert scoring.score_output(wrong, case.expected, case.scoring).passed is False, case.id
        elif rule == "date":
            wrong = case.expected.replace("-", "/") if "-" in case.expected else case.expected.replace("/", "-")
            assert scoring.score_output(wrong, case.expected, case.scoring).passed is False


def test_llm_answers_are_correct() -> None:
    cases = generate_llm_suite(["arithmetic", "date_format"], count=200, seed=3, language="en")
    checked = set()
    for case in cases:
        variant = case.metadata.get("variant")
        if variant == "invoice":
            quantity, price, tax = re.search(r"contains (\d+) items at \$([\d,.]+) each\. Sales tax is (\d+)%",
                                             case.prompt).groups()
            total = (Decimal(price.replace(",", "")) * int(quantity) * (Decimal(100 + int(tax)) / 100))
            assert case.expected == f"{total.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"
        elif variant == "inventory":
            numbers = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", case.prompt)]
            start, shipped, received, damaged = numbers[:4]
            assert int(case.expected) == start - shipped + received - damaged
        elif variant == "to_iso":
            day, month, year = re.search(r"'(\d+) (\w+) (\d{4})'", case.prompt).groups()
            assert case.expected == date(int(year), MONTHS["en"].index(month) + 1, int(day)).isoformat()
        elif variant == "weekday":
            day, month, year = re.search(r"does (\d+) (\w+) (\d{4}) fall", case.prompt).groups()
            weekday = date(int(year), MONTHS["en"].index(month) + 1, int(day)).weekday()
            assert case.expected == WEEKDAYS["en"][weekday]
        else:
            continue
        checked.add(variant)
    assert {"invoice", "inventory", "to_iso", "weekday"} <= checked


def test_tabular_cases_have_unique_answers() -> None:
    for case in generate_llm_suite(["tabular"], count=40, seed=5):
        assert case.prompt.count("|") > 10
        if case.metadata["question"] == "argmax":
            rows = re.findall(r"\| ([A-Z][a-z]+ [A-Z][a-z]+) \| \w+ \| ([\d,]+) \|", case.prompt)
            units = {name: int(n.replace(",", "")) for name, n in rows}
            best = max(units.values())
            assert [n for n, u in units.items() if u == best] == [case.expected]


# ----------------------------------------------------------------- RAG suite
def test_rag_cases_are_adversarial_and_scored() -> None:
    cases = generate_rag_suite(count=8, seed=11)
    assert [c.category for c in cases[:4]] == ["distracting", "conflicting", "adjacent", "mixed"]
    assert [c.to_dict() for c in generate_rag_suite(count=8, seed=11)] == [c.to_dict() for c in cases]
    for case in cases:
        roles = [p.role for p in case.passages]
        assert roles.count("gold") == 1
        gold = next(p for p in case.passages if p.role == "gold")
        assert scoring.mentions(gold.text, case.expected)
        assert scoring.score_output(f"The answer is {case.expected}.", case.expected, case.scoring).passed
        for passage in case.passages:
            if passage.role in ("conflicting", "adjacent"):
                wrong = next(v for v in case.scoring["forbidden"] if scoring.mentions(passage.text, v))
                assert scoring.score_output(f"It is {wrong}.", case.expected, case.scoring).passed is False
                both = f"{case.expected} (some say {wrong})"
                assert scoring.score_output(both, case.expected, case.scoring).passed is False
        if case.category == "conflicting":
            assert "conflicting" in roles
        if case.category == "adjacent":
            assert "adjacent" in roles and case.metadata["adjacent_entity"] != case.metadata["entity"]
        row = case.to_dict(inline_context=True)
        assert all(p.text in row["text"] for p in case.passages) and row["documents"] == case.documents


def test_rag_indonesian_and_unknown_category() -> None:
    case = generate_rag_suite(["mixed"], count=1, seed=2, language="id")[0]
    assert case.language == "id" and "?" in case.question
    assert {p.role for p in case.passages} == {"gold", "distracting", "conflicting", "adjacent"}
    with pytest.raises(ValueError):
        generate_rag_suite(["sarcasm"])


# ----------------------------------------------------------------- STT suite
def test_stt_suite_categories_and_rows() -> None:
    cases = generate_stt_suite(count=7, seed=1)
    assert len(cases) == 7 and {c.category for c in cases} <= set(STT_CATEGORIES)
    assert [c.reference for c in generate_stt_suite(count=7, seed=1)] == [c.reference for c in cases]
    row = cases[0].to_dict()
    assert row["text"] == row["reference"] and row["audio_path"] is None
    assert {c.category for c in generate_stt_suite(["numbers"], count=3)} == {"numbers"}


# ------------------------------------------------------------------- scoring
def test_scoring_rules() -> None:
    assert scoring.score_output("Answer: 1,381 boxes", "1381", "numeric").passed
    assert scoring.score_output("Totalnya Rp17.845.230,50", 17845230.5, {"type": "numeric", "tolerance": 0.01}).passed
    assert scoring.score_output("12 + 30 = 41", "42", "numeric").passed is False
    assert scoring.score_output("the answer is 42 not 7", "7", {"type": "numeric", "match": "last"}).passed
    assert scoring.score_output("Jakarta.", "jakarta", "exact").passed
    assert scoring.score_output("Kota Jakarta", "jakarta", "exact").passed is False
    assert scoring.score_output("It is 2026-03-14.", "2026-03-14", {"type": "date"}).passed
    assert scoring.score_output("It is 14/03/2026.", "2026-03-14", {"type": "date"}).passed is False
    assert scoring.score_output("bandung or surabaya", ["Medan", "Surabaya"], None).passed
    assert scoring.score_output("Order #A-17", r"#A-\d+", "regex").passed
    assert scoring.score_output('{"total": "Rp 50.000", "vendor": "PT A"}', {"total": 50000, "vendor": "pt a"},
                                None).passed
    assert scoring.score_output("anything", None).passed is None
    with pytest.raises(ValueError):
        scoring.score_output("x", "y", "vibes")


def test_json_extraction_and_mentions() -> None:
    text = 'Sure! ```json\n{"a": {"b": "x}y"}, "c": [1, 2]}\n``` hope it helps'
    assert scoring.extract_json_object(text) == {"a": {"b": "x}y"}, "c": [1, 2]}
    assert scoring.extract_json_object("prefix {not json} then {\"ok\": true}") == {"ok": True}
    assert scoring.extract_json_object("no object here") is None
    assert scoring.mentions("headcount is 1,239", "1239") and not scoring.mentions("headcount is 1,239", "239")
    assert scoring.mentions("Based in Graz.", "graz") and not scoring.mentions("Grazia", "Graz")
