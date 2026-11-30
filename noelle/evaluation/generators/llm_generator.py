"""Numeric and entity precision test cases for language models (PRD §8.1).

Three families; every case carries an expected answer and a scoring rule understood by
:func:`noelle.evaluation.scoring.score_output`, so a generated file is directly usable as a batch
replay dataset (``noelle eval --workflow wf.yaml --dataset cases.jsonl``):

* ``arithmetic``  multi-step word problems with integer or exact-decimal answers (``numeric`` rule)
* ``tabular``     a Markdown table in the prompt; totals, lookups and arg-max (``numeric``/``exact``)
* ``date_format`` reformat, shift or name dates in a strict target format (``date``/``exact``)

Generation is deterministic for a seed: a private ``random.Random`` instance, integer/``Decimal``
arithmetic and our own month/weekday tables (``strftime`` names depend on the OS locale).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Callable

CATEGORIES = ("arithmetic", "tabular", "date_format")
LANGUAGES = ("en", "id")

MONTHS = {
    "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"],
    "id": ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober",
           "November", "Desember"],
}
WEEKDAYS = {
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "id": ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"],
}
PRODUCTS = ["Aurora Lamp", "Basil Grinder", "Cedar Shelf", "Delta Kettle", "Ember Heater", "Fjord Mug",
            "Garnet Clock", "Harbor Chair"]
REGIONS = {"en": ["North", "South", "East", "West"], "id": ["Utara", "Selatan", "Timur", "Barat"]}


@dataclass
class LLMTestCase:
    id: str
    category: str
    language: str
    difficulty: str
    prompt: str
    expected: str
    scoring: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """A batch-replay row: ``text`` is the prompt sent to the workflow's input node."""
        return {"id": self.id, "category": self.category, "language": self.language,
                "difficulty": self.difficulty, "text": self.prompt, "expected": self.expected,
                "scoring": dict(self.scoring), "metadata": dict(self.metadata)}


def fmt_int(value: int, language: str) -> str:
    text = f"{value:,}"
    return text.replace(",", ".") if language == "id" else text


def fmt_decimal(value: Decimal, language: str, places: int = 2) -> str:
    quantized = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    whole, _, frac = f"{quantized:.{places}f}".partition(".")
    sign = "-" if whole.startswith("-") else ""
    grouped = fmt_int(abs(int(whole)), language)
    sep = "," if language == "id" else "."
    return f"{sign}{grouped}{sep}{frac}" if places else f"{sign}{grouped}"


def _answer_only(language: str) -> str:
    return "Jawab hanya dengan angkanya." if language == "id" else "Reply with the number only."


# ----------------------------------------------------------------- arithmetic
def _arithmetic(rng: random.Random, language: str) -> LLMTestCase:
    variant = rng.choice(("inventory", "invoice", "percent", "average"))
    if variant == "inventory":
        while True:
            start, shipped, received, damaged = (rng.randint(1200, 9800), rng.randint(150, 900),
                                                 rng.randint(100, 800), rng.randint(3, 60))
            answer = start - shipped + received - damaged
            if answer > 0 and answer not in (start, shipped, received, damaged):
                break
        f = lambda n: fmt_int(n, language)  # noqa: E731
        if language == "id":
            prompt = (f"Sebuah gudang memulai minggu dengan {f(start)} kotak. Pada hari Senin gudang mengirim "
                      f"{f(shipped)} kotak, pada hari Rabu menerima {f(received)} kotak, dan pada hari Jumat "
                      f"menghapus {f(damaged)} kotak yang rusak. Berapa kotak yang tersisa? {_answer_only(language)}")
        else:
            prompt = (f"A warehouse starts the week with {f(start)} boxes. It ships {f(shipped)} boxes on Monday, "
                      f"receives {f(received)} on Wednesday and writes off {f(damaged)} damaged boxes on Friday. "
                      f"How many boxes are left? {_answer_only(language)}")
        return LLMTestCase("", "arithmetic", language, "medium", prompt, str(answer),
                           {"type": "numeric", "tolerance": 0}, {"variant": variant, "steps": 3})
    if variant == "invoice":
        quantity = rng.randint(3, 24)
        if language == "id":
            unit = Decimal(rng.randint(25, 950) * 500)  # rupiah, multiples of 500
            tax = 11
            total = (unit * quantity * (Decimal(100 + tax) / 100)).quantize(Decimal(1), rounding=ROUND_HALF_UP)
            prompt = (f"Sebuah toko membeli {quantity} unit barang seharga Rp{fmt_int(int(unit), language)} per unit. "
                      f"Tambahkan PPN {tax}%. Berapa total yang harus dibayar dalam rupiah (bulatkan ke rupiah "
                      f"terdekat)? {_answer_only(language)}")
            return LLMTestCase("", "arithmetic", language, "hard", prompt, str(int(total)),
                               {"type": "numeric", "tolerance": 0.5}, {"variant": variant, "steps": 2})
        unit = Decimal(rng.randint(150, 9999)) / 100
        tax = rng.choice((5, 8, 10, 12))
        total = (unit * quantity * (Decimal(100 + tax) / 100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        prompt = (f"An order contains {quantity} items at ${fmt_decimal(unit, language)} each. Sales tax is {tax}%. "
                  f"What is the total in dollars, rounded to the cent? {_answer_only(language)}")
        return LLMTestCase("", "arithmetic", language, "hard", prompt, f"{total:.2f}",
                           {"type": "numeric", "tolerance": 0.005}, {"variant": variant, "steps": 2})
    if variant == "percent":
        while True:
            before = rng.randint(80, 4000)
            after = before + rng.choice((-1, 1)) * rng.randint(5, before // 2)
            change = (Decimal(after - before) * 100 / Decimal(before)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            if change != 0:
                break
        if language == "id":
            prompt = (f"Penjualan bulan lalu {fmt_int(before, language)} unit dan bulan ini {fmt_int(after, language)} "
                      f"unit. Berapa persen perubahannya (negatif jika turun), dibulatkan ke satu desimal? "
                      f"{_answer_only(language)}")
        else:
            prompt = (f"Sales were {fmt_int(before, language)} units last month and {fmt_int(after, language)} units "
                      f"this month. What is the percentage change (negative for a decrease), rounded to one decimal "
                      f"place? {_answer_only(language)}")
        return LLMTestCase("", "arithmetic", language, "medium", prompt, f"{change:.1f}",
                           {"type": "numeric", "tolerance": 0.05}, {"variant": variant, "steps": 2})
    values = [rng.randint(12, 480) for _ in range(5)]
    mean = (Decimal(sum(values)) / len(values)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    listed = ", ".join(fmt_int(v, language) for v in values)
    if language == "id":
        prompt = (f"Hitung rata-rata dari angka berikut: {listed}. Bulatkan ke dua desimal. "
                  f"{_answer_only(language)}")
    else:
        prompt = f"Compute the mean of these numbers: {listed}. Round to two decimal places. {_answer_only(language)}"
    return LLMTestCase("", "arithmetic", language, "easy", prompt, f"{mean:.2f}",
                       {"type": "numeric", "tolerance": 0.005}, {"variant": "average", "steps": 2})


# -------------------------------------------------------------------- tabular
def _tabular(rng: random.Random, language: str) -> LLMTestCase:
    products = rng.sample(PRODUCTS, k=rng.randint(4, 6))
    regions = REGIONS["id" if language == "id" else "en"]
    rows = []
    for product in products:
        units = rng.randint(40, 1500)
        price = Decimal(rng.randint(199, 8999)) / 100
        rows.append({"product": product, "region": rng.choice(regions), "units": units, "price": price})
    # unique maximum so the arg-max question has exactly one right answer
    rows.sort(key=lambda r: -r["units"])
    if len(rows) > 1 and rows[0]["units"] == rows[1]["units"]:
        rows[0]["units"] += 1
    rng.shuffle(rows)
    header = ("| Produk | Wilayah | Unit | Harga per unit (USD) |" if language == "id"
              else "| Product | Region | Units | Unit price (USD) |")
    lines = [header, "| --- | --- | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['product']} | {r['region']} | {fmt_int(r['units'], language)} | "
                     f"{fmt_decimal(r['price'], language)} |")
    table = "\n".join(lines)
    question = rng.choice(("revenue", "argmax", "region_total"))
    if question == "revenue":
        target = rng.choice(rows)
        revenue = (target["price"] * target["units"]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        ask = (f"Berapa pendapatan (unit × harga per unit) untuk {target['product']}? {_answer_only(language)}"
               if language == "id" else
               f"What is the revenue (units × unit price) of {target['product']}? {_answer_only(language)}")
        expected, rule = f"{revenue:.2f}", {"type": "numeric", "tolerance": 0.005}
    elif question == "argmax":
        best = max(rows, key=lambda r: r["units"])
        ask = ("Produk mana yang terjual paling banyak unit? Jawab hanya dengan nama produknya." if language == "id"
               else "Which product sold the most units? Reply with the product name only.")
        expected, rule = best["product"], {"type": "exact"}
    else:
        region = rng.choice(sorted({r["region"] for r in rows}))
        total = sum(r["units"] for r in rows if r["region"] == region)
        ask = (f"Berapa total unit untuk wilayah {region}? {_answer_only(language)}" if language == "id"
               else f"How many units were sold in total in the {region} region? {_answer_only(language)}")
        expected, rule = str(total), {"type": "numeric", "tolerance": 0}
    intro = "Gunakan tabel berikut." if language == "id" else "Use the following table."
    prompt = f"{intro}\n\n{table}\n\n{ask}"
    return LLMTestCase("", "tabular", language, "medium" if question != "revenue" else "hard", prompt, expected,
                       rule, {"question": question, "rows": len(rows)})


# ---------------------------------------------------------------- date_format
def _random_date(rng: random.Random) -> date:
    start, end = date(2020, 1, 1).toordinal(), date(2030, 12, 31).toordinal()
    return date.fromordinal(rng.randint(start, end))


def _long_date(value: date, language: str) -> str:
    month = MONTHS["id" if language == "id" else "en"][value.month - 1]
    return f"{value.day} {month} {value.year}"


def _date_format(rng: random.Random, language: str) -> LLMTestCase:
    variant = rng.choice(("to_iso", "to_dmy", "shift", "weekday"))
    when = _random_date(rng)
    if variant == "to_iso":
        source = _long_date(when, language)
        prompt = (f"Ubah tanggal '{source}' ke format ISO 8601 (YYYY-MM-DD). Jawab hanya dengan tanggalnya."
                  if language == "id" else
                  f"Convert the date '{source}' to ISO 8601 (YYYY-MM-DD). Reply with the date only.")
        return LLMTestCase("", "date_format", language, "easy", prompt, when.isoformat(), {"type": "date"},
                           {"variant": variant})
    if variant == "to_dmy":
        us = f"{when.month:02d}/{when.day:02d}/{when.year}"
        prompt = (f"Tanggal '{us}' ditulis dalam format Amerika (MM/DD/YYYY). Tulis ulang dalam format DD/MM/YYYY. "
                  "Jawab hanya dengan tanggalnya." if language == "id" else
                  f"The date '{us}' is written in US format (MM/DD/YYYY). Rewrite it as DD/MM/YYYY. "
                  "Reply with the date only.")
        return LLMTestCase("", "date_format", language, "medium", prompt,
                           f"{when.day:02d}/{when.month:02d}/{when.year}", {"type": "date"}, {"variant": variant})
    if variant == "shift":
        days = rng.randint(20, 400)
        target = when + timedelta(days=days)
        prompt = (f"Tanggal berapa {days} hari setelah {when.isoformat()}? Jawab dalam format YYYY-MM-DD saja."
                  if language == "id" else
                  f"What date is {days} days after {when.isoformat()}? Answer in YYYY-MM-DD format only.")
        return LLMTestCase("", "date_format", language, "hard", prompt, target.isoformat(), {"type": "date"},
                           {"variant": variant, "days": days})
    names = WEEKDAYS["id" if language == "id" else "en"]
    prompt = (f"Hari apakah tanggal {_long_date(when, language)}? Jawab hanya dengan nama hari dalam bahasa Indonesia."
              if language == "id" else
              f"On which day of the week does {_long_date(when, language)} fall? Reply with the English weekday name "
              "only.")
    others = [n for n in names if n != names[when.weekday()]]
    return LLMTestCase("", "date_format", language, "hard", prompt, names[when.weekday()],
                       {"type": "contains", "forbidden": others}, {"variant": variant})


_BUILDERS: dict[str, Callable[[random.Random, str], LLMTestCase]] = {
    "arithmetic": _arithmetic,
    "tabular": _tabular,
    "date_format": _date_format,
}


def generate_llm_suite(categories: list[str] | None = None, count: int = 12, seed: int = 0,
                       language: str = "en") -> list[LLMTestCase]:
    """``count`` cases cycling through ``categories`` (default: all), reproducible for ``seed``."""
    selected = list(categories or CATEGORIES)
    unknown = [c for c in selected if c not in _BUILDERS]
    if unknown:
        raise ValueError(f"unknown LLM test categories: {', '.join(unknown)} (use: {', '.join(CATEGORIES)})")
    lang = "id" if str(language).lower().startswith("id") else "en"
    rng = random.Random(seed)
    cases: list[LLMTestCase] = []
    for index in range(max(0, int(count))):
        category = selected[index % len(selected)]
        case = _BUILDERS[category](rng, lang)
        case.id = f"llm-{category}-{index + 1:03d}"
        case.metadata.setdefault("seed", seed)
        cases.append(case)
    return cases
