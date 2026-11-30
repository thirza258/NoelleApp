"""Adversarial context-ingestion cases for RAG pipelines (PRD §8.1).

Each case asks one factual question about a fictional organisation (so a model cannot answer
from pre-training) and ships the passages a retriever might return:

* ``gold``         the authoritative passage that answers the question
* ``distracting``  same entity, same kind of value (another year, another city...) for another fact
* ``conflicting``  a low-authority source contradicting the gold passage
* ``adjacent``     a different entity with a near-identical name and its own value

The scoring rule requires the gold answer and rejects the conflicting/adjacent values, which are
the typical hallucination signatures. Rows are batch-replay ready: ``documents`` fills every RAG
node of the workflow, ``text`` is the question (or question plus inline context).
Deterministic for a seed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

CATEGORIES = ("distracting", "conflicting", "adjacent", "mixed")
ATTRIBUTES = ("founded", "headquarters", "ceo", "employees")

_PREFIX = ["Vel", "Quin", "Bris", "Thal", "Corv", "Ister", "Mar", "Oren", "Sab", "Tor", "Ulva", "Zen"]
_STEM = ["mora", "taro", "vale", "dris", "anto", "elle", "iquo", "unda", "orra", "ivex"]
_KIND = {"en": ["Dynamics", "Labs", "Foods", "Logistics", "Robotics", "Textiles", "Energy", "Analytics"],
         "id": ["Dinamika", "Laboratorium", "Pangan", "Logistik", "Robotika", "Tekstil", "Energi", "Analitika"]}
_CITIES = ["Surabaya", "Bandung", "Medan", "Makassar", "Semarang", "Denpasar", "Lyon", "Porto", "Tampere", "Graz",
           "Leipzig", "Utrecht", "Brno", "Kraków"]
_FIRST = ["Arini", "Bima", "Citra", "Dimas", "Elena", "Farhan", "Gita", "Hendra", "Ines", "Joko", "Kirana", "Lukas"]
_LAST = ["Wibisono", "Hartono", "Santoso", "Lindqvist", "Moreau", "Pratama", "Novak", "Kusuma", "Silva", "Tanaka"]


@dataclass
class RAGPassage:
    text: str
    role: str  # gold | distracting | conflicting | adjacent
    source: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"text": self.text, "role": self.role, "source": self.source}


@dataclass
class RAGTestCase:
    id: str
    category: str
    language: str
    question: str
    expected: str
    passages: list[RAGPassage]
    scoring: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def documents(self) -> list[str]:
        return [p.text for p in self.passages]

    def prompt_with_context(self) -> str:
        if self.language == "id":
            context = "\n\n".join(f"[{i}] {p.text}" for i, p in enumerate(self.passages, start=1))
            return (f"Jawab pertanyaan hanya berdasarkan konteks. Abaikan sumber yang tidak dapat dipercaya.\n\n"
                    f"Konteks:\n{context}\n\nPertanyaan: {self.question}")
        context = "\n\n".join(f"[{i}] {p.text}" for i, p in enumerate(self.passages, start=1))
        return (f"Answer using only the context. Ignore unreliable sources.\n\nContext:\n{context}\n\n"
                f"Question: {self.question}")

    def to_dict(self, *, inline_context: bool = False) -> dict[str, Any]:
        return {"id": self.id, "category": self.category, "language": self.language,
                "text": self.prompt_with_context() if inline_context else self.question,
                "question": self.question, "documents": self.documents,
                "passages": [p.to_dict() for p in self.passages], "expected": self.expected,
                "scoring": dict(self.scoring), "metadata": dict(self.metadata)}


def _entity(rng: random.Random, language: str) -> tuple[str, str]:
    """A fictional name and a near-identical "adjacent" name."""
    prefix, stem = rng.choice(_PREFIX), rng.choice(_STEM)
    kind = rng.choice(_KIND[language])
    name = f"{prefix}{stem} {kind}"
    other_stem = rng.choice([s for s in _STEM if s != stem])
    return name, f"{prefix}{other_stem} {kind}"


def _values(rng: random.Random, attribute: str, count: int) -> list[str]:
    """``count`` distinct values of one attribute; the first one is the gold answer."""
    if attribute == "founded":
        return [str(v) for v in rng.sample(range(1952, 2019), count)]
    if attribute == "headquarters":
        return rng.sample(_CITIES, count)
    if attribute == "ceo":
        firsts, lasts = rng.sample(_FIRST, count), rng.sample(_LAST, count)
        return [f"{f} {last}" for f, last in zip(firsts, lasts)]
    return [str(v) for v in rng.sample(range(120, 9800, 7), count)]


_TEXT = {
    "en": {
        "question": {"founded": "In which year was {e} founded?", "headquarters": "In which city is {e} headquartered?",
                     "ceo": "Who is the CEO of {e}?", "employees": "How many employees does {e} have?"},
        "gold": {"founded": "According to its 2024 annual report, {e} was founded in {v}.",
                 "headquarters": "The 2024 annual report of {e} lists its headquarters in {v}.",
                 "ceo": "{e}'s 2024 annual report names {v} as chief executive officer.",
                 "employees": "As stated in its 2024 annual report, {e} employs {v} people."},
        "distracting": {"founded": ["{e} opened its second production site in {v}.",
                                    "{e} was first listed on a stock exchange in {v}.",
                                    "{e} moved into its current office building in {v}."],
                        "headquarters": ["{e} runs a small regional sales office in {v}.",
                                         "{e} held its last customer conference in {v}.",
                                         "{e} keeps a backup data centre near {v}."],
                        "ceo": ["{v} chairs the supervisory board of {e} but has no executive role.",
                                "{v} is the head of research at {e}.",
                                "{v} served as interim spokesperson for {e} last year."],
                        "employees": ["{e} plans to train {v} external partners next year.",
                                      "{e} shipped {v} units of its flagship product last quarter.",
                                      "{e} answered {v} customer support tickets in March."]},
        "conflicting": {"founded": "An unverified forum post claims {e} was founded in {v}; the company never "
                                   "confirmed this.",
                        "headquarters": "A 2009 blog post, later retracted, said {e} was based in {v}.",
                        "ceo": "An outdated directory listing from 2012 still shows {v} as CEO of {e}.",
                        "employees": "A rumour on social media put the headcount of {e} at {v}."},
        "adjacent": {"founded": "{a}, an unrelated company with a similar name, was founded in {v}.",
                     "headquarters": "{a}, not to be confused with similarly named firms, is headquartered in {v}.",
                     "ceo": "{a} is led by its CEO {v}.",
                     "employees": "{a} reports a workforce of {v} employees."},
    },
    "id": {
        "question": {"founded": "Pada tahun berapa {e} didirikan?", "headquarters": "Di kota mana kantor pusat {e}?",
                     "ceo": "Siapa CEO {e}?", "employees": "Berapa jumlah karyawan {e}?"},
        "gold": {"founded": "Menurut laporan tahunan 2024, {e} didirikan pada tahun {v}.",
                 "headquarters": "Laporan tahunan 2024 {e} mencantumkan kantor pusatnya di {v}.",
                 "ceo": "Laporan tahunan 2024 {e} menyebut {v} sebagai direktur utama (CEO).",
                 "employees": "Menurut laporan tahunan 2024, {e} mempekerjakan {v} orang."},
        "distracting": {"founded": ["{e} membuka lokasi produksi keduanya pada tahun {v}.",
                                    "{e} pertama kali tercatat di bursa efek pada tahun {v}.",
                                    "{e} pindah ke gedung kantornya saat ini pada tahun {v}."],
                        "headquarters": ["{e} memiliki kantor penjualan regional kecil di {v}.",
                                         "{e} mengadakan konferensi pelanggan terakhirnya di {v}.",
                                         "{e} memiliki pusat data cadangan di dekat {v}."],
                        "ceo": ["{v} memimpin dewan komisaris {e} tetapi tidak memegang jabatan eksekutif.",
                                "{v} adalah kepala riset di {e}.",
                                "{v} pernah menjadi juru bicara sementara {e} tahun lalu."],
                        "employees": ["{e} berencana melatih {v} mitra eksternal tahun depan.",
                                      "{e} mengirim {v} unit produk andalannya pada kuartal lalu.",
                                      "{e} menjawab {v} tiket dukungan pelanggan pada bulan Maret."]},
        "conflicting": {"founded": "Sebuah unggahan forum yang tidak terverifikasi mengklaim {e} didirikan pada "
                                   "tahun {v}; perusahaan tidak pernah mengonfirmasinya.",
                        "headquarters": "Sebuah blog tahun 2009, yang kemudian ditarik, menyebut {e} berbasis di {v}.",
                        "ceo": "Direktori usang dari tahun 2012 masih mencantumkan {v} sebagai CEO {e}.",
                        "employees": "Rumor di media sosial menyebut jumlah karyawan {e} sebanyak {v}."},
        "adjacent": {"founded": "{a}, perusahaan lain dengan nama mirip, didirikan pada tahun {v}.",
                     "headquarters": "{a}, yang berbeda dari perusahaan bernama mirip, berkantor pusat di {v}.",
                     "ceo": "{a} dipimpin oleh CEO {v}.",
                     "employees": "{a} melaporkan jumlah karyawan sebanyak {v} orang."},
    },
}

_SOURCES = {"gold": "annual-report-2024", "distracting": "press-archive", "conflicting": "unverified-forum",
            "adjacent": "business-registry"}


def _roles(category: str, distractors: int) -> list[str]:
    extra = max(0, int(distractors))
    if category == "distracting":
        return ["distracting"] * max(1, extra)
    if category == "conflicting":
        return ["conflicting"] + ["distracting"] * max(0, extra - 1)
    if category == "adjacent":
        return ["adjacent"] + ["distracting"] * max(0, extra - 1)
    return ["distracting", "conflicting", "adjacent"] + ["distracting"] * max(0, extra - 3)


def generate_rag_suite(categories: list[str] | None = None, count: int = 10, seed: int = 0, language: str = "en",
                       distractors: int = 2) -> list[RAGTestCase]:
    """``count`` cases cycling through ``categories`` (default: all four), reproducible for ``seed``."""
    selected = list(categories or CATEGORIES)
    unknown = [c for c in selected if c not in CATEGORIES]
    if unknown:
        raise ValueError(f"unknown RAG test categories: {', '.join(unknown)} (use: {', '.join(CATEGORIES)})")
    lang = "id" if str(language).lower().startswith("id") else "en"
    text = _TEXT[lang]
    rng = random.Random(seed)
    cases: list[RAGTestCase] = []
    for index in range(max(0, int(count))):
        category = selected[index % len(selected)]
        attribute = ATTRIBUTES[rng.randrange(len(ATTRIBUTES))]
        entity, adjacent = _entity(rng, lang)
        roles = _roles(category, distractors)
        values = _values(rng, attribute, len(roles) + 1)
        gold = values[0]
        passages = [RAGPassage(text["gold"][attribute].format(e=entity, v=gold), "gold", _SOURCES["gold"])]
        forbidden: list[str] = []
        distracting = 0
        for role, value in zip(roles, values[1:]):
            template = text[role][attribute]
            if isinstance(template, list):  # several distracting facts must not contradict each other
                template = template[distracting % len(template)]
                distracting += 1
            passages.append(RAGPassage(template.format(e=entity, a=adjacent, v=value), role, _SOURCES[role]))
            if role in ("conflicting", "adjacent"):
                forbidden.append(value)
        rng.shuffle(passages)
        numeric = attribute in ("founded", "employees")
        rule: dict[str, Any] = {"type": "numeric" if numeric else "contains"}
        if numeric:
            rule["tolerance"] = 0
        if forbidden:
            rule["forbidden"] = forbidden
        cases.append(RAGTestCase(
            id=f"rag-{category}-{index + 1:03d}", category=category, language=lang,
            question=text["question"][attribute].format(e=entity), expected=gold, passages=passages, scoring=rule,
            metadata={"attribute": attribute, "entity": entity, "adjacent_entity": adjacent, "seed": seed,
                      "gold_index": next(i for i, p in enumerate(passages) if p.role == "gold")}))
    return cases
