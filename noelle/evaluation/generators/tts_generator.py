"""Adversarial Text-to-Speech (TTS) Test Sentence Generator.

Produces calibrated, domain-specific evaluation sentences specifically designed
to expose TTS acoustic model limitations (numerical formatting, code-switching,
acronyms, phonetic clusters, and honorific naming in Indonesian and English).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class TTSTestCase:
    id: str
    category: str
    language: str
    difficulty: str
    text: str
    expected_challenges: list[str]
    metadata: dict[str, Any]


_INDONESIAN_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "numbers": [
        {
            "text": "Pada tahun 2026, pendapatan meningkat sebesar Rp17.845.230,50 atau sekitar 13,72 persen.",
            "challenges": ["currency format", "decimal comma", "percentage", "large integer"],
            "difficulty": "hard",
        },
        {
            "text": "Saldo rekening nomor 0812-9988-7711 tercatat sebesar USD 4.520,75 pada tanggal 31 Desember 2025.",
            "challenges": ["hyphenated phone/account digits", "foreign currency prefix", "date format"],
            "difficulty": "medium",
        },
        {
            "text": "Suhu penyimpanan optimal adalah minus 18,5°C dengan toleransi ±0,25 derajat.",
            "challenges": ["negative numbers", "symbols", "fractions"],
            "difficulty": "hard",
        },
    ],
    "technical": [
        {
            "text": "PyTorch menggunakan CUDA 12.4 dengan tensor bertipe bfloat16 pada GPU NVIDIA RTX 4090.",
            "challenges": ["capitalized abbreviations", "mixed alphanumeric tokens", "technical terms"],
            "difficulty": "hard",
        },
        {
            "text": "Arsitektur Transformer mengandalkan Multi-Head Self-Attention dan feed-forward network secara bertingkat.",
            "challenges": ["machine learning nomenclature", "hyphenated English terms"],
            "difficulty": "medium",
        },
    ],
    "acronyms": [
        {
            "text": "API REST menggunakan OAuth 2.0 dan JWT untuk mengakses endpoint HTTPS pada cluster Kubernetes.",
            "challenges": ["all-caps acronyms", "version decimals", "case-sensitive protocols"],
            "difficulty": "hard",
        },
        {
            "text": "Kementerian Kominfo bersama BSSN merumuskan regulasi PSE, PDP, serta sertifikasi ISO/IEC 27001.",
            "challenges": ["Indonesian government acronyms", "slash notation", "standard numbering"],
            "difficulty": "hard",
        },
    ],
    "names": [
        {
            "text": "Dr. Raden Mas Soerjono Kartohadiprodjo menghadiri konferensi nasional di Keraton Ngayogyakarta Hadiningrat.",
            "challenges": ["Javanese aristocratic honorifics", "compound proper nouns", "archaic spelling"],
            "difficulty": "very_hard",
        },
        {
            "text": "Prof. Dr. Ir. Hj. Siti Nurhaliza, M.Sc., Ph.D. memimpin delegasi sains ke Universitas Gadjah Mada.",
            "challenges": ["multiple academic titles", "abbreviated prefixes", "post-nominal degrees"],
            "difficulty": "hard",
        },
    ],
    "code_switching": [
        {
            "text": "Model tersebut menggunakan Retrieval-Augmented Generation dengan hybrid search dan cross-encoder reranking.",
            "challenges": ["Indonesian sentence structure with English technical phrases", "phonetic switching"],
            "difficulty": "hard",
        },
        {
            "text": "Tolong push commit terbaru ke branch main lalu trigger workflow deployment di GitHub Actions.",
            "challenges": ["Indonesian conversational loanwords", "developer jargon"],
            "difficulty": "medium",
        },
    ],
    "phonetics": [
        {
            "text": "Konfigurasi tersebut memprioritaskan sinkronisasi, standardisasi, dan interoperabilitas sistemik.",
            "challenges": ["repetitive multi-syllable Latin prefixes", "tongue-twisting consonant clusters"],
            "difficulty": "very_hard",
        },
        {
            "text": "Kucing-kucing mencakar-cakar pagar bambu di belakang kandang kambing Pak Subur.",
            "challenges": ["reduplication phonetics", "plosive consonants"],
            "difficulty": "medium",
        },
    ],
    "long_form": [
        {
            "text": "Berdasarkan laporan komprehensif yang dirilis oleh Badan Kebijakan Fiskal pada kuartal ketiga tahun ini, stabilitas makroekonomi nasional tetap terjaga berkat sinergi kebijakan moneter yang responsif, surplus neraca perdagangan yang berkelanjutan, serta penguatan sektor manufaktur berorientasi ekspor.",
            "challenges": ["sustained breath control", "multi-clause cadence", "prosody consistency"],
            "difficulty": "hard",
        },
    ],
}


_ENGLISH_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "numbers": [
        {
            "text": "In 2026, revenue increased by $17,845,230.50, or roughly 13.72 percent.",
            "challenges": ["currency format", "decimal point", "percentage", "large integer"],
            "difficulty": "hard",
        },
        {
            "text": "Account number 0812-9988-7711 held USD 4,520.75 on 31 December 2025.",
            "challenges": ["hyphenated phone/account digits", "foreign currency prefix", "date format"],
            "difficulty": "medium",
        },
        {
            "text": "The optimal storage temperature is minus 18.5°C with a tolerance of ±0.25 degrees.",
            "challenges": ["negative numbers", "symbols", "fractions"],
            "difficulty": "hard",
        },
    ],
    "technical": [
        {
            "text": "PyTorch runs CUDA 12.4 with bfloat16 tensors on an NVIDIA RTX 4090 GPU.",
            "challenges": ["capitalized abbreviations", "mixed alphanumeric tokens", "technical terms"],
            "difficulty": "hard",
        },
        {
            "text": "The Transformer architecture relies on multi-head self-attention and a feed-forward network.",
            "challenges": ["machine learning nomenclature", "hyphenated terms"],
            "difficulty": "medium",
        },
    ],
    "acronyms": [
        {
            "text": "The REST API uses OAuth 2.0 and JWT to reach HTTPS endpoints in the Kubernetes cluster.",
            "challenges": ["all-caps acronyms", "version decimals", "case-sensitive protocols"],
            "difficulty": "hard",
        },
        {
            "text": "The FDA and FTC reviewed the ISO/IEC 27001 certification together.",
            "challenges": ["government acronyms", "slash notation", "standard numbering"],
            "difficulty": "hard",
        },
    ],
    "names": [
        {
            "text": "Dr. Eleanor Vance Whitmore attended the conference at the Royal Society in London.",
            "challenges": ["honorifics", "compound proper nouns"],
            "difficulty": "hard",
        },
        {
            "text": "Prof. Dr. Ingrid Halvorsen, M.Sc., Ph.D., led the science delegation to the University of Edinburgh.",
            "challenges": ["multiple academic titles", "abbreviated prefixes", "post-nominal degrees"],
            "difficulty": "hard",
        },
    ],
    "code_switching": [
        {
            "text": "The model uses Retrieval-Augmented Generation with hybrid search and cross-encoder reranking.",
            "challenges": ["technical phrases", "phonetic switching"],
            "difficulty": "hard",
        },
        {
            "text": "Please push the latest commit to the main branch and trigger the deployment workflow in GitHub Actions.",
            "challenges": ["developer jargon", "loanwords"],
            "difficulty": "medium",
        },
    ],
    "phonetics": [
        {
            "text": "The configuration prioritizes synchronization, standardization, and systemic interoperability.",
            "challenges": ["repetitive multi-syllable Latin prefixes", "tongue-twisting consonant clusters"],
            "difficulty": "very_hard",
        },
        {
            "text": "Six sleek swans swam swiftly across the shallow stream.",
            "challenges": ["sibilant phonetics", "consonant clusters"],
            "difficulty": "medium",
        },
    ],
    "long_form": [
        {
            "text": "According to the comprehensive report released by the Fiscal Policy Agency in the third quarter "
                    "of this year, national macroeconomic stability remained intact thanks to responsive monetary "
                    "policy, a sustained trade surplus and a strengthening export-oriented manufacturing sector.",
            "challenges": ["sustained breath control", "multi-clause cadence", "prosody consistency"],
            "difficulty": "hard",
        },
    ],
}

_TEMPLATES = {"id": _INDONESIAN_TEMPLATES, "en": _ENGLISH_TEMPLATES}


def templates_for(language: str | None) -> dict[str, list[dict[str, Any]]]:
    """Template families for ``id`` or ``en``; unknown languages are rejected, not mislabelled."""
    key = str(language or "id").split("-")[0].lower()
    if key not in _TEMPLATES:
        raise ValueError(f"unsupported TTS/STT test language '{language}' (use id or en)")
    return _TEMPLATES[key]


def generate_tts_suite(categories: list[str] | None = None, count: int = 10,
                       language: str = "id") -> list[TTSTestCase]:
    """Generate a calibrated suite of difficult TTS test cases."""
    templates = templates_for(language)
    selected_cats = categories or list(templates.keys())
    pool: list[dict[str, Any]] = []

    for cat in selected_cats:
        items = templates.get(cat, [])
        for item in items:
            pool.append({"category": cat, **item})

    if not pool:
        return []

    # Cycle or sample to satisfy requested count
    cases: list[TTSTestCase] = []
    idx = 1
    while len(cases) < count:
        for template in pool:
            cases.append(TTSTestCase(
                id=f"tts-test-{idx:03d}",
                category=template["category"],
                language=language,
                difficulty=template.get("difficulty", "medium"),
                text=template["text"],
                expected_challenges=template.get("challenges", []),
                metadata={"template_index": idx},
            ))
            idx += 1
            if len(cases) >= count:
                break

    return cases
