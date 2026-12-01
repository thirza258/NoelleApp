"""Speech-to-Text (STT) Robustness Evaluation and Metric Computations.

Computes Word Error Rate (WER) and Character Error Rate (CER) via Levenshtein
distance, and synthesizes adversarial STT test cases.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class STTMetricResult:
    wer: float
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    word_count: int


def _levenshtein_distance(seq1: Sequence[Any], seq2: Sequence[Any]) -> tuple[int, int, int, int]:
    """Calculate edit distance and counts of substitutions, deletions, insertions."""
    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],       # deletion
                    dp[i][j - 1],       # insertion
                    dp[i - 1][j - 1],   # substitution
                )

    # Backtrace to count op types
    i, j = n, m
    subs, dels, inss = 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and seq1[i - 1] == seq2[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            subs += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            inss += 1
            j -= 1

    return dp[n][m], subs, dels, inss


def normalize_transcript(text: str) -> str:
    """Standardize punctuation and whitespace for fair speech evaluation."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def calculate_wer(reference: str, hypothesis: str) -> STTMetricResult:
    """Calculate Word Error Rate (WER) between ground truth and ASR hypothesis."""
    ref_words = normalize_transcript(reference).split()
    hyp_words = normalize_transcript(hypothesis).split()

    if not ref_words:
        wer = 0.0 if not hyp_words else 1.0
        return STTMetricResult(wer, 0.0, 0, 0, len(hyp_words), 0)

    total_dist, subs, dels, inss = _levenshtein_distance(ref_words, hyp_words)
    wer = total_dist / float(len(ref_words))

    # Also compute Character Error Rate (CER)
    ref_chars = list(normalize_transcript(reference).replace(" ", ""))
    hyp_chars = list(normalize_transcript(hypothesis).replace(" ", ""))
    char_dist, _, _, _ = _levenshtein_distance(ref_chars, hyp_chars)
    cer = (char_dist / float(len(ref_chars))) if ref_chars else 0.0

    return STTMetricResult(
        wer=round(wer, 4),
        cer=round(cer, 4),
        substitutions=subs,
        deletions=dels,
        insertions=inss,
        word_count=len(ref_words),
    )


def character_edits(reference: str, hypothesis: str) -> tuple[int, int]:
    """(character edit distance, reference characters) after normalization, for corpus-level CER."""
    ref_chars = list(normalize_transcript(reference).replace(" ", ""))
    hyp_chars = list(normalize_transcript(hypothesis).replace(" ", ""))
    if not ref_chars:
        return len(hyp_chars), 0
    distance, _, _, _ = _levenshtein_distance(ref_chars, hyp_chars)
    return distance, len(ref_chars)


# ----------------------------------------------------------------------------
# adversarial STT reference transcripts (PRD §5.2)
# ----------------------------------------------------------------------------

STT_CATEGORIES = ("numbers", "jargon", "code_switching")

# STT category -> difficult-sentence families of the TTS generator that exercise it
_STT_SOURCES = {
    "numbers": ("numbers",),
    "jargon": ("technical", "acronyms"),
    "code_switching": ("code_switching", "names"),
}


@dataclass
class STTTestCase:
    id: str
    category: str
    language: str
    difficulty: str
    reference: str
    expected_challenges: list[str]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """A row for the STT lab or a batch replay: record or synthesize ``text``, then fill ``audio_path``."""
        return {"id": self.id, "category": self.category, "language": self.language, "difficulty": self.difficulty,
                "text": self.reference, "reference": self.reference, "audio_path": None,
                "expected_challenges": list(self.expected_challenges), "metadata": dict(self.metadata)}


def generate_stt_suite(categories: list[str] | None = None, count: int = 10, language: str = "id",
                       seed: int = 0) -> list[STTTestCase]:
    """Reference transcripts with dense numbers, technical jargon and code-switching (deterministic)."""
    import random

    from noelle.evaluation.generators.tts_generator import templates_for

    templates = templates_for(language)
    selected = list(categories or STT_CATEGORIES)
    unknown = [c for c in selected if c not in _STT_SOURCES]
    if unknown:
        raise ValueError(f"unknown STT test categories: {', '.join(unknown)} (use: {', '.join(STT_CATEGORIES)})")
    pool: list[tuple[str, dict[str, Any]]] = []
    for category in selected:
        for family in _STT_SOURCES[category]:
            pool.extend((category, item) for item in templates.get(family, []))
    if not pool:
        return []
    rng = random.Random(seed)
    order = list(range(len(pool)))
    rng.shuffle(order)
    cases = []
    for index in range(max(0, int(count))):
        category, item = pool[order[index % len(order)]]
        cases.append(STTTestCase(id=f"stt-test-{index + 1:03d}", category=category, language=language,
                                 difficulty=item.get("difficulty", "medium"), reference=item["text"],
                                 expected_challenges=list(item.get("challenges", [])),
                                 metadata={"seed": seed, "cycle": index // len(order)}))
    return cases
