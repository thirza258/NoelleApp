"""Pricing schedules and token expenditure calculation for cloud providers.

Rates are specified in USD per 1,000,000 tokens (or per minute/character for audio).

Two kinds of lookup exist:

* :func:`published_price` / :func:`known_cost` are strict. The model id is normalised
  (provider prefixes, date/version suffixes, OpenRouter's dotted Claude versions) and
  matched exactly against prices copied from the vendors' official pages. A model
  without a published entry yields ``None`` so the UI can show the cost as "unknown"
  instead of a guess. The Anthropic and Gemini adapters and the cost ledger use these.
* :func:`lookup_price` / :func:`calculate_cost` never return ``None``: after the strict
  lookup they try the longest substring match and finally a size heuristic. They are
  kept for the OpenAI/OpenRouter adapters and the cost advisor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from typing import Mapping


@dataclass(frozen=True)
class ModelPrice:
    input_per_m: float   # USD per 1,000,000 input tokens
    output_per_m: float  # USD per 1,000,000 output tokens (thinking tokens included)
    audio_per_minute: float = 0.0
    tts_per_1k_chars: float = 0.0
    cache_read_per_m: float | None = None  # None: cached input is billed like regular input
    long_context_threshold: int = 0        # prompts above this many tokens use the long-context rates
    long_input_per_m: float = 0.0
    long_output_per_m: float = 0.0

    def for_prompt(self, prompt_tokens: int) -> ModelPrice:
        """The rate card that applies to a prompt of ``prompt_tokens`` tokens."""
        if not self.long_context_threshold or prompt_tokens <= self.long_context_threshold:
            return self
        ratio = self.long_input_per_m / self.input_per_m if self.input_per_m else 1.0
        return replace(self, input_per_m=self.long_input_per_m, output_per_m=self.long_output_per_m,
                       cache_read_per_m=None if self.cache_read_per_m is None else self.cache_read_per_m * ratio,
                       long_context_threshold=0)


@dataclass(frozen=True)
class PricePeriod:
    """A price valid from ``start`` (inclusive, UTC date) until ``end`` (exclusive)."""
    price: ModelPrice
    start: date | None = None
    end: date | None = None

    def covers(self, day: date) -> bool:
        return (self.start is None or day >= self.start) and (self.end is None or day < self.end)


# Anthropic prompt-cache writes: 1.25x the input rate for the 5-minute TTL, 2x for 1 hour.
CACHE_WRITE_5M_MULTIPLIER = 1.25
CACHE_WRITE_1H_MULTIPLIER = 2.0

# Published baseline pricing schedule
MODEL_PRICING: Mapping[str, ModelPrice] = {
    # OpenAI
    "gpt-4o": ModelPrice(input_per_m=2.50, output_per_m=10.00),
    "gpt-4o-mini": ModelPrice(input_per_m=0.15, output_per_m=0.60),
    "gpt-4-turbo": ModelPrice(input_per_m=10.00, output_per_m=30.00),
    "o1": ModelPrice(input_per_m=15.00, output_per_m=60.00),
    "o1-mini": ModelPrice(input_per_m=3.00, output_per_m=12.00),
    "o3-mini": ModelPrice(input_per_m=1.10, output_per_m=4.40),
    "text-embedding-3-small": ModelPrice(input_per_m=0.02, output_per_m=0.0),
    "text-embedding-3-large": ModelPrice(input_per_m=0.13, output_per_m=0.0),
    "whisper-1": ModelPrice(input_per_m=0.0, output_per_m=0.0, audio_per_minute=0.006),
    "tts-1": ModelPrice(input_per_m=0.0, output_per_m=0.0, tts_per_1k_chars=0.015),
    "tts-1-hd": ModelPrice(input_per_m=0.0, output_per_m=0.0, tts_per_1k_chars=0.030),

    # OpenRouter common models
    "anthropic/claude-3.5-sonnet": ModelPrice(input_per_m=3.00, output_per_m=15.00),
    "anthropic/claude-3.5-haiku": ModelPrice(input_per_m=0.80, output_per_m=4.00),
    "google/gemini-2.0-flash": ModelPrice(input_per_m=0.10, output_per_m=0.40),
    "google/gemini-pro-1.5": ModelPrice(input_per_m=1.25, output_per_m=5.00),
    "meta-llama/llama-3.3-70b-instruct": ModelPrice(input_per_m=0.40, output_per_m=0.40),
    "qwen/qwen-2.5-72b-instruct": ModelPrice(input_per_m=0.35, output_per_m=0.40),
    "deepseek/deepseek-chat": ModelPrice(input_per_m=0.14, output_per_m=0.28),
    "deepseek/deepseek-r1": ModelPrice(input_per_m=0.55, output_per_m=2.19),

    # Anthropic Claude API, first-party rates (Anthropic model catalogue, cached 2026-11-03).
    # Cache reads: 0.025x input on Fable/Mythos 5.2 and 5.1, 0.05x on Opus 5.5 and Sonnet 5.5,
    # 0.1x elsewhere. Claude Haiku 5.5 costs $0.50 / $2.50 for prompts above 100K tokens.
    "claude-fable-5-2": ModelPrice(input_per_m=8.00, output_per_m=40.00, cache_read_per_m=0.20),
    "claude-mythos-5-2": ModelPrice(input_per_m=8.00, output_per_m=40.00, cache_read_per_m=0.20),
    "claude-fable-5-1": ModelPrice(input_per_m=10.00, output_per_m=50.00, cache_read_per_m=0.25),
    "claude-mythos-5-1": ModelPrice(input_per_m=10.00, output_per_m=50.00, cache_read_per_m=0.25),
    "claude-fable-5": ModelPrice(input_per_m=10.00, output_per_m=50.00, cache_read_per_m=1.00),
    "claude-mythos-5": ModelPrice(input_per_m=10.00, output_per_m=50.00, cache_read_per_m=1.00),
    "claude-opus-5-5": ModelPrice(input_per_m=4.00, output_per_m=20.00, cache_read_per_m=0.20),
    "claude-opus-5": ModelPrice(input_per_m=5.00, output_per_m=25.00, cache_read_per_m=0.50),
    "claude-opus-4-8": ModelPrice(input_per_m=5.00, output_per_m=25.00, cache_read_per_m=0.50),
    "claude-opus-4-7": ModelPrice(input_per_m=5.00, output_per_m=25.00, cache_read_per_m=0.50),
    "claude-opus-4-6": ModelPrice(input_per_m=5.00, output_per_m=25.00, cache_read_per_m=0.50),
    "claude-sonnet-5-5": ModelPrice(input_per_m=2.00, output_per_m=10.00, cache_read_per_m=0.10),
    "claude-sonnet-5": ModelPrice(input_per_m=2.00, output_per_m=10.00, cache_read_per_m=0.20),
    "claude-sonnet-4-6": ModelPrice(input_per_m=3.00, output_per_m=15.00, cache_read_per_m=0.30),
    "claude-haiku-5-5": ModelPrice(input_per_m=0.10, output_per_m=0.50, cache_read_per_m=0.01,
                                   long_context_threshold=100_000, long_input_per_m=0.50,
                                   long_output_per_m=2.50),
    "claude-haiku-4-5": ModelPrice(input_per_m=1.00, output_per_m=5.00, cache_read_per_m=0.10),

    # Google Gemini API, paid tier "Standard" rates for text/image/video input
    # (https://aistudio.google.com/docs/pricing, read 2026-11-30). Context-caching storage
    # (per token-hour) is not modelled. Models whose price changes on a date are in
    # PRICE_SCHEDULES below.
    "gemini-4-neon": ModelPrice(input_per_m=3.00, output_per_m=15.00, cache_read_per_m=0.15),
    "gemini-4-hydrogen": ModelPrice(input_per_m=1.50, output_per_m=7.50, cache_read_per_m=0.075),
    "gemini-3.5-flash-lite": ModelPrice(input_per_m=0.30, output_per_m=2.50, cache_read_per_m=0.03),
    "gemini-3.1-flash-lite": ModelPrice(input_per_m=0.25, output_per_m=1.50, cache_read_per_m=0.025),
    "gemini-3.1-pro-preview": ModelPrice(input_per_m=2.00, output_per_m=12.00, cache_read_per_m=0.20,
                                         long_context_threshold=200_000, long_input_per_m=4.00,
                                         long_output_per_m=18.00),
    "gemini-3-flash-preview": ModelPrice(input_per_m=0.50, output_per_m=3.00, cache_read_per_m=0.05),
    "gemini-2.5-flash-lite": ModelPrice(input_per_m=0.10, output_per_m=0.40, cache_read_per_m=0.01),
    "gemini-embedding-2": ModelPrice(input_per_m=0.20, output_per_m=0.0),
    "gemini-embedding-001": ModelPrice(input_per_m=0.15, output_per_m=0.0),
}

# Prices with a published start or end date (same source as above). Outside every period
# the price is unknown: gemini-2.5-pro and gemini-2.5-flash are routed to other models by
# Google from 2026-12-01, so their old rate card stops applying then.
_CARBON_ARGON = (
    PricePeriod(ModelPrice(input_per_m=2.00, output_per_m=10.00, cache_read_per_m=0.10), end=date(2026, 12, 1)),
    PricePeriod(ModelPrice(input_per_m=4.00, output_per_m=20.00, cache_read_per_m=0.20), start=date(2026, 12, 1)),
)
_FLASH_3_6_3_8 = (
    PricePeriod(ModelPrice(input_per_m=0.75, output_per_m=3.75, cache_read_per_m=0.075), end=date(2027, 1, 1)),
    PricePeriod(ModelPrice(input_per_m=1.50, output_per_m=7.50, cache_read_per_m=0.15), start=date(2027, 1, 1)),
)
PRICE_SCHEDULES: Mapping[str, tuple[PricePeriod, ...]] = {
    "gemini-4-carbon": _CARBON_ARGON,
    "gemini-4-argon": _CARBON_ARGON,
    "gemini-3.8-flash": _FLASH_3_6_3_8,
    "gemini-3.6-flash": _FLASH_3_6_3_8,
    "gemini-2.5-pro": (
        PricePeriod(ModelPrice(input_per_m=1.25, output_per_m=10.00, cache_read_per_m=0.125,
                               long_context_threshold=200_000, long_input_per_m=2.50, long_output_per_m=15.00),
                    end=date(2026, 12, 1)),
    ),
    "gemini-2.5-flash": (
        PricePeriod(ModelPrice(input_per_m=0.30, output_per_m=2.50, cache_read_per_m=0.03), end=date(2026, 12, 1)),
    ),
}

_BRACKET_SUFFIX = re.compile(r"\[[^\]]*\]$")          # "claude-opus-4-6[1m]"
_CLAUDE_DATE_SUFFIX = re.compile(r"-20\d{6}$")          # "claude-haiku-4-5-20251001"
_GEMINI_VERSION_SUFFIX = re.compile(r"-\d{3}$")         # "gemini-2.0-flash-001"
_PREFIXES = ("models/", "anthropic/", "google/", "openai/")


def normalize_model_id(model_id: str) -> str:
    """Canonical spelling used for price lookups and provider routing.

    ``anthropic/claude-opus-5.5`` (OpenRouter), ``claude-opus-5-5@20260101`` (Vertex) and
    ``claude-opus-5-5`` all become ``claude-opus-5-5``; ``models/gemini-3.5-flash-lite``
    and ``google/gemini-3.5-flash-lite`` become ``gemini-3.5-flash-lite``.
    """
    clean = _BRACKET_SUFFIX.sub("", model_id.strip().lower())
    for prefix in _PREFIXES:
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
            break
    if clean.startswith("claude-"):
        clean = clean.split("@", 1)[0]
        clean = _CLAUDE_DATE_SUFFIX.sub("", clean).replace(".", "-")
    elif clean.startswith("gemini-"):
        clean = _GEMINI_VERSION_SUFFIX.sub("", clean)
    return clean


_NORMALIZED_PRICING: dict[str, ModelPrice] = {normalize_model_id(name): price
                                              for name, price in MODEL_PRICING.items()}


def _today(at: date | datetime | None) -> date:
    if at is None:
        return datetime.now(timezone.utc).date()
    if isinstance(at, datetime):
        return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).date()
    return at


def published_price(model_id: str, *, at: date | datetime | None = None) -> ModelPrice | None:
    """Exact (normalised) published price for ``model_id`` on ``at`` (default: today, UTC)."""
    if not model_id:
        return None
    key = normalize_model_id(model_id)
    schedule = PRICE_SCHEDULES.get(key)
    if schedule is not None:
        day = _today(at)
        return next((period.price for period in schedule if period.covers(day)), None)
    return _NORMALIZED_PRICING.get(key)


def known_cost(model_id: str, *, input_tokens: int = 0, output_tokens: int = 0, cache_read_tokens: int = 0,
               cache_write_tokens: int = 0, cache_write_1h_tokens: int = 0,
               at: date | datetime | None = None) -> float | None:
    """USD cost from published prices only; ``None`` when the model has no published price.

    ``input_tokens`` are the uncached prompt tokens. The long-context tier is chosen from
    the whole prompt (uncached + cache reads + cache writes).
    """
    price = published_price(model_id, at=at)
    if price is None:
        return None
    prompt_total = max(input_tokens, 0) + max(cache_read_tokens, 0) + max(cache_write_tokens, 0) \
        + max(cache_write_1h_tokens, 0)
    rates = price.for_prompt(prompt_total)
    read_rate = rates.cache_read_per_m if rates.cache_read_per_m is not None else rates.input_per_m
    cost = (max(input_tokens, 0) * rates.input_per_m
            + max(output_tokens, 0) * rates.output_per_m
            + max(cache_read_tokens, 0) * read_rate
            + max(cache_write_tokens, 0) * rates.input_per_m * CACHE_WRITE_5M_MULTIPLIER
            + max(cache_write_1h_tokens, 0) * rates.input_per_m * CACHE_WRITE_1H_MULTIPLIER) / 1_000_000.0
    return round(cost, 10)  # keep sub-micro-dollar precision (one short embedding costs < $0.000001)


def lookup_price(model_id: str) -> ModelPrice:
    """Retrieve pricing for a model or fallback to reasonable tier."""
    exact = published_price(model_id)
    if exact is not None:
        return exact
    clean = model_id.strip().lower()

    # Partial match: the most specific table entry contained in the id (so "…claude-opus-5-5…"
    # never picks "claude-opus-5"), else the closest entry that contains the id fragment.
    contained = [name for name in _NORMALIZED_PRICING if name in clean]
    if contained:
        return _NORMALIZED_PRICING[max(contained, key=len)]
    containing = [name for name in _NORMALIZED_PRICING if clean and clean in name]
    if containing:
        return _NORMALIZED_PRICING[min(containing, key=len)]

    # Heuristic fallback based on size
    if "mini" in clean or "flash" in clean or "haiku" in clean or "small" in clean:
        return ModelPrice(input_per_m=0.20, output_per_m=0.80)
    return ModelPrice(input_per_m=2.00, output_per_m=8.00)


def has_published_price(model_id: str) -> bool:
    """True when the model has an explicit, currently valid published schedule (no guessing)."""
    return published_price(model_id) is not None


def calculate_cost(model_id: str, *, input_tokens: int = 0, output_tokens: int = 0,
                   audio_duration_seconds: float = 0.0, text_chars: int = 0) -> float:
    """Calculate exact USD cost for a given inference output."""
    price = lookup_price(model_id).for_prompt(input_tokens)
    cost = 0.0
    if input_tokens > 0:
        cost += (input_tokens / 1_000_000.0) * price.input_per_m
    if output_tokens > 0:
        cost += (output_tokens / 1_000_000.0) * price.output_per_m
    if audio_duration_seconds > 0.0 and price.audio_per_minute > 0.0:
        cost += (audio_duration_seconds / 60.0) * price.audio_per_minute
    if text_chars > 0 and price.tts_per_1k_chars > 0.0:
        cost += (text_chars / 1000.0) * price.tts_per_1k_chars
    return round(cost, 6)
