"""Tiny pure-Python statistics used by the labs and batch replay (no numpy needed)."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from noelle.app.i18n import tr


def percentile(values: Iterable[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy's default method); ``None`` for no values."""
    data = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    q = min(100.0, max(0.0, float(q)))
    position = (len(data) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[int(position)]
    return data[lower] + (data[upper] - data[lower]) * (position - lower)


def mean(values: Iterable[float]) -> float | None:
    data = [float(v) for v in values if v is not None]
    return sum(data) / len(data) if data else None


def latency_stats(values: Sequence[float]) -> dict[str, float | None]:
    """mean / p50 / p95 / max of latencies in milliseconds."""
    return {"mean": mean(values), "p50": percentile(values, 50), "p95": percentile(values, 95),
            "max": max(values) if values else None}


def fmt_ms(value: float | None) -> str:
    return "—" if value is None else f"{value:,.1f} ms"


def fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def fmt_usd(value: float | None) -> str:
    return "—" if value is None else f"${value:,.6f}"


def cost_known(records: Iterable[object]) -> bool:
    """False when any telemetry record (object or dict) says its price was unknown."""
    for record in records:
        known = record.get("cost_known", True) if isinstance(record, dict) else getattr(record, "cost_known", True)
        if known is False:
            return False
    return True


def fmt_cost(value: float | None, known: bool = True, *, total: bool = False) -> str:
    """A cost cell: "unknown" when a price was missing; a total becomes a lower bound instead of a guess."""
    if known or value is None:
        return fmt_usd(value)
    return f"≥ {fmt_usd(value)} (some prices unknown)" if total else "unknown"


def fmt_cost_display(value: float | None, known: bool = True, *, total: bool = False) -> str:
    """:func:`fmt_cost` in the UI language, for tables in the app (reports and exports keep :func:`fmt_cost`)."""
    if known or value is None:
        return fmt_usd(value)
    if total:
        return tr("stats.cost_lower_bound", "≥ {cost} (some prices unknown)", cost=fmt_usd(value))
    return tr("stats.cost_unknown", "unknown")


def fmt_wh(value: float | None, source: str = "") -> str:
    if value is None:
        return "—"
    label = f" ({source})" if source else ""
    return f"{value:.6f} Wh{label}"
