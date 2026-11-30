"""Cost Accounting and Cloud vs. Local Decision Advisor.

Provides accurate total-cost-of-ownership (TCO) calculations, break-even
analysis, and strategic architecture recommendations for scaling AI workloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from noelle.providers.pricing import calculate_cost

MEASURED = "measured"
ESTIMATED = "estimated"


@dataclass
class LocalHardwareParams:
    """Hardware profile and utility parameters for local compute costing."""
    hardware_cost_usd: float = 2000.0       # e.g. dedicated GPU workstation
    amortization_months: int = 24           # 2-year amortization schedule
    power_draw_watts: float = 450.0         # average active wattage under inference load
    electricity_kwh_cost: float = 0.15      # electricity rate per kWh in USD
    active_hours_per_day: float = 8.0       # active daily operational hours

    @property
    def monthly_amortization_usd(self) -> float:
        return self.hardware_cost_usd / max(1, self.amortization_months)

    @property
    def monthly_electricity_usd(self) -> float:
        kwh_per_day = (self.power_draw_watts / 1000.0) * self.active_hours_per_day
        return kwh_per_day * 30.0 * self.electricity_kwh_cost

    @property
    def total_monthly_cost_usd(self) -> float:
        return self.monthly_amortization_usd + self.monthly_electricity_usd

    def electricity_cost_usd(self, energy_wh: float) -> float:
        """Cost of ``energy_wh`` watt-hours at :attr:`electricity_kwh_cost`."""
        return max(0.0, float(energy_wh)) / 1000.0 * self.electricity_kwh_cost

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> LocalHardwareParams:
        """User overrides from ``cost.*`` settings; anything unset keeps the static defaults above."""
        get: Callable[..., Any] = getattr(settings, "get", None) or (lambda _key, default=None: default)
        base = cls()

        def number(key: str, default: float) -> float:
            try:
                value = get(key, default)
                return float(default if value is None else value)
            except (TypeError, ValueError):
                return float(default)

        return cls(
            hardware_cost_usd=number("cost.hardware_cost_usd", base.hardware_cost_usd),
            amortization_months=int(number("cost.amortization_months", base.amortization_months)),
            power_draw_watts=number("cost.power_draw_watts", base.power_draw_watts),
            electricity_kwh_cost=number("cost.electricity_kwh_usd", base.electricity_kwh_cost),
            active_hours_per_day=number("cost.active_hours_per_day", base.active_hours_per_day),
        )


@dataclass
class EnergyProfile:
    """Local energy observed over a number of executions (a batch replay, a lab run...).

    Only a ``measured`` profile changes the Decision Advisor's electricity figure; estimated energy
    is no better than the static ``power_draw_watts`` parameter, so the advisor keeps that.
    """
    energy_wh: float
    executions: int
    duration_s: float = 0.0
    source: str = ESTIMATED  # measured | estimated | mixed

    @property
    def measured(self) -> bool:
        return self.source == MEASURED and self.executions > 0 and self.energy_wh > 0.0

    @property
    def wh_per_execution(self) -> float:
        return self.energy_wh / self.executions if self.executions > 0 else 0.0

    @property
    def average_power_w(self) -> float | None:
        return self.energy_wh * 3600.0 / self.duration_s if self.duration_s > 0 else None

    @classmethod
    def from_telemetry(cls, records: Iterable[Any], executions: int | None = None) -> EnergyProfile:
        """Aggregate ``TelemetryRecord`` objects (or their ``to_dict()``) that carry energy fields."""
        energy = 0.0
        duration = 0.0
        sources: set[str] = set()
        count = 0
        for record in records:
            data = record if isinstance(record, dict) else vars(record)
            source = str(data.get("power_source") or "")
            if not source:
                continue
            count += 1
            energy += float(data.get("energy_wh") or 0.0)
            duration += float(data.get("latency_ms") or 0.0) / 1000.0
            sources.add(source)
        label = "" if not sources else (sources.pop() if len(sources) == 1 else "mixed")
        return cls(energy_wh=energy, executions=count if executions is None else int(executions),
                   duration_s=duration, source=label or ESTIMATED)


@dataclass
class DecisionAssessment:
    """Actionable economic and architectural comparison."""
    projected_monthly_queries: int
    avg_input_tokens: int
    avg_output_tokens: int
    cloud_model: str
    cloud_monthly_cost_usd: float
    local_monthly_cost_usd: float
    monthly_savings_usd: float
    savings_percentage: float
    break_even_queries_per_day: int
    break_even_days: float
    recommended_strategy: str
    strategic_rationale: str
    latency_cloud_ms: float
    latency_local_ms: float
    electricity_monthly_usd: float = 0.0
    electricity_source: str = ESTIMATED  # "measured" when a measured EnergyProfile drove the figure
    measured_wh_per_query: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "projected_monthly_queries": self.projected_monthly_queries,
            "cloud_model": self.cloud_model,
            "cloud_monthly_cost_usd": round(self.cloud_monthly_cost_usd, 2),
            "local_monthly_cost_usd": round(self.local_monthly_cost_usd, 2),
            "monthly_savings_usd": round(self.monthly_savings_usd, 2),
            "savings_percentage": round(self.savings_percentage, 1),
            "break_even_queries_per_day": self.break_even_queries_per_day,
            "break_even_days": round(self.break_even_days, 1),
            "recommended_strategy": self.recommended_strategy,
            "strategic_rationale": self.strategic_rationale,
            "latency_cloud_ms": round(self.latency_cloud_ms, 1),
            "latency_local_ms": round(self.latency_local_ms, 1),
            "electricity_monthly_usd": round(self.electricity_monthly_usd, 2),
            "electricity_source": self.electricity_source,
            "measured_wh_per_query": (None if self.measured_wh_per_query is None
                                      else round(self.measured_wh_per_query, 6)),
        }


class DecisionAdvisor:
    """Evaluates deployment volumes and formulates actionable infrastructure decisions."""

    def __init__(self, hardware_params: LocalHardwareParams | None = None) -> None:
        self.hardware = hardware_params or LocalHardwareParams()

    def evaluate(self, projected_monthly_queries: int, avg_input_tokens: int = 1200,
                 avg_output_tokens: int = 350, cloud_model: str = "gpt-4o", *,
                 energy: EnergyProfile | None = None) -> DecisionAssessment:
        """Analyze workload economics and formulate a recommendation.

        ``energy``: local energy measured by a batch run or lab. When it is ``measured``, the monthly
        electricity is ``Wh per query x projected queries`` at the configured kWh price instead of the
        static ``power_draw_watts x active_hours_per_day`` estimate.
        """
        cost_per_query = calculate_cost(
            cloud_model, input_tokens=avg_input_tokens, output_tokens=avg_output_tokens
        )
        cloud_monthly = cost_per_query * projected_monthly_queries
        electricity_monthly = self.hardware.monthly_electricity_usd
        electricity_source = ESTIMATED
        measured_wh: float | None = None
        if energy is not None and energy.measured:
            measured_wh = energy.wh_per_execution
            electricity_monthly = self.hardware.electricity_cost_usd(measured_wh * projected_monthly_queries)
            electricity_source = MEASURED
            local_monthly = self.hardware.monthly_amortization_usd + electricity_monthly
        else:
            local_monthly = self.hardware.total_monthly_cost_usd

        savings = cloud_monthly - local_monthly
        pct_savings = (savings / cloud_monthly * 100.0) if cloud_monthly > 0 else 0.0

        # Break-even calculation
        # Cost per day local = local_monthly / 30
        daily_local = local_monthly / 30.0
        break_even_qpd = int(daily_local / cost_per_query) if cost_per_query > 0 else 10_000
        days_to_break_even = (self.hardware.hardware_cost_usd / max(0.01, (cloud_monthly - electricity_monthly) / 30.0))

        # Latency estimates
        # Cloud: ~300ms network round-trip + 110ms compute = 410ms
        # Local: ~0ms network + 145ms PCIe GPU compute = 145ms
        cloud_latency = 410.0
        local_latency = 145.0

        if savings > 500.0 and projected_monthly_queries >= 50_000:
            strategy = "Dedicated Local Workstation"
            rationale = (
                f"Local on-device execution delivers an estimated {pct_savings:.1f}% monthly cost reduction "
                f"(${savings:,.2f} savings) and executes ~2.8x faster without network latency or data egress."
            )
        elif cloud_monthly < 50.0:
            strategy = "Cloud API Deployment"
            rationale = (
                "Workload volume is low enough that cloud API costs remain under the local workstation's "
                "fixed monthly amortization and electricity threshold."
            )
        else:
            strategy = "Hybrid Partitioning"
            rationale = (
                "Run high-frequency embeddings, preliminary extractions, and audio processing locally on-device "
                "to minimize bandwidth while delegating frontier multi-step reasoning to external cloud endpoints."
            )

        return DecisionAssessment(
            projected_monthly_queries=projected_monthly_queries,
            avg_input_tokens=avg_input_tokens,
            avg_output_tokens=avg_output_tokens,
            cloud_model=cloud_model,
            cloud_monthly_cost_usd=cloud_monthly,
            local_monthly_cost_usd=local_monthly,
            monthly_savings_usd=savings,
            savings_percentage=pct_savings,
            break_even_queries_per_day=break_even_qpd,
            break_even_days=max(1.0, days_to_break_even),
            recommended_strategy=strategy,
            strategic_rationale=rationale,
            latency_cloud_ms=cloud_latency,
            latency_local_ms=local_latency,
            electricity_monthly_usd=electricity_monthly,
            electricity_source=electricity_source,
            measured_wh_per_query=measured_wh,
        )
