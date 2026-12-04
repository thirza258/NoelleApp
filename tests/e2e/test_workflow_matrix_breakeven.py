"""Break-even math (cost_advisor) and the QPainter break-even chart in the Decision Advisor tab."""

from __future__ import annotations

import os
from typing import Any

import pytest

from noelle.app.ui.widgets.breakeven_chart import BreakEvenChart, _nice_step, format_count, format_money
from noelle.services.cost_advisor import (
    DAYS,
    VOLUME,
    DecisionAdvisor,
    EnergyProfile,
    LocalHardwareParams,
    break_even_days,
    break_even_monthly_queries,
    breakeven_curve,
    cost_per_query,
)

pytestmark = pytest.mark.e2e
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# ---------------------------------------------------------------- math
@pytest.mark.parametrize("queries", [50_000, 250_000, 2_000_000])
def test_helpers_reproduce_the_advisor_break_even_figures(queries: int) -> None:
    advisor = DecisionAdvisor(LocalHardwareParams())
    assessment = advisor.evaluate(queries, 1200, 350)
    per_query = cost_per_query("gpt-4o", 1200, 350)
    monthly = break_even_monthly_queries(advisor.hardware, per_query)
    assert monthly is not None and int(monthly / 30.0) == assessment.break_even_queries_per_day
    days = break_even_days(advisor.hardware, assessment.cloud_monthly_cost_usd, assessment.electricity_monthly_usd)
    assert days is not None and max(1.0, days) == pytest.approx(assessment.break_even_days)


def test_no_crossing_returns_none() -> None:
    hw = LocalHardwareParams()
    assert break_even_days(hw, cloud_monthly_usd=1.0) is None  # cloud cheaper than the electricity alone
    assert break_even_monthly_queries(hw, 0.0) is None
    expensive_power = LocalHardwareParams(electricity_kwh_cost=10.0)
    assert break_even_monthly_queries(expensive_power, 0.001, wh_per_query=1.0) is None


def test_volume_curve_crosses_where_costs_are_equal() -> None:
    advisor = DecisionAdvisor()
    curve = breakeven_curve(advisor, 250_000, 1200, 350, mode=VOLUME)
    assert curve.mode == VOLUME and curve.marker_x == 250_000
    assert curve.break_even_x is not None and curve.x[-1] >= 2 * curve.break_even_x
    assert curve.cloud[0] == 0.0 and curve.local[0] == pytest.approx(advisor.hardware.total_monthly_cost_usd)
    assert all(b >= a for a, b in zip(curve.cloud, curve.cloud[1:]))  # cumulative cost never falls
    per_query = cost_per_query("gpt-4o", 1200, 350)
    assert curve.break_even_cost == pytest.approx(per_query * curve.break_even_x)
    assert curve.break_even_cost == pytest.approx(advisor.hardware.total_monthly_cost_usd)
    signs = [c > l for c, l in zip(curve.cloud, curve.local)]
    assert signs[0] is False and signs[-1] is True


def test_days_curve_starts_at_the_hardware_price() -> None:
    advisor = DecisionAdvisor()
    curve = breakeven_curve(advisor, 250_000, mode=DAYS)
    assessment = advisor.evaluate(250_000)
    assert curve.mode == DAYS and curve.local[0] == advisor.hardware.hardware_cost_usd
    assert curve.break_even_x == pytest.approx(assessment.break_even_days)
    index = min(range(len(curve.x)), key=lambda i: abs(curve.x[i] - curve.break_even_x))
    assert abs(curve.cloud[index] - curve.local[index]) < curve.local[-1] * 0.1
    tiny = breakeven_curve(advisor, 10, mode=DAYS)
    assert tiny.break_even_x is None and tiny.x[-1] == advisor.hardware.amortization_months * 30


def test_measured_energy_makes_local_cost_grow_with_volume() -> None:
    advisor = DecisionAdvisor()
    energy = EnergyProfile(energy_wh=10.0, executions=100, source="measured")
    curve = breakeven_curve(advisor, 100_000, mode=VOLUME, energy=energy)
    assert curve.local[-1] > curve.local[0]
    per_query = cost_per_query("gpt-4o", 1200, 350)
    expected = advisor.hardware.monthly_amortization_usd / (per_query - advisor.hardware.electricity_cost_usd(0.1))
    assert curve.break_even_x == pytest.approx(expected)


# ---------------------------------------------------------------- chart
def test_formatters_and_tick_steps() -> None:
    assert format_money(2_450) == "$2.5k" and format_money(48.5) == "$48" and format_money(1.234) == "$1.23"
    assert format_count(8_200) == "8k" and format_count(2_500_000) == "2.5M"
    assert _nice_step(1000) == 250 and _nice_step(9) == 2.5 and _nice_step(0) == 1.0


def test_chart_constructs_and_paints_offscreen(qtbot: Any) -> None:
    chart = BreakEvenChart()
    qtbot.addWidget(chart)
    chart.resize(480, 260)
    assert chart.summary_text() == "No cost data."
    assert not chart.grab().isNull()  # empty state paints too

    chart.set_curve(breakeven_curve(DecisionAdvisor(), 250_000, mode=VOLUME))
    assert chart.summary_text().startswith("Break-even at about")
    assert chart.toolTip() == chart.summary_text() == chart.accessibleDescription()
    assert not chart.grab().isNull()
    point = chart.map_point(chart.curve.break_even_x, chart.curve.break_even_cost)
    assert chart.plot_rect().contains(point)

    chart.set_curve(breakeven_curve(DecisionAdvisor(), 250_000, mode=DAYS))
    assert "pays for itself" in chart.summary_text()
    chart.set_curve(breakeven_curve(DecisionAdvisor(), 10, mode=DAYS))
    assert "Cloud stays cheaper" in chart.summary_text()
    assert not chart.grab().isNull()


def test_decision_tab_shows_the_chart_and_follows_parameters(qapp: Any, qtbot: Any) -> None:
    from noelle.app import main as appmain
    from noelle.app.ui.pages.workflow_page import WorkflowPage

    ctx = appmain.build_context()
    ctx.settings.set("discovery.auto_refresh", False)
    page = WorkflowPage(ctx)
    qtbot.addWidget(page)
    page.show()
    page.tabs.setCurrentIndex(2)
    assert page.breakeven_chart.curve is not None and page.breakeven_chart.curve.mode == VOLUME

    page.queries_spin.setValue(250_000)  # PRD §9 acceptance workload
    assert page.breakeven_chart.curve.marker_x == 250_000
    assert "Break-even at about" in page.breakeven_summary.text()
    page.breakeven_mode.setCurrentIndex(page.breakeven_mode.findData(DAYS))
    assert page.breakeven_chart.curve.mode == DAYS
    assert "pays for itself" in page.breakeven_summary.text()
    assert "Dedicated Local Workstation" in page.decision_banner.text.text()
    assert not page.breakeven_chart.grab().isNull()
