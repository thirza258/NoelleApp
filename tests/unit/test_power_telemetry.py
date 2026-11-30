"""Power/energy telemetry: nvidia-smi parsing, RAPL counters, estimated fallback, cost advisor feed."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from noelle.providers.base import TelemetryRecord
from noelle.runtime import power
from noelle.services.cost_advisor import DecisionAdvisor, EnergyProfile, LocalHardwareParams


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeSmi:
    """Stands in for ``subprocess.run`` when calling nvidia-smi."""

    def __init__(self, outputs: list[str], returncode: int = 0) -> None:
        self.outputs = list(outputs)
        self.returncode = returncode
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> SimpleNamespace:
        self.calls.append(list(argv))
        assert kwargs.get("timeout"), "nvidia-smi must be called with a timeout"
        text = self.outputs.pop(0) if self.outputs else ""
        return SimpleNamespace(returncode=self.returncode, stdout=text, stderr="")


# ------------------------------------------------------------------- nvidia-smi
def test_parse_nvidia_smi_power_handles_multi_gpu_and_unsupported() -> None:
    text = "45.20\n[N/A]\n 130.5 \n[Not Supported]\n\n"
    assert power.parse_nvidia_smi_power(text) == [45.2, 130.5]
    assert power.parse_nvidia_smi_power("") == []
    assert power.parse_nvidia_smi_power("garbage, 12\n") == []


def test_nvidia_reader_sums_gpus_and_caches_for_ttl() -> None:
    clock = FakeClock()
    smi = FakeSmi(["100.0\n50.5\n", "80.0\n20.0\n"])
    reader = power.NvidiaSmiReader(run=smi, which=lambda _name: "/usr/bin/nvidia-smi", ttl_s=1.0, clock=clock)
    assert reader.read_watts() == pytest.approx(150.5)
    assert smi.calls[0][0] == "/usr/bin/nvidia-smi"
    assert smi.calls[0][1:] == list(power.NVIDIA_SMI_ARGS)
    clock.advance(0.5)
    assert reader.read_watts() == pytest.approx(150.5)  # cached: no second process
    assert len(smi.calls) == 1
    clock.advance(1.0)
    assert reader.read_watts() == pytest.approx(100.0)
    assert len(smi.calls) == 2


def test_nvidia_reader_absent_or_failing_is_unavailable() -> None:
    smi = FakeSmi(["12.0\n"])
    missing = power.NvidiaSmiReader(run=smi, which=lambda _name: None)
    assert missing.read_watts() is None
    assert smi.calls == []  # never spawned without the executable

    failing = FakeSmi(["NVIDIA-SMI has failed"], returncode=9)
    reader = power.NvidiaSmiReader(run=failing, which=lambda _name: "nvidia-smi")
    assert reader.read_watts() is None
    assert reader.read_watts() is None
    assert len(failing.calls) == 1  # disabled after a failed first probe


# ------------------------------------------------------------------------ RAPL
def _zone(root: Path, name: str, energy: int | None, max_range: int = 0) -> Path:
    zone = root / name
    zone.mkdir(parents=True)
    if energy is None:
        (zone / "energy_uj").mkdir()  # unreadable counter (reading a directory raises OSError)
    else:
        (zone / "energy_uj").write_text(f"{energy}\n", encoding="ascii")
    if max_range:
        (zone / "max_energy_range_uj").write_text(f"{max_range}\n", encoding="ascii")
    return zone


@pytest.mark.skipif(sys.platform == "win32", reason="Linux sysfs RAPL directory names with colons are not valid Windows filenames")
def test_rapl_discovery_reads_top_level_zones_only(tmp_path: Path) -> None:
    _zone(tmp_path, "intel-rapl:0", 1_000_000, 2_000_000)
    _zone(tmp_path, "intel-rapl:0:0", 500_000)        # core sub-zone: already inside package 0
    _zone(tmp_path, "intel-rapl-mmio:0", 1_000_000)   # MMIO mirror of package 0
    _zone(tmp_path, "intel-rapl:1", 10, 2_000_000)
    _zone(tmp_path, "intel-rapl:2", None)             # root-only counter
    zones = power.discover_rapl_zones(tmp_path)
    assert [z.name for z in zones] == ["intel-rapl:0", "intel-rapl:1"]
    assert zones[0].max_range_uj == 2_000_000
    assert power.discover_rapl_zones(tmp_path / "missing") == []


def test_rapl_delta_handles_wraparound(tmp_path: Path) -> None:
    zones = [power.RaplZone("intel-rapl:0", tmp_path / "a", 2_000_000),
             power.RaplZone("intel-rapl:1", tmp_path / "b", 0)]
    before = {"intel-rapl:0": 1_900_000, "intel-rapl:1": 5_000}
    after = {"intel-rapl:0": 100_000, "intel-rapl:1": 6_000}
    assert power.rapl_delta_uj(before, after, zones) == 200_000 + 1_000


@pytest.mark.skipif(sys.platform == "win32", reason="Linux sysfs RAPL directory names with colons are not valid Windows filenames")
def test_monitor_measures_with_rapl_counters(tmp_path: Path) -> None:
    zone = _zone(tmp_path, "intel-rapl:0", 1_000_000, 10**9)
    clock = FakeClock()
    monitor = power.PowerMonitor(nvidia=None, rapl=power.RaplReader(tmp_path), clock=clock, estimate_watts=99)
    assert monitor.methods() == ("rapl",)
    meter = monitor.start()
    clock.advance(2.0)
    (zone / "energy_uj").write_text("31000000\n", encoding="ascii")  # +30 J
    sample = meter.stop()
    assert sample.source == power.MEASURED
    assert sample.methods == ("rapl",)
    assert sample.energy_wh == pytest.approx(30.0 / 3600.0)
    assert sample.power_w == pytest.approx(15.0)
    assert meter.stop() is sample  # idempotent


@pytest.mark.skipif(sys.platform == "win32", reason="Linux sysfs RAPL directory names with colons are not valid Windows filenames")
def test_monitor_sums_gpu_and_cpu(tmp_path: Path) -> None:
    zone = _zone(tmp_path, "intel-rapl:0", 0, 10**9)
    clock = FakeClock()
    smi = FakeSmi(["100\n", "200\n"])
    gpu = power.NvidiaSmiReader(run=smi, which=lambda _n: "nvidia-smi", ttl_s=0.1, clock=clock)
    monitor = power.PowerMonitor(nvidia=gpu, rapl=power.RaplReader(tmp_path), clock=clock)
    with monitor.measure() as meter:
        clock.advance(10.0)
        (zone / "energy_uj").write_text("500000000\n", encoding="ascii")  # +500 J CPU
    sample = meter.sample
    assert sample is not None and sample.source == power.MEASURED
    assert set(sample.methods) == {"nvidia-smi", "rapl"}
    # GPU: mean(100, 200) W x 10 s = 1500 J; CPU 500 J -> 2000 J
    assert sample.joules == pytest.approx(2000.0)


def test_estimated_fallback_is_labelled() -> None:
    clock = FakeClock()
    monitor = power.PowerMonitor(nvidia=None, rapl=None, clock=clock, estimate_watts=100.0)
    assert monitor.methods() == ()
    assert monitor.source == power.ESTIMATED
    assert "Estimated" in monitor.describe()
    meter = monitor.start()
    clock.advance(36.0)
    sample = meter.stop()
    assert sample.source == power.ESTIMATED
    assert sample.energy_wh == pytest.approx(1.0)
    assert sample.power_w == pytest.approx(100.0)
    assert monitor.estimate(72.0).energy_wh == pytest.approx(2.0)


def test_disabled_monitor_reports_nothing() -> None:
    monitor = power.PowerMonitor(enabled=False, nvidia=None, rapl=None)
    sample = monitor.start().stop()
    assert sample.source == "" and sample.energy_wh == 0.0
    assert monitor.estimate(10).source == ""


def test_monitor_from_settings_reads_power_keys() -> None:
    settings = {"power.estimate_watts": 65, "power.nvidia_smi": False, "power.rapl": False}
    fake = SimpleNamespace(get=lambda key, default=None: settings.get(key, default))
    monitor = power.PowerMonitor.from_settings(fake)
    assert monitor.estimate_watts == 65.0
    assert monitor.nvidia is None and monitor.rapl is None
    assert monitor.enabled is True


def test_sample_aggregation_and_telemetry_fields() -> None:
    a = power.EnergySample(0.5, 100.0, 18.0, power.MEASURED, ("rapl",))
    b = power.EnergySample(0.25, 50.0, 18.0, power.ESTIMATED, ("estimate",))
    total = power.sum_samples([a, b, power.EMPTY_SAMPLE])
    assert total.energy_wh == pytest.approx(0.75)
    assert total.source == power.MIXED
    assert power.combine_sources(["measured", "", "measured"]) == "measured"
    assert power.combine_sources([]) == ""

    record = TelemetryRecord(latency_ms=10.0)
    assert (record.energy_wh, record.power_w, record.power_source) == (0.0, 0.0, "")
    a.apply_to(record)
    data = record.to_dict()
    assert data["energy_wh"] == 0.5 and data["power_w"] == 100.0 and data["power_source"] == "measured"
    assert data["latency_ms"] == 10.0  # existing keys unchanged
    assert data["cost_known"] is True and TelemetryRecord(latency_ms=1, cost_known=False).to_dict()["cost_known"] is False


# ---------------------------------------------------------------- cost advisor
def test_cost_advisor_uses_measured_energy_only() -> None:
    params = LocalHardwareParams(hardware_cost_usd=2400.0, amortization_months=24, power_draw_watts=450.0,
                                 electricity_kwh_cost=0.20, active_hours_per_day=8.0)
    advisor = DecisionAdvisor(params)
    static = advisor.evaluate(250_000)
    assert static.electricity_source == "estimated"
    assert static.local_monthly_cost_usd == pytest.approx(params.total_monthly_cost_usd)

    estimated = advisor.evaluate(250_000, energy=EnergyProfile(energy_wh=5.0, executions=100, source="estimated"))
    assert estimated.electricity_source == "estimated"
    assert estimated.local_monthly_cost_usd == static.local_monthly_cost_usd

    measured = EnergyProfile(energy_wh=2.0, executions=1000, duration_s=60.0, source="measured")
    result = advisor.evaluate(250_000, energy=measured)
    # 2 Wh / 1000 queries = 0.002 Wh/query -> 500 Wh/month -> 0.5 kWh x $0.20 = $0.10
    assert result.electricity_source == "measured"
    assert result.measured_wh_per_query == pytest.approx(0.002)
    assert result.electricity_monthly_usd == pytest.approx(0.10)
    assert result.local_monthly_cost_usd == pytest.approx(100.0 + 0.10)
    assert result.to_dict()["electricity_source"] == "measured"
    assert measured.average_power_w == pytest.approx(120.0)


def test_energy_profile_from_telemetry_and_settings() -> None:
    records = [TelemetryRecord(latency_ms=1000.0, energy_wh=0.1, power_w=360.0, power_source="measured"),
               {"latency_ms": 2000.0, "energy_wh": 0.2, "power_source": "measured"},
               TelemetryRecord(latency_ms=5.0)]  # cloud node: no power accounting
    profile = EnergyProfile.from_telemetry(records)
    assert profile.executions == 2
    assert profile.energy_wh == pytest.approx(0.3)
    assert profile.duration_s == pytest.approx(3.0)
    assert profile.measured

    settings = {"cost.electricity_kwh_usd": 0.3, "cost.power_draw_watts": "120"}
    params = LocalHardwareParams.from_settings(SimpleNamespace(get=lambda k, d=None: settings.get(k, d)))
    assert params.electricity_kwh_cost == 0.3 and params.power_draw_watts == 120.0
    assert params.hardware_cost_usd == LocalHardwareParams().hardware_cost_usd
    assert params.electricity_cost_usd(1000.0) == pytest.approx(0.3)
