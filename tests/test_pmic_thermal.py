"""Protect the rail-power boundary and integration of short request windows."""

import pytest

from scripts.pmic_thermal import integrate, parse_pmic


def test_pmic_pairs_rails_without_inventing_supply_current():
    data = parse_pmic("""VDD_CORE_A current(7)=2.0A
VDD_CORE_V volt(15)=0.9V
0V8_SW_A current(6)=0.5A
0V8_SW_V volt(14)=0.8V
1V1_SYS_A current(5)=0.2A
1V1_SYS_V volt(13)=1.1V
EXT5V_V volt(24)=5.1V
BATT_V volt(25)=0.0V""")
    assert data["monitored_rail_watts"] == pytest.approx(2.42)
    assert data["supply_voltage"] == 5.1
    assert "EXT5V" not in data["rail_watts"]


def test_request_energy_interpolates_both_boundaries():
    samples = [
        {"monotonic_ns": 0, "monitored_rail_watts": 1.0},
        {"monotonic_ns": 2_000_000_000, "monitored_rail_watts": 3.0},
    ]
    assert integrate(samples, 500_000_000, 1_500_000_000) == pytest.approx(2.0)


@pytest.mark.parametrize("begin,end", [(-1, 1_000_000_000), (0, 3_000_000_000), (1, 1)])
def test_missing_coverage_is_not_extrapolated(begin, end):
    samples = [
        {"monotonic_ns": 0, "monitored_rail_watts": 2.0},
        {"monotonic_ns": 2_000_000_000, "monitored_rail_watts": 2.0},
    ]
    with pytest.raises(ValueError):
        integrate(samples, begin, end)


def test_long_sensor_gap_rejects_energy_estimate():
    samples = [
        {"monotonic_ns": 0, "monitored_rail_watts": 2.0},
        {"monotonic_ns": 4_000_000_000, "monitored_rail_watts": 2.0},
    ]
    with pytest.raises(ValueError, match="gap"):
        integrate(samples, 1, 3_000_000_000)
