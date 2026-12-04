"""Tests for the policy indicator calculations, using a small synthetic results dictionary."""
import numpy as np
import pytest

from ftt_source.policy import indicators as ind

CARRIERS = ["1 Coal", "2 Electricity"]
POWER = ["1 Coal", "2 Solar PV"]
VEHICLES = ["1 Petrol Econ", "2 Petrol Mid", "3 Electric Econ", "4 Adv Petrol Lux"]
T = 3  # years: 2020, 2021, 2022


def make(scale=1.0):
    r = {
        "MEWE": np.ones((2, 2, T)) * scale,                      # 2 countries x 2 technologies
        "TEWE": np.ones((2, 4, T)) * 2 * scale,
        "MEWG": np.ones((2, 2, T)) * 1000,                       # GWh
        "MEWD": np.ones((2, 3, T)),
        "MEPD": np.ones((2, 3, T)) * 10 * scale,
        "TJEF": np.ones((2, 2, T)) * 100,                        # ktoe: coal, electricity
        "MECC incl CO2": np.stack([np.full((2, T), 50.0), np.full((2, T), 100.0)], axis=1) * scale,
        "TETC": np.ones((2, 4, T)),
        "TEWK": np.ones((2, 4, T)),
        "MWIY": np.ones((2, 2, T)) * 1000,
        "TWIY": np.ones((2, 4, T)) * 1e6,
        "MEWK": np.stack([np.full((2, T), 1.0), np.full((2, T), 3.0 * scale)], axis=1),
    }
    r["TEWK"][:, 2, :] = 3.0 * scale                             # electric cars
    return r


RESULTS = {"S0": make(1.0), "S1": make(0.5)}


def test_sums_over_chosen_countries_only():
    one = ind.indicator_series(RESULTS, "S1", "S0", [0], CARRIERS, "co2_power", 2020)
    both = ind.indicator_series(RESULTS, "S1", "S0", [0, 1], CARRIERS, "co2_power", 2020)
    assert one.baseline.iloc[0] == 2 and both.baseline.iloc[0] == 4          # 2 techs x 1 each, per country
    assert both.policy.iloc[0] == 2 and both.change.iloc[0] == -2 and both.change_pct.iloc[0] == -50


def test_total_is_power_plus_transport_and_units_convert():
    tot = ind.indicator_series(RESULTS, "S0", "S0", [0, 1], CARRIERS, "co2_total", 2020)
    assert tot.baseline.iloc[0] == 4 + 16
    gen = ind.indicator_series(RESULTS, "S0", "S0", [0], CARRIERS, "generation", 2020)
    assert gen.baseline.iloc[0] == 2.0                                        # 2 x 1000 GWh = 2 TWh
    fuel = ind.indicator_series(RESULTS, "S0", "S0", [0], CARRIERS, "transport_fuel", 2020)
    assert fuel.baseline.iloc[0] == pytest.approx(200 * ind.KTOE_TO_PJ)
    elec = ind.indicator_series(RESULTS, "S0", "S0", [0], CARRIERS, "transport_elec", 2020)
    assert elec.baseline.iloc[0] == pytest.approx(100 * ind.KTOE_TO_PJ)


def test_costs_are_weighted_averages():
    cost = ind.indicator_series(RESULTS, "S0", "S0", [0, 1], CARRIERS, "power_cost", 2020)
    assert cost.baseline.iloc[0] == pytest.approx(75.0)                       # equal generation: mean of 50 and 100
    assert ind.indicator_series(RESULTS, "S0", "S0", [0], CARRIERS, "vehicle_invest", 2020).baseline.iloc[0] == 4.0


def test_years_follow_start_year():
    df = ind.indicator_series(RESULTS, "S1", "S0", [0], CARRIERS, "co2_power", 2020)
    assert list(df.index) == [2020, 2021, 2022]


def test_technology_shares_group_vehicle_sizes():
    df = ind.technology_shares(RESULTS, "S1", "S0", [0, 1], POWER, VEHICLES, 2020, 2021)
    tr = df[df.sector == "Transport"].set_index("technology")
    assert set(tr.index) == {"Petrol", "Electric"}                            # sizes and 'Adv' merged
    assert tr.loc["Electric", "baseline"] == pytest.approx(3 / 6) and tr.loc["Petrol", "baseline"] == pytest.approx(3 / 6)
    assert tr.loc["Electric", "policy"] == pytest.approx(1.5 / 4.5)
    pw = df[df.sector == "Power"].set_index("technology")
    assert pw.loc["Solar PV", "baseline"] == pytest.approx(0.75) and pw.baseline.sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="outside"):
        ind.technology_shares(RESULTS, "S1", "S0", [0], POWER, VEHICLES, 2020, 2050)


def test_missing_module_is_skipped_in_summary():
    r = {"S0": {k: v for k, v in make().items() if not k.startswith("T")}, "S1": {k: v for k, v in make().items() if not k.startswith("T")}}
    table = ind.summary_table(r, "S1", "S0", [0], CARRIERS, 2020, [2022])
    assert "Transport CO2" not in set(table.indicator) and "Power CO2" in set(table.indicator)
