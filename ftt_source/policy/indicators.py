"""
Policy indicators: how a policy scenario differs from the baseline for a chosen set of countries.

All functions take the ``results`` dictionary written by ``service.run_model`` (``results[scenario][variable]``
arrays, countries on the first axis, time on the last) and the positions of the countries to include. They
return pandas objects, so the same numbers feed the interface, a download or another front end.
"""
import re

import numpy as np
import pandas as pd

KTOE_TO_PJ = 0.041868


def _sel(results, scenario, variable, countries):
    """Array of one variable restricted to the chosen countries."""
    try:
        arr = np.asarray(results[scenario][variable], dtype=float)[list(countries)]
    except KeyError:
        raise KeyError(f"Variable {variable} is not in the results of scenario {scenario}. "
                       "Run the Power and Transport modules to get all indicators.") from None
    # Some variables carry an extra length-1 axis (countries, technology, 1, time). Always return
    # (countries, technology, time) so every indicator reduces to one value per year.
    return arr.reshape(arr.shape[0], -1, arr.shape[-1])


def _weighted(cost, weight):
    """Weighted average over all axes but the last (time); 0 where the weight is 0."""
    num = (cost * weight).reshape(-1, cost.shape[-1]).sum(axis=0)
    den = weight.reshape(-1, weight.shape[-1]).sum(axis=0)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


# Each indicator: (id, panel, label, unit, function(results, scenario, countries, carriers) -> 1-D array over time)
def _power_co2(r, s, c, k):          return _sel(r, s, "MEWE", c).sum(axis=(0, 1))
def _transport_co2(r, s, c, k):      return _sel(r, s, "TEWE", c).sum(axis=(0, 1))
def _total_co2(r, s, c, k):          return _power_co2(r, s, c, k) + _transport_co2(r, s, c, k)
def _generation(r, s, c, k):         return _sel(r, s, "MEWG", c).sum(axis=(0, 1)) / 1000.0
def _power_fuel(r, s, c, k):         return _sel(r, s, "MEPD", c).sum(axis=(0, 1))
def _transport_fuel(r, s, c, k):     return _sel(r, s, "TJEF", c).sum(axis=(0, 1)) * KTOE_TO_PJ
def _transport_elec(r, s, c, k):
    i = [n for n, name in enumerate(k) if "electric" in name.lower()][0]
    return _sel(r, s, "TJEF", c)[:, i, :].sum(axis=0) * KTOE_TO_PJ
def _power_cost(r, s, c, k):         return _weighted(_sel(r, s, "MECC incl CO2", c), _sel(r, s, "MEWG", c))
def _transport_cost(r, s, c, k):     return _weighted(_sel(r, s, "TETC", c), _sel(r, s, "TEWK", c))
def _power_invest(r, s, c, k):       return _sel(r, s, "MWIY", c).sum(axis=(0, 1)) / 1000.0
def _vehicle_invest(r, s, c, k):     return _sel(r, s, "TWIY", c).sum(axis=(0, 1)) / 1e6


INDICATORS = [
    ("co2_total", "Emissions", "Power and transport CO2", "MtCO2/y", _total_co2),
    ("co2_power", "Emissions", "Power CO2", "MtCO2/y", _power_co2),
    ("co2_transport", "Emissions", "Transport CO2", "MtCO2/y", _transport_co2),
    ("generation", "Fuel and electricity use", "Electricity generation", "TWh/y", _generation),
    ("power_fuel", "Fuel and electricity use", "Primary energy used for power generation (all resources)", "PJ/y", _power_fuel),
    ("transport_fuel", "Fuel and electricity use", "Transport fuel use, all carriers", "PJ/y", _transport_fuel),
    ("transport_elec", "Fuel and electricity use", "Transport electricity use", "PJ/y", _transport_elec),
    ("power_cost", "Costs", "Average cost of power generation (generation-weighted, incl. carbon price)", "USD(2023)/MWh", _power_cost),
    ("transport_cost", "Costs", "Average cost of transport (fleet-weighted, with taxes)", "USD(2022)/pkm", _transport_cost),
    ("power_invest", "Costs", "Yearly investment in power", "bn USD(2023)/y", _power_invest),
    ("vehicle_invest", "Costs", "Yearly investment in private vehicles", "bn USD(2022)/y", _vehicle_invest),
]
PANELS = list(dict.fromkeys(i[1] for i in INDICATORS)) + ["Technology shares"]


def indicators_in(panel):
    return [i for i in INDICATORS if i[1] == panel]


def indicator_series(results, scenario, baseline, countries, carriers, indicator_id, start_year):
    """Baseline and policy values per year for one indicator, summed or averaged over the countries."""
    _, _, label, unit, fn = next(i for i in INDICATORS if i[0] == indicator_id)
    base, pol = fn(results, baseline, countries, carriers), fn(results, scenario, countries, carriers)
    years = np.arange(start_year, start_year + len(base))
    df = pd.DataFrame({"baseline": base, "policy": pol}, index=pd.Index(years, name="year"))
    df["change"] = df["policy"] - df["baseline"]
    df["change_pct"] = np.where(df["baseline"] != 0, 100.0 * df["change"] / df["baseline"].replace(0, np.nan), np.nan)
    df.attrs.update(label=label, unit=unit)
    return df


def summary_table(results, scenario, baseline, countries, carriers, start_year, years):
    """One row per indicator and year: baseline, policy, change and change in %."""
    rows = []
    for ind_id, panel, label, unit, _ in INDICATORS:
        try:
            df = indicator_series(results, scenario, baseline, countries, carriers, ind_id, start_year)
        except KeyError:
            continue
        for y in years:
            if y in df.index:
                r = df.loc[y]
                rows.append({"panel": panel, "indicator": label, "unit": unit, "year": int(y),
                             "baseline": r.baseline, "policy": r.policy, "change": r.change, "change_pct": r.change_pct})
    return pd.DataFrame(rows)


def _group_vehicle(name):
    """'19 Electric Mid' -> 'Electric', '4 Adv Petrol Econ' -> 'Petrol' (size and 'Adv' dropped)."""
    name = re.sub(r"^\d+\s+", "", name)
    name = re.sub(r"\s+(Econ|Mid|Lux)$", "", name)
    return re.sub(r"^Adv\s+", "", name)


def technology_shares(results, scenario, baseline, countries, power_techs, vehicle_types, start_year, year):
    """Share of power capacity and of the car fleet by technology in one year, baseline against policy.

    Shares are capacity- or fleet-weighted over the chosen countries. Vehicle sizes are summed.
    """
    rows = []
    for sector, var, names, group in [("Power", "MEWK", power_techs, lambda n: re.sub(r"^\d+\s+", "", n)),
                                      ("Transport", "TEWK", vehicle_types, _group_vehicle)]:
        out = {}
        for tag, scen in (("baseline", baseline), ("policy", scenario)):
            arr = _sel(results, scen, var, countries)
            t = year - start_year
            if not 0 <= t < arr.shape[-1]:
                raise ValueError(f"Year {year} is outside the results ({start_year}-{start_year + arr.shape[-1] - 1}).")
            level = arr[:, :, t].sum(axis=0)
            total = level.sum()
            sh = pd.Series(level / total if total > 0 else level * 0.0, index=names)
            out[tag] = sh.groupby(group).sum()
        df = pd.DataFrame(out).fillna(0.0)
        df["change_pp"] = 100.0 * (df["policy"] - df["baseline"])
        df.insert(0, "sector", sector)
        rows.append(df.rename_axis("technology").reset_index())
    res = pd.concat(rows, ignore_index=True)
    return res[(res.baseline > 0.001) | (res.policy > 0.001)].reset_index(drop=True)


def _value_at(df, year):
    return df.loc[year] if year in df.index else None


def country_table(results, scenario, baseline, countries, names, carriers, start_year, year, indicator_id):
    """One row per country for one indicator and year: baseline, policy, change and change in %.

    ``countries`` are positions in the results, ``names`` the matching country labels.
    """
    rows = []
    for pos, name in zip(countries, names):
        df = indicator_series(results, scenario, baseline, [pos], carriers, indicator_id, start_year)
        r = _value_at(df, year)
        if r is None:
            raise ValueError(f"Year {year} is outside the results.")
        rows.append({"country": name, "baseline": r.baseline, "policy": r.policy, "change": r.change,
                     "change_pct": r.change_pct})
    return pd.DataFrame(rows)


def scenario_comparison(results, scenarios, baseline, countries, carriers, start_year, year):
    """Change against the baseline in one year: one row per indicator, one column per scenario."""
    rows = []
    for ind_id, panel, label, unit, _ in INDICATORS:
        row = {"indicator": label, "unit": unit}
        ok = False
        for scen in scenarios:
            try:
                df = indicator_series(results, scen, baseline, countries, carriers, ind_id, start_year)
            except KeyError:
                continue
            r = _value_at(df, year)
            if r is None:
                continue
            row["baseline"] = r.baseline
            row[scen] = r.change
            row[f"{scen} (%)"] = r.change_pct
            ok = True
        if ok:
            rows.append(row)
    return pd.DataFrame(rows)
