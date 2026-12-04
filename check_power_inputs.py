"""Diagnose zero FTT-P market shares in the first simulated year (2023).

Run from the FTT_StandAlone folder:
    python check_power_inputs.py            # checks Inputs/S0/FTT-P
    python check_power_inputs.py S1         # also compares S1 against S0
"""
import sys
from pathlib import Path
import pandas as pd

base = Path("Inputs/S0/FTT-P")
LAST_HIST = "2022"


def load(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"RTI": str})


mewg = load(base / "MEWG.csv")
mwlo = load(base / "MWLO.csv")

gen = mewg.groupby("RTI", sort=False)[LAST_HIST].apply(lambda s: pd.to_numeric(s, errors="coerce").sum())
n_lo = mwlo.groupby("RTI", sort=False)[LAST_HIST].apply(lambda s: (pd.to_numeric(s, errors="coerce") > 0).sum())
dem = None
try:
    mewdx = load(base / "MEWDX.csv")
    dem = pd.to_numeric(mewdx["2023"], errors="coerce").groupby(mewdx["RTI"], sort=False).sum()
except Exception:
    pass

out = pd.DataFrame({"gen_2022_GWh": gen, "techs_with_MWLO>0": n_lo})
if dem is not None:
    out["MEWDX_2023"] = dem
bad = out[(out["gen_2022_GWh"] <= 0) | (out["techs_with_MWLO>0"] == 0)]
print(f"Regions in MEWG: {len(out)}")
print(f"Regions with zero 2022 generation or no load factors: {len(bad)}")
print(bad.to_string())

# MEWG rows per region (should be the same number of technologies everywhere)
print("\nRows per region in MEWG:", sorted(mewg.groupby("RTI").size().unique()))
print("Rows per region in MWLO:", sorted(mwlo.groupby("RTI").size().unique()))

# Scenario comparison: any FTT-P file in the scenario whose regions differ from S0
if len(sys.argv) > 1:
    scen = Path("Inputs") / sys.argv[1] / "FTT-P"
    for f in sorted(scen.glob("*.csv")):
        s, b = load(f), load(base / f.name)
        print(f"\n{f.name}: scenario rows={len(s)}, S0 rows={len(b)}, "
              f"regions={s['RTI'].nunique()} vs {b['RTI'].nunique()}")
