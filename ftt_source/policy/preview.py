"""Show what a policy would replace in the baseline (S0), before the scenario is written.

``preview_policy`` applies the policy to a copy of the S0 file and compares the value in the last policy year
with what S0 holds. ``policy_warnings`` turns that into readable warnings, for instance when "set to value"
would lower a carbon price that S0 already has.
"""
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ftt_source.paths import get_inputs_path
from ftt_source.policy.levers import get_lever
from ftt_source.policy.scenario_writer import _apply_mandate, _apply_series, _read, _resolve

TOLERANCE = 1e-9


@lru_cache(maxsize=16)
def _s0_file(path, mtime):
    return _read(path)


def _load_s0(lever, inputs_path=None):
    root = Path(inputs_path) if inputs_path else Path(get_inputs_path())
    path = root / "S0" / lever.module / f"{lever.file}.csv"
    return _s0_file(str(path), path.stat().st_mtime).copy()


def preview_policy(policy, inputs_path=None):
    """Table with one row per country: value in S0 and value with the policy (in the last policy year).

    Technology-specific levers are averaged over the chosen technologies. Mandates report the strength.
    """
    from ftt_source.policy.scenario_writer import resolve_countries
    lever = get_lever(policy["lever"])
    df = _load_s0(lever, inputs_path).copy()
    labels = list(dict.fromkeys(df["RTI"]))
    countries = resolve_countries(policy["countries"], labels)
    new = df.copy()
    if lever.kind == "mandate":
        _apply_mandate(new, policy, countries)
        col = [c for c in df.columns if "strength" in str(c)][0]
        rows = [{"country": c,
                 "s0": float(df.loc[df.RTI == c, col].astype(float).iloc[0]),
                 "with_policy": float(new.loc[new.RTI == c, col].astype(float).iloc[0])} for c in countries]
        return pd.DataFrame(rows)

    _apply_series(new, lever, policy, countries)
    year_cols = [c for c in df.columns if re.fullmatch(r"\d{4}", str(c))]
    year = str(min(int(policy["end"]), int(year_cols[-1])))
    mask = df["RTI"].isin(countries)
    if lever.kind == "series_tech" and policy.get("technologies"):
        tech_labels = list(dict.fromkeys(df[lever.tech_column]))
        mask &= df[lever.tech_column].isin(_resolve(policy["technologies"], tech_labels, "technology"))
    old_v = df.loc[mask, year].astype(float).groupby(df.loc[mask, "RTI"], sort=False).mean()
    new_v = new.loc[mask, year].astype(float).groupby(new.loc[mask, "RTI"], sort=False).mean()
    out = pd.DataFrame({"country": old_v.index, "s0": old_v.values, "with_policy": new_v.values})
    out.attrs["year"] = int(year)
    return out


def policy_warnings(policy, inputs_path=None):
    """List of warning strings (empty when the policy only adds to what S0 has)."""
    lever = get_lever(policy["lever"])
    try:
        table = preview_policy(policy, inputs_path)
    except (KeyError, ValueError, FileNotFoundError):
        return []
    year = table.attrs.get("year")
    when = f" in {year}" if year else ""
    out = []
    for r in table.itertuples():
        if abs(r.with_policy - r.s0) <= TOLERANCE:
            if abs(r.s0 - lever.no_policy_value) > TOLERANCE:
                out.append(f"{_short(r.country)}: S0 already has {r.s0:g}{when}; the policy changes nothing here.")
            continue
        if abs(r.s0 - lever.no_policy_value) <= TOLERANCE:
            continue          # replacing 'no policy': nothing is lost
        weaker = lever.stronger is not None and (r.with_policy - r.s0) * lever.stronger < 0
        if policy.get("mode", "set") != "set" and not weaker:
            continue          # 'add' and 'multiply' build on S0 on purpose
        verb = "WEAKENS" if weaker else "replaces"
        out.append(f"{_short(r.country)}: S0 has {r.s0:g}{when}; this policy {verb} it with {r.with_policy:g}. "
                   "Use 'Add to existing' to build on S0.")
    return out


def _short(label):
    return re.sub(r"^\d+\s+", "", str(label))
