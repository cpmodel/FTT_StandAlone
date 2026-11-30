"""
Write a policy package as a scenario input folder.

A package is a dictionary::

    {"name": "S1", "base": "S0", "description": "...",
     "policies": [
        {"lever": "carbon_price", "countries": ["Germany", "Poland"], "start": 2026, "end": 2050,
         "value": 100, "mode": "set", "phase_in": 5},
        {"lever": "tech_subsidy", "countries": ["Brazil"], "technologies": ["Solar PV"],
         "start": 2026, "end": 2040, "value": -0.3},
        {"lever": "ev_mandate", "countries": ["India"], "start": 2028, "end": 2035, "value": 0.6},
     ]}

``mode``: ``set`` (default) replaces the value, ``add`` adds to it, ``multiply`` scales it. ``phase_in`` (years)
ramps the effect up linearly from the start year. Only the files that policies touch are written; the model
inherits all other inputs from the base scenario.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ftt_source.paths import get_inputs_path
from ftt_source.policy.levers import get_lever

MODES = ("set", "add", "multiply")


def _strip_index(label):
    return re.sub(r"^\s*\d+\s+", "", str(label)).strip()


def _keys(label):
    """All the ways a classification label can be written: full title, name without number, short code."""
    full = str(label).strip()
    name = _strip_index(full)
    keys = {full.casefold(), name.casefold(), re.sub(r"\s*\([^)]*\)\s*$", "", name).casefold()}
    m = re.search(r"\(([^)]+)\)\s*$", name)
    if m:
        keys.add(m.group(1).casefold())
    return {k for k in keys if k}


def _resolve(requested, labels, what):
    """Map the requested names to the exact labels, accepting full title, plain name or short code."""
    index = {}
    for label in labels:
        for k in _keys(label):
            index.setdefault(k, []).append(label)
    out, missing = [], []
    for item in requested:
        hit = index.get(str(item).strip().casefold())
        if not hit:
            missing.append(item)
        else:
            out.extend(l for l in hit if l not in out)
    if missing:
        raise ValueError(f"Unknown {what}: {', '.join(map(str, missing))}")
    return out


def resolve_countries(requested, rti_labels):
    """Return the exact RTI labels for the requested countries (title, plain name or short code)."""
    return _resolve(requested, list(dict.fromkeys(rti_labels)), "country")


def _year_weights(columns, start, end, phase_in):
    """Weight in [0, 1] for every year column: 0 outside start..end, ramping up over ``phase_in`` years."""
    years = np.array([int(c) for c in columns])
    w = ((years >= start) & (years <= end)).astype(float)
    if phase_in and phase_in > 0:
        w *= np.clip((years - start + 1) / float(phase_in), 0.0, 1.0)
    return w


def _read(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"RTI": str})


def _apply_series(df, lever, pol, countries):
    year_cols = [c for c in df.columns if re.fullmatch(r"\d{4}", str(c))]
    df[year_cols] = df[year_cols].astype(float)
    mask = df["RTI"].isin(countries)
    if lever.kind == "series_tech":
        techs = pol.get("technologies")
        if techs:
            tech_labels = list(dict.fromkeys(df[lever.tech_column]))
            mask &= df[lever.tech_column].isin(_resolve(techs, tech_labels, "technology"))
    w = _year_weights(year_cols, pol["start"], pol["end"], pol.get("phase_in", 0))
    value, mode = float(pol["value"]), pol.get("mode", "set")
    block = df.loc[mask, year_cols].to_numpy(float)
    if mode == "set":
        new = block * (1 - w) + value * w
    elif mode == "add":
        new = block + value * w
    else:
        new = block * (1 + (value - 1) * w)
    df.loc[mask, year_cols] = new
    return int(mask.sum())


def _apply_mandate(df, pol, countries):
    mask = df["RTI"].isin(countries)
    strength = [c for c in df.columns if "strength" in str(c)][0]
    df[strength] = df[strength].astype(float)
    df.loc[mask, "start_year"] = int(pol["start"])
    df.loc[mask, "end_year"] = int(pol["end"])
    df.loc[mask, strength] = float(pol["value"])
    return int(mask.sum())


def write_scenario(package, inputs_path=None, overwrite=True):
    """Write the package into ``Inputs/<name>/`` and return that folder.

    A summary is saved in ``policy_package.json``. A folder that does not hold that file was made by hand and is never overwritten.
    """
    name, base = package["name"], package.get("base", "S0")
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", name) or name == base:
        raise ValueError("Scenario name must use letters, digits, _ or - and differ from the base scenario.")
    root = Path(inputs_path) if inputs_path else Path(get_inputs_path())
    target = root / name
    if target.exists():
        if not (target / "policy_package.json").is_file():
            raise FileExistsError(f"Scenario folder {name} already exists and was not created from a policy package, "
                                  "so it is left untouched. Choose another name.")
        if not overwrite:
            raise FileExistsError(f"Scenario {name} already exists.")
        for old in target.rglob("*.csv"):
            old.unlink()

    written = {}      # (module, file) -> DataFrame, so policies on the same file accumulate
    touched = []
    for pol in package["policies"]:
        lever = get_lever(pol["lever"])
        if pol.get("mode", "set") not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if int(pol["end"]) < int(pol["start"]):
            raise ValueError(f"{lever.label}: end year is before start year")
        key = (lever.module, lever.file)
        if key not in written:
            src = root / base / lever.module / f"{lever.file}.csv"
            if not src.is_file():
                raise FileNotFoundError(f"Base input not found: {src}")
            written[key] = _read(src)
        df = written[key]
        countries = resolve_countries(pol["countries"], df["RTI"])
        rows = (_apply_mandate(df, pol, countries) if lever.kind == "mandate"
                else _apply_series(df, lever, pol, countries))
        if rows == 0:
            raise ValueError(f"{lever.label}: no rows matched (check countries and technologies)")
        touched.append({"lever": lever.id, "file": f"{lever.module}/{lever.file}.csv",
                        "countries": len(countries), "rows": rows})

    for (module, file), df in written.items():
        out = target / module
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"{file}.csv", index=False)
    with open(target / "policy_package.json", "w", encoding="utf-8") as f:
        json.dump({"package": package, "files_written": touched}, f, indent=2)
    return target
