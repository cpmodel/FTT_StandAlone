"""Tests for the policy scenario writer and the service layer (no model run needed)."""
import json

import pandas as pd
import pytest

from ftt_source import service
from ftt_source.policy import resolve_countries, write_scenario

RTI = ["1 Belgium (BE)", "2 Denmark (DK)", "3 Germany (DE)"]
YEARS = [str(y) for y in range(2020, 2031)]


@pytest.fixture
def inputs(tmp_path):
    (tmp_path / "S0" / "FTT-P").mkdir(parents=True)
    (tmp_path / "S0" / "FTT-Tr").mkdir(parents=True)
    pd.DataFrame({"RTI": RTI, **{y: 0 for y in YEARS}}).to_csv(tmp_path / "S0/FTT-P/CO2taxP.csv", index=False)
    techs = ["1 Nuclear", "2 Solar PV"]
    rows = [(r, t) for r in RTI for t in techs]
    df = pd.DataFrame(rows, columns=["RTI", "T2TI"])
    for y in YEARS:
        df[y] = 0.0
    df.to_csv(tmp_path / "S0/FTT-P/MEWT.csv", index=False)
    pd.DataFrame({"RTI": RTI, "start_year": 2026, "end_year": 2035, "max strength (0-1)": 0}).to_csv(
        tmp_path / "S0/FTT-Tr/EV mandate.csv", index=False)
    return tmp_path


def test_resolve_countries_accepts_title_name_and_code():
    assert resolve_countries(["Germany", "dk", "1 Belgium (BE)"], RTI) == ["3 Germany (DE)", "2 Denmark (DK)", "1 Belgium (BE)"]
    with pytest.raises(ValueError, match="Atlantis"):
        resolve_countries(["Atlantis"], RTI)


def test_carbon_price_only_changes_chosen_countries_and_years(inputs):
    pkg = {"name": "S1", "policies": [{"lever": "carbon_price", "countries": ["Germany"], "start": 2025, "end": 2028, "value": 100}]}
    folder = write_scenario(pkg, inputs_path=inputs)
    out = pd.read_csv(folder / "FTT-P/CO2taxP.csv").set_index("RTI")
    assert out.loc["3 Germany (DE)", "2024"] == 0 and out.loc["3 Germany (DE)", "2025"] == 100
    assert out.loc["3 Germany (DE)", "2028"] == 100 and out.loc["3 Germany (DE)", "2029"] == 0
    assert (out.loc[["1 Belgium (BE)", "2 Denmark (DK)"]] == 0).all().all()
    assert sorted(p.name for p in folder.rglob("*.csv")) == ["CO2taxP.csv"]      # only touched files written
    assert json.loads((folder / "policy_package.json").read_text())["package"]["name"] == "S1"


def test_phase_in_ramps_linearly(inputs):
    pkg = {"name": "S1", "policies": [{"lever": "carbon_price", "countries": ["Germany"], "start": 2025, "end": 2030,
                                       "value": 100, "phase_in": 4}]}
    out = pd.read_csv(write_scenario(pkg, inputs_path=inputs) / "FTT-P/CO2taxP.csv").set_index("RTI").loc["3 Germany (DE)"]
    assert [out[str(y)] for y in (2025, 2026, 2027, 2028, 2029)] == [25, 50, 75, 100, 100]


def test_technology_subsidy_and_stacking_on_same_file(inputs):
    pkg = {"name": "S1", "policies": [
        {"lever": "tech_subsidy", "countries": ["Denmark"], "technologies": ["Solar PV"], "start": 2026, "end": 2030, "value": -0.3},
        {"lever": "tech_subsidy", "countries": ["Denmark"], "technologies": ["Solar PV"], "start": 2026, "end": 2030, "value": -0.1, "mode": "add"}]}
    df = pd.read_csv(write_scenario(pkg, inputs_path=inputs) / "FTT-P/MEWT.csv")
    dk = df[(df.RTI == "2 Denmark (DK)")].set_index("T2TI")
    assert dk.loc["2 Solar PV", "2027"] == pytest.approx(-0.4) and dk.loc["1 Nuclear", "2027"] == 0
    assert (df[df.RTI != "2 Denmark (DK)"][YEARS] == 0).all().all()


def test_mandate_sets_years_and_strength(inputs):
    pkg = {"name": "S1", "policies": [{"lever": "ev_mandate", "countries": ["BE", "Germany"], "start": 2028, "end": 2035, "value": 0.6}]}
    df = pd.read_csv(write_scenario(pkg, inputs_path=inputs) / "FTT-Tr/EV mandate.csv").set_index("RTI")
    assert df.loc["1 Belgium (BE)", "max strength (0-1)"] == 0.6 and df.loc["1 Belgium (BE)", "start_year"] == 2028
    assert df.loc["2 Denmark (DK)", "max strength (0-1)"] == 0


def test_bad_inputs_are_rejected(inputs):
    with pytest.raises(ValueError, match="end year"):
        write_scenario({"name": "S1", "policies": [{"lever": "carbon_price", "countries": ["Germany"], "start": 2030, "end": 2025, "value": 1}]}, inputs_path=inputs)
    with pytest.raises(ValueError, match="differ from the base"):
        write_scenario({"name": "S0", "policies": []}, inputs_path=inputs)
    with pytest.raises(KeyError):
        write_scenario({"name": "S1", "policies": [{"lever": "nope", "countries": ["Germany"], "start": 1, "end": 2, "value": 1}]}, inputs_path=inputs)


def test_list_scenarios_sees_written_folder(inputs):
    write_scenario({"name": "S1", "policies": [{"lever": "carbon_price", "countries": ["Germany"], "start": 2025, "end": 2026, "value": 1}]}, inputs_path=inputs)
    assert service.list_scenarios(inputs) == ["S0", "S1"]


# ---- policy entry builder and overwrite protection ----
from ftt_source.policy import describe_policy, make_policy


def test_make_policy_validates_input():
    ok = make_policy("carbon_price", ["Germany"], 2026, 2050, 100, phase_in=5)
    assert ok["mode"] == "set" and ok["phase_in"] == 5 and "technologies" not in ok
    for bad, msg in [(dict(countries=[]), "country"), (dict(start=2040, end=2030), "Years"), (dict(value="abc"), "number")]:
        args = dict(lever_id="carbon_price", countries=["Germany"], start=2026, end=2050, value=1)
        args.update(bad)
        with pytest.raises(ValueError, match=msg):
            make_policy(**args)
    with pytest.raises(ValueError, match="technology"):
        make_policy("tech_subsidy", ["Germany"], 2026, 2050, -0.3)
    with pytest.raises(ValueError, match="between 0 and 1"):
        make_policy("ev_mandate", ["Germany"], 2026, 2035, 1.5)
    assert describe_policy(ok).startswith("Carbon price: 100")


def test_hand_made_scenario_folder_is_never_overwritten(inputs):
    (inputs / "S2" / "FTT-P").mkdir(parents=True)
    (inputs / "S2" / "FTT-P" / "mine.csv").write_text("RTI,2020\n")
    pkg = {"name": "S2", "policies": [{"lever": "carbon_price", "countries": ["Germany"], "start": 2025, "end": 2026, "value": 1}]}
    with pytest.raises(FileExistsError, match="left untouched"):
        write_scenario(pkg, inputs_path=inputs)
    assert (inputs / "S2" / "FTT-P" / "mine.csv").exists()


def test_policy_scenario_can_be_rewritten(inputs):
    pkg = {"name": "S1", "policies": [{"lever": "carbon_price", "countries": ["Germany"], "start": 2025, "end": 2026, "value": 1}]}
    write_scenario(pkg, inputs_path=inputs)
    pkg["policies"][0]["value"] = 5
    out = pd.read_csv(write_scenario(pkg, inputs_path=inputs) / "FTT-P/CO2taxP.csv").set_index("RTI")
    assert out.loc["3 Germany (DE)", "2025"] == 5
