"""Create one-policy scenarios from the seven-country test, plus one with all policies together.

Run from the FTT_StandAlone folder:  python make_single_lever_scenarios.py
Scenarios written to Inputs/: lever_carbon, lever_subsidy, lever_mandate, lever_fueltax, lever_all
"""
from ftt_source import service

POLICIES = {
    "lever_carbon": {"lever": "carbon_price",
                     "countries": ["Poland", "India", "Indonesia", "Vietnam", "Philippines", "Thailand"],
                     "start": 2026, "end": 2050, "value": 100, "mode": "add", "phase_in": 5},   # adds to the carbon prices S0 already has
    "lever_subsidy": {"lever": "tech_subsidy", "countries": ["Brazil", "Vietnam"], "technologies": ["Solar PV"],
                      "start": 2026, "end": 2050, "value": -0.3, "mode": "set", "phase_in": 0},
    "lever_mandate": {"lever": "ev_mandate", "countries": ["India", "Vietnam", "Thailand"],
                      "start": 2028, "end": 2035, "value": 0.6},
    "lever_fueltax": {"lever": "fuel_tax", "countries": ["Brazil", "Philippines"],
                      "start": 2026, "end": 2050, "value": 0.01, "mode": "add", "phase_in": 5},
}

PACKAGES = {name: [policy] for name, policy in POLICIES.items()}
PACKAGES["lever_all"] = list(POLICIES.values())     # all four together, to test that effects add up

for name, policies in PACKAGES.items():
    path = service.create_policy_scenario({"name": name, "base": "S0", "description": f"{name}", "policies": policies})
    print("written", path)
