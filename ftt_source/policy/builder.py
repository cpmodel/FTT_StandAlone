"""Validate the values entered for one policy and turn them into a policy entry for ``write_scenario``."""
from ftt_source.policy.levers import get_lever
from ftt_source.policy.scenario_writer import MODES


def make_policy(lever_id, countries, start, end, value, mode="set", phase_in=0, technologies=None):
    """Return a policy dictionary, or raise ValueError with a message the user can read."""
    lever = get_lever(lever_id)
    if not countries:
        raise ValueError("Choose at least one country.")
    try:
        start, end = int(start), int(end)
    except (TypeError, ValueError):
        raise ValueError("Start and end year must be whole years.") from None
    if not (2001 <= start <= end <= 2100):
        raise ValueError("Years must satisfy 2001 <= start <= end <= 2100.")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("Enter a number for the value.") from None
    if lever.kind == "mandate" and not (0.0 <= value <= 1.0):
        raise ValueError("A mandate strength must be between 0 and 1.")
    if lever.kind == "series_tech" and not technologies:
        raise ValueError("Choose at least one technology or vehicle type.")
    if mode not in MODES:
        raise ValueError(f"Mode must be one of {', '.join(MODES)}.")
    phase_in = int(phase_in or 0)
    if phase_in < 0:
        raise ValueError("Phase-in years cannot be negative.")
    policy = {"lever": lever_id, "countries": list(countries), "start": start, "end": end, "value": value}
    if lever.kind != "mandate":
        policy["mode"] = mode
        policy["phase_in"] = phase_in
    if lever.kind == "series_tech":
        policy["technologies"] = list(technologies)
    return policy


def describe_policy(policy):
    """One-line summary for the package list."""
    lever = get_lever(policy["lever"])
    n = len(policy["countries"])
    where = policy["countries"][0] if n == 1 else f"{n} countries"
    what = f" ({', '.join(policy['technologies'][:2])}{'...' if len(policy['technologies']) > 2 else ''})" \
        if policy.get("technologies") else ""
    return f"{lever.label}{what}: {policy['value']:g} {lever.unit}, {policy['start']}-{policy['end']}, {where}"
