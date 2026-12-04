"""
Registry of policy levers the interface can offer.

Each lever points at one input file of an FTT module. Scenario folders inherit every file from S0 and only
override the files they contain, so a policy package writes just the files its levers touch.

``kind`` says how the file is laid out:

* ``series``      rows = countries (RTI), columns = years
* ``series_tech`` rows = country x technology/vehicle type, columns = years
* ``mandate``     rows = countries, columns = start_year, end_year, max strength (0-1)
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Lever:
    id: str
    label: str
    sector: str            # Power, Transport
    module: str            # FTT-P, FTT-Tr (folder under Inputs/<scenario>/)
    file: str              # CSV file name without extension
    kind: str              # series | series_tech | mandate
    unit: str
    help: str
    tech_column: Optional[str] = None   # name of the technology column in 'series_tech' files
    no_policy_value: float = 0.0        # value that means "lever off"
    stronger: Optional[int] = None      # +1 if a higher value is a stronger policy, -1 if a lower one, None if unclear


LEVERS = {l.id: l for l in [
    # --- Power ---
    Lever("carbon_price", "Carbon price", "Power", "FTT-P", "CO2taxP", "series",
          "USD(2023)/tCO2", "Emission permit price paid by power generators.", stronger=1),
    Lever("tech_subsidy", "Upfront subsidy by technology", "Power", "FTT-P", "MEWT", "series_tech",
          "share of investment cost", "Added to the investment cost of a technology as a share of it: negative values are "
          "a subsidy (-0.3 = 30% subsidy), positive values a tax.", tech_column="T2TI", stronger=-1),
    Lever("capacity_cap", "Capacity cap or ban by technology", "Power", "FTT-P", "MEWR", "series_tech",
          "GW (0 = no cap, -1 = ban)", "Regulation on capacity: a positive value caps capacity, -1 bans the technology.",
          tech_column="T2TI"),
    Lever("capacity_target", "Capacity target by technology", "Power", "FTT-P", "MWKA", "series_tech",
          "GW (-1 = no target)", "Exogenous capacity level for a technology.", tech_column="T2TI",
          no_policy_value=-1.0),
    # --- Transport ---
    Lever("fuel_tax", "Fuel tax", "Transport", "FTT-Tr", "RTFT", "series", "USD(2022)/MJ",
          "Tax on transport fuel.", stronger=1),
    Lever("registration_co2_tax", "Registration tax on CO2", "Transport", "FTT-Tr", "RTCO", "series",
          "USD(2022) per gCO2/km", "Registration tax scaled to a new vehicle's emissions.", stronger=1),
    Lever("vehicle_tax", "Vehicle tax by type", "Transport", "FTT-Tr", "TTVT", "series_tech",
          "USD(2022) per vehicle", "One-off tax on a vehicle type (negative = subsidy).", tech_column="VTTI", stronger=1),
    Lever("road_tax", "Road tax by type", "Transport", "FTT-Tr", "TTRT", "series_tech",
          "USD(2022) per year", "Annual tax on a vehicle type.", tech_column="VTTI", stronger=1),
    Lever("ev_mandate", "EV sales mandate", "Transport", "FTT-Tr", "EV mandate", "mandate",
          "strength 0-1", "Share of green vehicles in new sales, phased in between start and end year."),
    Lever("ev_co2_regulation", "Emissions regulation on new cars", "Transport", "FTT-Tr", "EV CO2 regulation",
          "mandate", "strength 0-1", "Regulation on new-vehicle emissions, phased in between start and end year."),
]}


def get_lever(lever_id: str) -> Lever:
    try:
        return LEVERS[lever_id]
    except KeyError:
        raise KeyError(f"Unknown lever '{lever_id}'. Available: {', '.join(LEVERS)}") from None


def levers_for_modules(modules):
    """Levers whose module is among ``modules`` (a list such as ['FTT-P', 'FTT-Tr'])."""
    return [l for l in LEVERS.values() if l.module in set(modules)]
