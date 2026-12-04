# -*- coding: utf-8 -*-
"""
=========================================
ftt_p_mewp.py
=========================================
Marginal electricity pricing module for FTT:Power.

Computes marginal fuel prices (MEWP) with VRE integration costs.
Based on: https://www.sciencedirect.com/science/article/pii/S0360544213009390

Functions included:
    - add_balancing_costs: Add VRE balancing costs (2-4 EUR/MWh)
    - add_grid_integration_costs: Add grid integration costs (up to 7.5 EUR/MWh)
    - get_merit_order_price: Compute electricity price from load-band marginal costs
    - get_marginal_fuel_prices_mewp: Main function to compute MEWP

@author: Femke Nijsse
Created: Mon Nov 6 2023
"""

import numpy as np

from ftt_source.support.divide import divide


def add_balancing_costs(solar_share, wind_share):
    """Add balancing costs for VRE integration.

    Balancing costs range from 2 to 4 EUR/MWh (2013 values).
    After 30% of generation, costs are at maximum.

    Reference: https://www.sciencedirect.com/science/article/pii/S0360544213009390

    Parameters
    ----------
    solar_share : float or ndarray
        Solar generation as fraction of total
    wind_share : float or ndarray
        Wind generation as fraction of total
    Returns
    -------
    float or ndarray
        Balancing costs in $/MWh
    """
    min_costs = 2 * 1.36  # Conversion 2013 EUR to 2023 USD
    max_costs = 4 * 1.36  # Conversion 2013 EUR to 2023 USD

    solar_share_scaled = np.clip((solar_share - 0.05) / (0.3 - 0.05), 0, 1)
    wind_share_scaled = np.clip((wind_share - 0.05) / (0.3 - 0.05), 0, 1)

    balancing_costs_solar = min_costs + (max_costs - min_costs) * solar_share_scaled
    balancing_costs_wind = min_costs + (max_costs - min_costs) * wind_share_scaled

    balancing_costs = balancing_costs_solar * solar_share + balancing_costs_wind * wind_share

    return balancing_costs


def add_grid_integration_costs(solar_share, wind_share):
    """Add grid integration costs for VRE.

    Grid integration costs increase linearly to 7.5 EUR/MWh (2013 values).
    After 40% of generation, costs are at maximum.

    Reference: https://www.sciencedirect.com/science/article/pii/S0360544213009390

    Parameters
    ----------
    solar_share : float or ndarray
        Solar generation as fraction of total
    wind_share : float or ndarray
        Wind generation as fraction of total
    Returns
    -------
    float or ndarray
        Grid integration costs in $/MWh
    """
    solar_share_scaled = np.clip(solar_share / 0.4, 0, 1)
    wind_share_scaled = np.clip(wind_share / 0.4, 0, 1)

    max_costs = 7.5 * 1.36  # Conversion 2013 EUR to 2023 USD

    grid_costs_solar = max_costs * solar_share_scaled
    grid_costs_wind = max_costs * wind_share_scaled

    grid_integration_costs = grid_costs_solar * solar_share + grid_costs_wind * wind_share

    return grid_integration_costs


def get_fuel_price_indices(titles):
    """Pre-compute the JTI/ERTI indices used by `get_marginal_fuel_prices_mewp`.

    These depend only on `titles` (fixed for the whole run), so this should be
    called once (e.g. as part of `build_power_settings`) rather than re-derived
    on every call.
    """
    jti = list(titles['JTI'])
    erti = list(titles['ERTI'])
    return {
        'hard_coal_fuel_idx': jti.index('1 Hard coal'),
        'other_coal_fuel_idx': jti.index('2 Other coal etc'),
        'crude_oil_fuel_idx': jti.index('3 Crude oil etc'),
        'heavy_fuel_oil_fuel_idx': jti.index('4 Heavy fuel oil'),
        'biofuels_fuel_idx': jti.index('11 Biofuels'),
        'electricity_fuel_idx': jti.index('8 Electricity'),
        'oil_res_idx': erti.index('2 Oil'),
        'coal_res_idx': erti.index('3 Coal'),
        'gas_res_idx': erti.index('4 Gas'),
        'biomass_res_idx': erti.index('5 Biomass'),
    }


def get_marginal_fuel_prices_mewp(data, titles, Svar, wind_solar_indices, fuel_price_indices):
    """Compute marginal fuel prices MEWP based on development within FTT:Power.

    Pricing options:
    - MPRI == 1: Weighted average LCOE (default)
    - MPRI == 2: Merit order pricing from load-band marginal costs
    Regions may select different options in the same model run.

    For MPRI == 1:
    - New capacity uses LCOE including all policies (MECC incl CO2)
    - Old capacity uses LCOE with CO2 costs only (MECC only CO2)
    - Adds balancing and grid integration costs based on VRE share

    Parameters
    ----------
    data : dict
        Model variables dictionary containing:
        - MEWP: Output - marginal fuel prices
        - MPRI: Pricing mode per region (1 or 2; unset zeros default to 1)
        - MEWK: Installed capacity
        - MEWI: New investment
        - MEWL: Load factors
        - MEWG: Generation
        - MECC incl CO2: LCOE with all policies
        - MECC only CO2: LCOE with CO2 only
        - MERC: Fuel prices
        - Gen_by_lb: Generation by technology and load band (MPRI == 2)
        - MWMC: Marginal costs (MPRI == 2)
        - MLB1: Load-band heights (MPRI == 2)
        - MLBP: Output load-band prices (MPRI == 2)
    titles : dict
        Unused; retained for compatibility with callers.
    Svar : ndarray
        Variable technology indicator (1 for VRE, 0 for dispatchable).
    wind_solar_indices : dict
        Pre-computed T2TI indices from get_wind_solar_indices(), with keys
        'wind' (list of int) and 'solar' (int).
    fuel_price_indices : dict
        Pre-computed JTI/ERTI indices from get_fuel_price_indices(titles),
        computed once per run rather than re-derived on every call.

    Returns
    -------
    data : dict
        Updated with MEWP values
    """
    hard_coal_fuel_idx = fuel_price_indices['hard_coal_fuel_idx']
    other_coal_fuel_idx = fuel_price_indices['other_coal_fuel_idx']
    crude_oil_fuel_idx = fuel_price_indices['crude_oil_fuel_idx']
    heavy_fuel_oil_fuel_idx = fuel_price_indices['heavy_fuel_oil_fuel_idx']
    biofuels_fuel_idx = fuel_price_indices['biofuels_fuel_idx']
    electricity_fuel_idx = fuel_price_indices['electricity_fuel_idx']

    oil_res_idx = fuel_price_indices['oil_res_idx']
    coal_res_idx = fuel_price_indices['coal_res_idx']
    gas_res_idx = fuel_price_indices['gas_res_idx']
    biomass_res_idx = fuel_price_indices['biomass_res_idx']

    solar_tech_idx = wind_solar_indices['solar']
    wind_tech_indices = wind_solar_indices['wind']

    # Unset inputs are zero; preserve explicit regional pricing choices.
    data["MPRI"][data["MPRI"] == 0] = 1
    if not np.all((data["MPRI"] == 1) | (data["MPRI"] == 2)):
        raise ValueError("MPRI must be 1 (weighted LCOE) or 2 (merit order) in every region")

    # Set fuel prices for specific fuels
    data["MEWP"][:, hard_coal_fuel_idx] = data["MERC"][:, coal_res_idx]
    data["MEWP"][:, other_coal_fuel_idx] = data["MERC"][:, coal_res_idx]
    data["MEWP"][:, crude_oil_fuel_idx] = data["MERC"][:, oil_res_idx]
    # NOTE: heavy fuel oil is priced at the gas resource rate. This preserves the
    # original hardcoded mapping (MEWP[:,3,0] = MERC[:,3,0]) where JTI[3] was
    # labelled "Natural gas". Flag for future review.
    data["MEWP"][:, heavy_fuel_oil_fuel_idx] = data["MERC"][:, gas_res_idx]
    data["MEWP"][:, biofuels_fuel_idx] = data["MERC"][:, biomass_res_idx]

    weighted_regions = data["MPRI"] == 1
    if np.any(weighted_regions):
        # Calculate weights for new vs old capacity in every region.
        total_capacity = np.sum(data["MEWK"], axis=1)
        total_new = np.sum(data["MEWI"], axis=1)
        weight_new = np.divide(total_new, total_capacity, out=np.zeros_like(total_capacity),
                               where=total_capacity > 0.0)
        weight_new = np.minimum(weight_new, 1.0)
        weight_old = 1.0 - weight_new

        shares_new = np.divide(data["MEWI"], total_new[:, None],
                               out=np.zeros_like(data["MEWI"]), where=total_new[:, None] > 0)
        shares_old = (data["MEWK"] - data["MEWI"]) / np.maximum(total_capacity, 1e-10)[:, None]
        shares_old[shares_old < 0.0] = 0.0
        shares_old_sum = np.sum(shares_old, axis=1)
        np.divide(shares_old, shares_old_sum[:, None], out=shares_old,
                  where=shares_old_sum[:, None] > 0)

        # Weighted LCOE for new capacity (all policies) and old capacity (CO2 only).
        weighted_new = shares_new * data["MEWL"]
        weighted_lcoe_new = divide(
            np.sum(weighted_new * data["MECC incl CO2"], axis=1),
            np.sum(weighted_new, axis=1),
        )
        weighted_old = shares_old * data["MEWL"]
        denom_old = np.sum(weighted_old, axis=1)
        weighted_lcoe_old = np.divide(
            np.sum(weighted_old * data["MECC only CO2"], axis=1), denom_old,
            out=np.zeros_like(denom_old), where=denom_old > 0,
        )

        data["MEWP"][weighted_regions, electricity_fuel_idx] = (
            weight_new * weighted_lcoe_new + weight_old * weighted_lcoe_old
        )[weighted_regions]

        total_generation = np.sum(data["MEWG"], axis=1)
        solar_share = np.divide(
            data["MEWG"][:, solar_tech_idx], total_generation,
            out=np.zeros_like(total_generation), where=total_generation > 0,
        )
        wind_share = np.divide(
            np.sum(data["MEWG"][:, wind_tech_indices], axis=1), total_generation,
            out=np.zeros_like(total_generation), where=total_generation > 0,
        )
        data["MEWP"][weighted_regions, electricity_fuel_idx] += add_balancing_costs(solar_share, wind_share)[weighted_regions]
        data["MEWP"][weighted_regions, electricity_fuel_idx] += add_grid_integration_costs(solar_share, wind_share)[weighted_regions]

    for r in np.flatnonzero(data["MPRI"] == 2):
        data["MEWP"][r, electricity_fuel_idx] = get_merit_order_price(data, r, Svar)

    return data


def get_merit_order_price(data, r, Svar):
    """Update a region's load-band prices and return its merit-order electricity price."""
    n_loadbands = 6
    non_vre_lb_weight = [0] * 5
    non_vre_lb_weight[4] = 80.0 / 8766.0
    non_vre_lb_weight[3] = (700.0 - 80.0) / 8766.0
    non_vre_lb_weight[2] = (2200.0 - 700.0) / 8766.0
    non_vre_lb_weight[1] = (4400.0 - 2200.0) / 8766.0
    non_vre_lb_weight[0] = (8766.0 - 4400.0) / 8766.0

    gen_by_lb = data['Gen_by_lb'][r]
    for LB in range(n_loadbands):
        mc_tech_by_lb = np.zeros_like(data["MWMC"][r])
        where_condition = gen_by_lb[:, LB] > 0.0
        mc_tech_by_lb[where_condition] = data["MWMC"][r][where_condition]

        if np.sum(gen_by_lb[:, LB]) > 0.0:
            data["MLBP"][r, LB] = np.sum(mc_tech_by_lb * gen_by_lb[:, LB]) / np.sum(gen_by_lb[:, LB])
        else:
            data["MLBP"][r, LB] = np.max(data["MWMC"][r] * Svar[r])
            data["MLBP"][r, LB] *= 1.3

    # Smooth baseload prices towards VRE below 5% baseload height.
    if data["MLB1"][r, 0] < 0.05:
        baseload_weight = np.clip(data["MLB1"][r, 0] / 0.05, 0.0, 1.0)
        vre_weight = 1.0 - baseload_weight
        vre_price = np.max(data["MWMC"][r] * Svar[r])
        data["MLBP"][r, 0] = data["MLBP"][r, 0] * baseload_weight + vre_price * vre_weight

    # Start-up costs, peak-load efficiency and VRE transmission costs.
    data["MLBP"][r, 4] *= 1.35
    data["MLBP"][r, 3] *= 1.2
    data["MLBP"][r, 2] *= 1.05
    data["MLBP"][r, 5] *= 1.3

    vre_weight = 0.0
    non_vre_price = 0.0
    share_VRE = np.sum(data["MEWG"][r] * Svar[r]) / max(np.sum(data["MEWG"][r]), 1e-10)
    if share_VRE > 0.40:
        vre_weight = (1.0 / 0.6) * share_VRE - 2.0 / 3.0

    if np.sum(np.array([gen_by_lb[:, LB] for LB in range(n_loadbands - 1)])) > 0.0:
        non_vre_price = np.sum(data["MLBP"][r, :n_loadbands-1] * non_vre_lb_weight)

    return vre_weight * data["MLBP"][r, 5] + (1.0 - vre_weight) * non_vre_price
