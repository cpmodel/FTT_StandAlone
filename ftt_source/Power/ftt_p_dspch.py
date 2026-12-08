# -*- coding: utf-8 -*-
"""
=========================================
ftt_p_dspch.py
=========================================
Power generation dispatching FTT module.


Functions included:
    - dspch
        Calculate dispatching

"""

# Third party imports
import numpy as np
from numba import njit, prange

from ftt_source.support.divide import divide


# %% dispatch function
# -----------------------------------------------------------------------------
# ------------------------- DISPATCH of capacity ------------------------------
# -----------------------------------------------------------------------------

# Jit-in-time compilation. Comment this line out if you need to debug *in* the function
@njit(cache=True, parallel=True)  # Removed fastmath=True to prevent inf/nan from unsafe float ops
def dspch(MWDD, is_storage, MEWS, MKLB, MCRT, MEWL, MWMC_lag, MMCD_lag, num_regions, num_techs, num_loadbands, nuclear_idx):
    """
    Calculates dispatch of capacity.

    The function estimates an allocation of power production between
    technologies and load bands.

    Parameters
    -----------
    MWDD: NumPy array
        Matrix of load band tech suitability
    is_storage: NumPy array
        Storage technologies (1) by region; these are not dispatched
    MEWS: NumPy array
        Market shares for the current year
    MKLB: NumPy array
        Capacity by load band
    MCRT: NumPy array
        Curtailment of VRE (% of generation)
    MEWL: NumPy array
        Load factors (%)
    MWMC_lag: NumPy array
        Lagged marginal costs
    MMCD_lag: NumPy array
        Lagged standard deviation of marginal costs
    num_regions: int
        Number of regions
    num_techs: int
        Number of technologies
    num_loadbands: int
        Number of load bands

    Returns
    ----------
    MSLB: NumPy array
        Shares of capacity by tech x load band
    MLLB: NumPy array
        Load factors (%) by tech x load band
    MES1: NumPy array
        Upper market share limitation (1) -- virtually turned off
    MES2: NumPy array
        Lower market share limitation (2)
    """

    # dd is shorthand for load band suitability of different technologies
    dd = MWDD

    # Technology logic identifiers
    s_not_var = 1.0 - dd[:, 5]

    # Convergence criterion
    crit = 0.0001

    # Initialize variables to return (for numba)
    MSLB = np.zeros((num_regions, num_techs, num_loadbands))
    MLLB = np.zeros((num_regions, num_techs, num_loadbands))
    MES1 = np.zeros((num_regions, num_techs))
    MES2 = np.zeros((num_regions, num_techs))

    for r in prange(num_regions):

        p_tech = np.zeros((num_techs, num_loadbands))
        p_grid = np.zeros((num_techs, num_loadbands))
        d_slb = np.zeros((num_techs, num_loadbands))
        cflb = np.zeros((num_techs, num_loadbands))
        q = 0
        # Shares of capacity by tech. Storage is not dispatched: its load factor falls back to MWLO
        s_i = s_not_var * (1.0 - is_storage[r]) * MEWS[r]
        # Shares of capacity by load band
        klb = np.zeros((num_loadbands))
        klb[:5] = MKLB[r, :5]
        # Average marginal cost
        m0 = np.sum(s_i * MWMC_lag[r])
        
        # First, allocate nuclear to the baseload band
        if s_i[nuclear_idx] > 0.0:
            if klb[0] <= s_i[nuclear_idx]:
                MSLB[r, nuclear_idx, 0] = MSLB[r, nuclear_idx, 0] + klb[0]
                s_i[nuclear_idx] = s_i[nuclear_idx] - klb[0]
                klb[0] = 0.0
            else:
                klb[0] = klb[0] - s_i[nuclear_idx]
                MSLB[r, nuclear_idx, 0] = MSLB[r, nuclear_idx, 0] + s_i[nuclear_idx]
                s_i[nuclear_idx] = 0.0

            # Allocate any remaining nuclear to the next load band
            if klb[1] > 0.0 and s_i[nuclear_idx] > 0.0:
                if klb[1] <= s_i[nuclear_idx]:
                    MSLB[r, nuclear_idx, 1] = MSLB[r, nuclear_idx, 1] + klb[1]
                    s_i[nuclear_idx] = s_i[nuclear_idx] - klb[1]
                    klb[1] = 0.0
                else:
                    klb[1] = klb[1] - s_i[nuclear_idx]
                    MSLB[r, nuclear_idx, 1] = MSLB[r, nuclear_idx, 1] + s_i[nuclear_idx]
                    s_i[nuclear_idx] = 0.0
                

        # Cost preferences stay fixed while the remaining capacity is allocated.
        cost_preferences = np.zeros((num_techs, num_loadbands))
        valid_band = np.zeros(num_loadbands, dtype=np.bool_)
        for i in range(num_loadbands - 1):
            # TODO: Decide whether negative carbon costs for BECCS should affect dispatch.
            eligible_share = np.sum(dd[:,i] * MEWS[r])
            if eligible_share <= 0.0:
                continue
            # Normalize within the band so VRE growth does not narrow the cost distribution.
            sig = np.sqrt(np.sum(dd[:,i] * MMCD_lag[r]**2 * MEWS[r]) / eligible_share)
            if sig <= 0.001:
                continue
            exponent = -(MWMC_lag[r] - m0) / sig
            fn = np.zeros((num_techs))
            # Approximate exponential
            fn[np.abs(exponent) < 20] = np.exp(exponent[np.abs(exponent) < 20])
            fn[exponent >= 20] = 1e9
            fn[exponent <= -20] = 1e-9
            cost_preferences[:, i] = fn
            valid_band[i] = True

        # Technologies bid for generation time: weighted MNL
        # Constrained by size of load bands and available tech shares,
        # so allocate in an iterative process to try to find allocation closest
        # to preferences. Probabilistic 'college admissions'/'stable matching'
        while (s_i.sum() > crit and q < 50):

            for i in range(num_loadbands - 1): # NOT intermittent renewables
                if not valid_band[i]:
                    p_tech[:, i] = np.zeros((num_techs))
                    continue
                fn = cost_preferences[:, i]
                
                # Multinomial logit or simplification
                if (np.sum(dd[:,i] * s_i) > 0 and np.sum(dd[:,i] * s_i * fn) > 0):

                    p_tech[:, i] = dd[:,i]*s_i*fn / np.sum(dd[:,i]*s_i*fn)

                else:

                    p_tech[:, i] = np.zeros((num_techs))

            # Grid operator has preferences amongst what is bid for
            for k in range(num_techs):

                # p_grid is likelihood grid accepts bid from tech k
                sig = np.sqrt(np.sum(dd[k,:] * MMCD_lag[r, k]**2))

                if (dd[k,5] == 0 and np.sum(dd[k,:]*klb) > 0 and sig > 0.001):

                    p_grid[k,:] = dd[k,:]*klb / np.sum(dd[k,:]*klb)

                else:

                    p_grid[k,:] = np.zeros((num_loadbands))

            # Increment q
            q += 1
            # Allocate one round of generation to load bands according to p_grid, p_tech
            for i in range(num_loadbands - 1):

                for k in range(num_techs):

                    d_slb[k, i] = np.abs(np.minimum(np.abs(s_i[k]), np.abs(klb[i])) * p_tech[k, i] * p_grid[k, i])

            d_slb[:, 5] = np.zeros((num_techs))
            # Cumulative allocations each round
            MSLB[r, :, :] = MSLB[r, :, :] + d_slb
            # Remove allocation from what's left per tech and load band
            s_i = s_i - np.sum(d_slb, axis=1)
            klb = klb - np.sum(d_slb, axis=0)

        # Capacity of renewables
        for index in range(len(MWDD[:, 5])):
            if MWDD[index, 5]:
                MSLB[r, index, 5] = MEWS[r, index]

        # Capacity factors by load band (definitionally)
        cflb[:, 0] = 7500 / 8766
        cflb[:, 1] = 4400 / 8766
        cflb[:, 2] = 2200 / 8766
        cflb[:, 3] = 700 / 8766
        cflb[:, 4] = 80 / 8766
        cflb[:, 5] = np.zeros((num_techs))
        
        for index in range(len(MWDD[:, 5])):
            if MWDD[index, 5]:
                cflb[index, 5] = MEWL[r, index] # * (1 - MCRT[r,index])
        cflb = np.where(cflb==0, 1, cflb)

        # Save in data dict
        MLLB[r, :, :] = cflb

        # Upper share limit: set to ones for now (no upper limit, but
        # resistance to 100% market shares for any single tech)
        MES1[r] = np.ones(num_techs)

        # Lower share limits
        # TODO: Are these compatible with storage cost incorporation? Maybe not...
        # Difference between availability (minus taken by other LB) and requirement per LB
        # Note this quantity is essentially what Gmin(i,j) takes tanh of
        grid_lim = np.zeros((5))

        grid_lim[4] = np.sum(dd[:, 4] * MEWS[r]) - MKLB[r, 4]
        grid_lim[3] = np.sum(dd[:, 3] * MEWS[r]) - np.sum(MKLB[r, 3:5])
        grid_lim[2] = np.sum(dd[:, 2] * MEWS[r]) - np.sum(MKLB[r, 2:5])
        grid_lim[1] = np.sum(dd[:, 1] * MEWS[r]) - np.sum(MKLB[r, 1:5])
        
        # No lower limit for baseload band
        grid_lim[0] = np.sum(dd[:, 0] * MEWS[r]) - np.sum(MKLB[r, 0:5])
        
        # Temp is shares minus grid_lim for suitable LB
        temp = np.zeros((num_techs, num_loadbands))
        for i in range(1, num_loadbands - 1):
            temp[:,i] = dd[:,i] * (MEWS[r] - grid_lim[i])
        
        # For each tech, take largest value in temp or shares, whichever is less
        for i in range(num_techs):
            MES2[r, i] = min(np.max(temp[i, :]), MEWS[r, i])

    return MSLB, MLLB, MES1, MES2


def calculate_load_factors_from_dispatch(data, titles, elec_idx):
    """
    Calculate technology load factors from dispatch results across load bands.

    Updates data['MEWL'] and data['Gen_by_lb'] in place.

    Parameters
    ----------
    elec_idx : int
        Pre-computed JTI index for '8 Electricity' (avoids re-deriving it
        via list(titles['JTI']).index(...) on every call).
    """

    # Total electricity demand, convert from PJ to GWh
    tot_elec_dem = data['MEWDX'][:, elec_idx] * 1000/3.6

    # Generation by tech x load band = share * height * total demand
    share_x_height = data['MSLB'] * data['MLLB']
    glb3 = share_x_height * tot_elec_dem[:, np.newaxis, np.newaxis]

    # Capacity by tech x load band = generation / height
    klb3 = np.divide(glb3, data['MLLB'],
                     out=np.zeros_like(glb3),
                     where=data['MLLB'] != 0)

    # Calculate load factors MEWL: total generation / total capacity
    total_capacity = np.sum(klb3, axis=2)
    total_generation = np.sum(glb3, axis=2)

    data['MEWL'] = np.divide(
        total_generation, total_capacity,
        out=np.zeros_like(total_generation),
        where=total_capacity > 0
    )

    # Store generation by load band (region x tech x lb)
    data['Gen_by_lb'] = glb3

    # Use default load factors for near-zero values.
    zero_lf = data['MEWL'] <= 0.0001
    data['MEWL'] = np.where(
        zero_lf,
        data['MWLO'],
        data['MEWL']
    )
    

def apply_availability(data, must_run):
    """
    Must-run plants are limited by availability rather than cost: outages and idled plants
    (e.g. Japanese nuclear), water for hydro, and waste and heat demand for waste and biomass.
    Match their observed load factor MWLO without exceeding 1 in any load band.
    """
    capacity = data['MSLB'][:, :, :5]
    factors = data['MLLB'][:, :, :5]
    total_capacity = capacity.sum(axis=2)
    valid = (must_run == 1) & (data['MWLO'] > 0.0) & (total_capacity > 0.0)
    if not valid.any():
        return

    weights = capacity[valid] / total_capacity[valid, None]
    band_factors = factors[valid]
    target = data['MWLO'][valid]
    active = (weights > 0.0) & (band_factors > 0.0)
    maximum = np.sum(weights * (band_factors > 0.0), axis=1)
    if np.any(target > maximum + 1e-12):
        raise ValueError("Must-run load factor exceeds available load-band capacity")

    target = np.minimum(target, maximum)
    lower = np.zeros_like(target)
    upper = 1.0 / np.min(np.where(active, band_factors, np.inf), axis=1)
    for _ in range(40):
        midpoint = (lower + upper) / 2
        achieved = np.sum(weights * np.minimum(band_factors * midpoint[:, None], 1.0), axis=1)
        below_target = achieved < target
        lower = np.where(below_target, midpoint, lower)
        upper = np.where(below_target, upper, midpoint)
    factors[valid] = np.minimum(band_factors * ((lower + upper) / 2)[:, None], 1.0)


def calibrate_derating(data, observed_cf, is_dispatchable, must_run):
    """
    Calibrate effective utilisation of each flexible (dispatchable, not must-run)
    technology, accounting for the per-band cap of 1 in derate_load_bands.
    Kept fixed in projections, so dispatch determines changes rather than levels.
    Bounded between 0.1 and 3; unreachable targets use the nearest bound.
    Call after calculate_load_factors_from_dispatch.
    """
    is_flexible = (is_dispatchable == 1) & (must_run == 0)
    capacity = data['MSLB'][:, :, :5]
    total_capacity = capacity.sum(axis=2)
    valid = is_flexible & (observed_cf > 0.0) & (total_capacity > 0.0)
    derating = np.ones_like(observed_cf)
    if not valid.any():
        return derating

    weights = capacity[valid] / total_capacity[valid, None]
    factors = data['MLLB'][:, :, :5][valid]
    target = observed_cf[valid]
    lower = np.full(target.shape, 0.1)
    upper = np.full(target.shape, 3.0)
    for _ in range(40):
        midpoint = (lower + upper) / 2
        achieved = np.sum(weights * np.minimum(factors * midpoint[:, None], 1.0), axis=1)
        below_target = achieved < target
        lower = np.where(below_target, midpoint, lower)
        upper = np.where(below_target, upper, midpoint)
    derating[valid] = (lower + upper) / 2
    return derating


def derate_load_bands(data, derating, must_run):
    """
    Scale the load-band capacity factors of all but the must-run technologies.
    Capacity factors are capped at 1.

    Band hours are representative: calibration allows higher or lower effective
    utilisation than the nominal band, rather than only correcting for outages.
    """
    derating = np.where(must_run == 1, 1.0, derating)
    data['MLLB'][:, :, :5] = np.minimum(data['MLLB'][:, :, :5] * derating[:, :, None], 1.0)
