# -*- coding: utf-8 -*-
"""
=========================================
ftt_p_main.py
=========================================
Power generation FTT module, main file.

The power module models technological replacement of electricity generation technologies due
to simulated investor decision making. Investors compare the **levelised cost of
electricity**, which leads to changes in the market shares of different technologies.

After market shares are determined, the rldc function is called, which calculates
**residual load duration curves**. This function estimates how much power needs to be
supplied by flexible or baseload technologies to meet electricity demand at all times.
This function also returns load band heights, curtailment, and storage information,
including storage costs and marginal costs for wind and solar.

FTT: Power also includes **dispatchers decisions**; dispatchers decide when different technologies
supply the power grid. Investor decisions and dispatcher decisions are matched up, which is an
example of a stable marraige problem.

Costs in the model change due to endogenous learning curves, costs for electricity
storage, as well as increasing marginal costs of resources calculated using cost-supply
curves. **Cost-supply curves** are recalculated at the end of the routine.

Local library imports:

    FTT: Core functions:
    - `get_sales <get_sales_or_investment.html>`__
        Generic investment function (new plus end-of-life replacement)
    - `shares <ftt_shares.html>`__
        Market shares simulation (core of the model)
        
    FTT: Power functions:

    - `rldc <ftt_p_rldc.html>`__
        Residual load duration curves
    - `dspch <ftt_p_dspch.html>`__
        Dispatch of capacity
    - `get_lcoe <ftt_p_lcoe.html>`__
        Levelised cost calculation
    - `cost_curves <ftt_p_costc.html>`__
        Calculates increasing marginal costs of resources

Support functions:

- `divide <divide.html>`__
    Element-wise divide which replaces divide-by-zeros with zeros

Functions included:
    - solve
        Main solution function for the module
"""

# Third party imports
import numpy as np

# Local library imports
from ftt_source.ftt_core.ftt_sales_or_investments import get_sales, get_sales_yearly
from ftt_source.ftt_core.ftt_shares import shares_change
from ftt_source.ftt_core.ftt_exogenous_capacity import exogenous_capacity, regulation_correction

from ftt_source.support.divide import divide
from ftt_source.support.check_market_shares import check_market_shares
from ftt_source.support.get_vars_to_copy import get_domain_vars_to_copy
from ftt_source.Power.ftt_p_rldc import rldc
from ftt_source.Power.ftt_p_dspch import (dspch, calculate_load_factors_from_dispatch, apply_availability,
                                          calibrate_derating, derate_load_bands)
from ftt_source.Power.ftt_p_lcoe import get_lcoe, set_carbon_tax
from ftt_source.Power.ftt_p_fuel_price import get_marginal_fuel_prices_mewp
#from ftt_source.Power.ftt_p_integration_costs import add_vre_integration_costs
from ftt_source.Power.ftt_p_costc import cost_curves
from ftt_source.Power.ftt_p_phase_out import set_linear_coal_phase_out
from ftt_source.Power.ftt_p_initialisation import build_power_settings

from ftt_source.sector_coupling.transport_batteries_to_power import second_hand_batteries
from ftt_source.sector_coupling.battery_lbd import power_battery_additions_dt


def historical_capacity(data):
    """Observed end-of-year capacity, or MEWG/MEWL where capacity is missing."""
    estimate = divide(data['MEWG'], data['MEWL']) / 8766
    return np.where(data['MEWK'] > 0.0, data['MEWK'], estimate)


def report_calibration_errors(year, data, unmatched, calibration_error, titles,
                              n_regions=10, n_techs=5):
    """Warn when dispatch calibration cannot reproduce observed load factors."""
    region_generation = data['MEWG'].sum(axis=1)
    top_regions = np.argsort(region_generation)[-n_regions:]
    region_titles = titles['RTI']
    tech_names = titles['T2TI']
    reported = []
    for r in top_regions:
        region_number = region_titles[r].split(' ', 1)[0]
        for t in np.argsort(data['MEWG'][r])[-n_techs:]:
            if unmatched[r, t]:
                reported.append((region_number, tech_names[t], calibration_error[r, t]))
    if not reported:
        return
    reported.sort(key=lambda item: item[2], reverse=True)
    combinations = "; ".join(
        f"{region}/{tech} ({error * 100:.1f} pp)"
        for region, tech, error in reported
    )
    print(f"Warning: Power dispatch calibration in {year}: "
          f"{len(reported)} of the largest region/technology combinations cannot match "
          f"observed load factors within multiplier bounds 0.1-3. "
          f"Combinations (Region/Tech): {combinations}\n")


# %% main function
# -----------------------------------------------------------------------------
# ----------------------------- Main ------------------------------------------
# -----------------------------------------------------------------------------
def solve(data, time_lag, titles, histend, year, domain, power_settings):
    """
    Main solution function for the module.

    Add an extended description in the future.

    Parameters
    -----------
    data: dictionary of NumPy arrays
        Model variables for the current year
    time_lag: type
        Model variables in previous year
    titles: dictionary of lists
        Dictionary containing all title classification
    histend: dict of integers
        Final year of historical data by variable
    year: int
        Current year
    domain: dictionary of lists
        Pairs variables to domains

    Returns
    ----------
    data: dictionary of NumPy arrays
        Model variables for the given year of solution

    """
    # Categories for the cost matrix (BCET)
    c2ti = {category: index for index, category in enumerate(titles['C2TI'])}
    num_regions = len(titles['RTI'])
    num_techs = len(titles['T2TI'])
    num_resources = len(titles['ERTI'])
    num_loadbands = len(titles['LBTI'])
    tech_to_resource           = power_settings['tech_to_resource']
    resource_to_fuel_map       = power_settings['resource_to_fuel_map']  # ERTI resource idx -> [JTI fuel idx, ...]
    cf_multipliers             = power_settings['cf_multipliers']
    wind_solar_indices         = power_settings['wind_solar_indices']
    fuel_price_indices         = power_settings['fuel_price_indices']
    gen_tech_indices           = power_settings['gen_tech_indices']
    power_init_year            = power_settings['power_init_year']
    elec_idx                   = power_settings['elec_idx']
    gamma_mode                 = power_settings['gamma_mode']
    nuclear_idx                = power_settings['nuclear_idx']
    sector_coupling            = power_settings['sector_coupling']
    mset_coupling              = power_settings['mset_coupling']


    # Conditional vector concerning technology properties
    # (same for all regions)
    Svar = data['BCET'][:, :, c2ti['18 Variable (0 or 1)']]
    Sstorage = data['BCET'][:, :, c2ti['21 Storage']]
    # Must-run plants run at their observed availability and are not derated. Storage is not dispatched
    Smustrun = np.maximum(data['BCET'][:, :, c2ti['24 Must run']], Sstorage)

    # %% First initialise if necessary

    # Initialisation
    if year == power_init_year:
        data['MEWG share'] = divide(data['MEWG'], data['MEWG'].sum(axis=1, keepdims=True))

        # Use historical load factors MWLO for load factor MEWL
        data['MEWL'] = data["MWLO"].copy()
        
        # Capacities
        data['MEWK'] = historical_capacity(data)
        
        # Capacity shares
        data['MEWS'] = divide(data['MEWK'], np.sum(data['MEWK'], axis=1, keepdims=True))
        
        data['MCFC'] = data['MWLO'].copy()
        data['BCET'][:, :, c2ti['11 Decision Load Factor']] = data['MCFC'].copy()
        
        data = get_lcoe(data, titles, gamma_mode)
        if not mset_coupling:
            data = get_marginal_fuel_prices_mewp(data, titles, Svar, wind_solar_indices, fuel_price_indices)
            
        
        # Set starting values for marginal costs of resources (MERC), later adjusted in cost curves
        data['MERC'][:, 0] = 0.255
        data['MERC'][:, 1] = 5.689
        data['MERC'][:, 2] = 0.4246
        data['MERC'][:, 3] = 3.374
        data['MERC'][:, 4] = 0.001
        data['MERC'][:, 7] = 0.001

    #%%
    # Up to the last year of historical market share data
    elif year <= histend['MEWG'] and year > power_init_year:
        data['MEWG share'] = divide(data['MEWG'], data['MEWG'].sum(axis=1, keepdims=True))

        # Use observed load factors and capacities; the dispatch below does not overwrite them
        data['MEWL'] = np.where(data['MWLO'] > 0.0, data['MWLO'], time_lag['MEWL'])
        observed_mewl = data['MEWL'].copy()
        data['MEWK'] = historical_capacity(data)

        # Update market shares
        data['MEWS'] = divide(data['MEWK'], np.sum(data['MEWK'], axis=1, keepdims=True))

        # If first year, get initial MC, dMC for DSPCH
        if not time_lag['MMCD'].any():
            time_lag = get_lcoe(data, titles, gamma_mode)

        
        # Call RLDC function for capacity and load factor by LB, and storage costs
        # 1 and 2 -- Estimate RLDC and storage parameters
        data = rldc(data, data["MEWDX"][:, elec_idx], time_lag, time_lag, year, 1, titles, histend,
                wind_solar_indices, sector_coupling)

        # 3--- Call dispatch routine to connect market shares to load bands
        # Call DSPCH function to dispatch flexible capacity based on MC
        mslb, mllb, mes1, mes2 = dspch(data['MWDD'], Sstorage, data['MEWS'], data['MKLB'], data['MCRT'],
                                data['MEWL'], time_lag['MWMC'], time_lag['MMCD'],
                                num_regions, num_techs, num_loadbands, nuclear_idx)
        
        data['MSLB'] = mslb
        data['MLLB'] = mllb
        data['MES1'] = mes1
        data['MES2'] = mes2
        apply_availability(data, Smustrun)

        # Calibrate the derating so that each flexible technology matches its observed load factor
        calculate_load_factors_from_dispatch(data, titles, elec_idx)
        data['MDRT'] = calibrate_derating(data, observed_mewl, 1 - Svar, Smustrun)
        derate_load_bands(data, data['MDRT'], Smustrun)

        # Generation by load-band, keeping the observed load factors
        calculate_load_factors_from_dispatch(data, titles, elec_idx)
        calibration_error = np.abs(data['MEWL'] - observed_mewl)
        unmatched = ((Svar == 0) & (Smustrun == 0) & (data['MEWS'] > 0.0)
                     & (observed_mewl > 0.0) & (calibration_error > 1e-6))

        report_calibration_errors(year, data, unmatched, calibration_error, titles)
        data['MEWL'] = observed_mewl.copy()

        # Adjust capacity factors for VRE due to curtailment, and to cover efficiency losses during
        # Gross Curtailed electricity
        data['MCGA'] = data['MCRT'] * np.sum(Svar * data['MEWG'], axis=1)

        # Net curtailed generation
        # Remove long-term storage demand and assume that at least 45% of gross curtailment is retained.
        # On average 45% of curtailed electricity can be reused for long-term storage:
        # Source: https://www.frontiersin.org/articles/10.3389/fenrg.2020.527910/full
        data['MCNA'] = np.maximum(data['MCGA'] - 0.45 * 2 * data['MLSG'], 0.55 * data['MCGA'])

        # Impact of net curtailment on load factors for VRE technologies
        # Scale down the curtailment rate by taking into account the electricity that is actually used for long-term storage
        data['MCTN'] = data['MCTG'] * divide(data['MCNA'], data['MCGA'])[:, None]

        # Total additional electricity that needs to be generated
        data['MADG'] = data['MCGA'] - data['MCNA'] + data['MSSG']

        # C02 emissions for carbon costs (MtC02)
        data['MEWE'] = data['MEWG'] * data['BCET'][:, :, c2ti['15 Emissions (tCO2/GWh)']] / 1e6

        data["MEWI"] = get_sales_yearly(
            data["MEWK"],
            time_lag["MEWK"],
            data["MEWI"],
            data['BCET'][:, :, c2ti["9 Lifetime (years)"]],
        )

        # =============================================================
        # Learning-by-doing / cumulative capacity calculations
        # =============================================================

        # Using a technological spill-over matrix (MEWB) together with capacity
        # additions (MEWI) we can estimate total global spillover of similar techs
        
        if year > histend['MEWW']:
        
            mewi0 = np.sum(data['MEWI'], axis=0)
            dw = np.zeros(num_techs)
            
            for i in range(num_techs):
                dw_temp = np.copy(mewi0)
                dw_temp[dw_temp > dw_temp[i]] = dw_temp[i]
                dw[i] = np.dot(dw_temp, data['MEWB'][i])
    
            # Cumulative capacity incl. learning spill-over effects
            data["MEWW"] = time_lag['MEWW'] + dw
            

        # Copy over the technology cost categories
        data['BCET'] = time_lag['BCET'].copy()

        # Overwrite carbon costs
        data['BCET'][:, :, c2ti['1 Carbon Costs ($/MWh)']]  = set_carbon_tax(data, c2ti, year)

        # For dispatchable techs with zero share, set decision load factor at MEWL
        data['BCET'][Svar == 0, c2ti['11 Decision Load Factor']] = data["MEWL"][Svar == 0]

        # Yearly investment in power technology
        data['MWIY'] = data['MEWI'] * data['BCET'][:, :, c2ti['3 Investment ($/kW)']]

        # =====================================================================
        # Cost-supply curve
        # =====================================================================

        bcet, bcsc, mewl, mepd, merc, rery, mred, mres = cost_curves(
            data['BCET'], data['MCSC'], data['MEWDX'], data['MEWG'], data['MEWL'], data['MEPD'],
            data['MERC'], time_lag['MERC'], data['RERY'], data['MPTR'], data['MRED'], data['MRES'],
            num_regions, num_techs, num_resources, year, 1.0, tech_to_resource,
            resource_to_fuel_map, cf_multipliers, gen_tech_indices
            )

        data['BCET'] = bcet
        data['MCSC'] = bcsc
        data['MEWL'] = mewl
        data['MEPD'] = mepd
        data['MERC'] = merc
        data['RERY'] = rery
        data['MRED'] = mred
        data['MRES'] = mres

        # Observed load factors already include curtailment; only the decision load factor is adjusted
        data['MEWL'] = observed_mewl
        data['BCET'][:, :, c2ti['11 Decision Load Factor']] *= (1 - data["MCTN"])
        
        # =====================================================================
        # Initialise the LCOE variables
        # =====================================================================
        data = get_lcoe(data, titles, gamma_mode)
        if not mset_coupling:
            data = get_marginal_fuel_prices_mewp(data, titles, Svar, wind_solar_indices, fuel_price_indices)

            

# %% Simulation of stock and energy specs
    
    elif year > histend['MEWG']:
        # TODO: Implement survival function to get a more accurate depiction of
        # technologies being phased out and to be able to track the age of the fleet.

        # =====================================================================
        # Start of simulation
        # =====================================================================

        data_dt = {}

        # Keep the derating calibrated in the last historical year
        data['MDRT'] = np.where(time_lag['MDRT'] > 0.0, time_lag['MDRT'], 1.0)

        # First, fill the time loop variables with the their lagged equivalents
        vars_to_copy = get_domain_vars_to_copy(time_lag, domain, 'FTT-P')
        vars_to_copy.remove('MCSC')  # Cost curves use data['MCSC'], not the substep lag.
        vars_to_copy.remove('MEWG share')
        for var in vars_to_copy:
            data_dt[var] = np.copy(time_lag[var])

        # Create the regulation variable
        relative_excess = np.zeros_like(data_dt['MEWR'])
        np.divide(data_dt['MEWK'] - data['MEWR'], data['MEWR'],
                  out=relative_excess, where=data['MEWR'] > 0)
        reg_constr = 0.5 + 0.5 * np.tanh(1.5 + 10 * relative_excess)
       

        reg_constr[data['MEWR'] == 0.0] = 1.0
        reg_constr[data['MEWR'] == -1.0] = 0.0


        # Number of timesteps no_it and timestep size dt
        no_it = int(data['noit'])
        dt = 1 / float(no_it)
        annual_generation = np.zeros_like(data['MEWG'])
        annual_resource_demand = np.zeros_like(data['MEPD'])
        annual_resource_supply = np.zeros_like(data['RERY'])
        annual_demand = data['MEWDX'][:, elec_idx]
        # Step change constrained to prevent negative demand
        step_change = np.maximum(
            (annual_demand - time_lag['MEWDX'][:, elec_idx]) / no_it,
            -annual_demand / (no_it - 1)
        )

        
        # =====================================================================
        # Start of the subannual time-loop
        # =====================================================================

        # Start the computation of shares
        for t in range(1, no_it + 1):
            

            # Centre the demand trend so its substep average equals annual demand.
            MEWDt = annual_demand + step_change * (t - (no_it + 1) / 2)
            
            MEWDt += data_dt['MADG'] * 0.0036
            e_demand = MEWDt * 1000/3.6

            
            # Find valid regions (where demand > 0)
            valid_regions = np.where(MEWDt > 0.0)[0]

            # =================================================================
            # Coal phase-out policy
            # =================================================================
            data["MWKA"] = set_linear_coal_phase_out(data["coal phaseout"],
                                                     data["MWKA"], time_lag["MWKA"], time_lag["MEWK"], year)

            # =================================================================
            # Shares equation
            # =================================================================

            # The core FTT equations, taking into account old shares, costs and regulations
            change_in_shares = shares_change(
                dt=dt,
                regions=valid_regions,
                shares_dt=data_dt['MEWS'],           # Shares at previous t
                costs=data_dt['METC'],               # Costs
                costs_sd=data_dt['MTCD'],            # Standard deviation costs
                subst=data['MEWA'],              # Substitution turnover rates
                reg_constr=reg_constr,           # Constraint due to regulation
                num_regions=num_regions,         # Number of regions
                num_techs=num_techs,             # Number of techs
                upper_limit=data_dt['MES1'],         # Any techs with an upper limit
                lower_limit=data_dt['MES2'],         # Any techs with a lower limit
                limits_active=True,              # Defaults to False
                T_Scal=10.0,                     # Power time scaling (applied after RK4)
            )
            
            endo_shares = data_dt['MEWS'] + change_in_shares
            # Grid operators guess expected generation based on load factors last time step
            mewl_dt = data_dt['MEWL']
            
            endo_gen = endo_shares * e_demand[:, None] * mewl_dt / np.sum(endo_shares * mewl_dt, axis=1)[:, None]
            endo_capacity = endo_gen / mewl_dt / 8766
            
            # Correction for regulation when demand is growing; main effect in shares equation
            dcap_reg_corr = regulation_correction(
                endo_capacity, endo_shares,
                np.sum(data_dt['MEWK'], axis=1), reg_constr)
            
            # Changes to capacity from exogenous capacity
            dcap_exog_cap = exogenous_capacity(
                data['MWKA'], endo_capacity, dcap_reg_corr, data['MEWR'], t, no_it)
            
            dcap_total = dcap_reg_corr + dcap_exog_cap
            
            # New market shares
            total_capacity = np.sum(endo_capacity + dcap_total, axis=1)
            mews = divide(endo_capacity + dcap_total, total_capacity[:, None])
           
            # New generation and capacity
            mewg = mews * e_demand[:, None] * mewl_dt / np.sum(mews * mewl_dt, axis=1)[:, None]
            mewk = mewg / mewl_dt / 8766
            
            data['MEWS'] = mews
            data['MEWL'] = mewl_dt
            data['MEWG'] = mewg
            data['MEWG share'] = divide(mewg, mewg.sum(axis=1, keepdims=True))
            data['MEWK'] = mewk

            # Raise error if there are negative values 
            # or regional market shares do not add up to one
            check_market_shares(data['MEWS'], titles, 'FTT-P', year)

            # =================================================================
            # Second-hand batteries. Only run at first timestep
            # =================================================================
            if t == 1 and sector_coupling:
                data = second_hand_batteries(data, time_lag, year, titles)

            # =================================================================
            # Residual load-duration curve
            # =================================================================
            # Call RLDC function for capacity and load factor by LB, and storage costs
            data = rldc(data, MEWDt, time_lag, data_dt, year, t, titles, histend,
                        wind_solar_indices, sector_coupling)


            # =================================================================
            # Dispatch routine
            # =================================================================
            # Call DSPCH function to dispatch flexible capacity based on MC

            mslb, mllb, mes1, mes2 = dspch(data['MWDD'], Sstorage, data['MEWS'], data['MKLB'], data['MCRT'],
                                           data['MEWL'], data_dt['MWMC'], data_dt['MMCD'],
                                           num_regions, num_techs, num_loadbands, nuclear_idx)
            data['MSLB'] = mslb
            data['MLLB'] = mllb
            data['MES1'] = mes1
            data['MES2'] = mes2
            
            # Calculate load factor (MEWL) and generation by load-band in place
            apply_availability(data, Smustrun)
            derate_load_bands(data, data['MDRT'], Smustrun)
            calculate_load_factors_from_dispatch(data, titles, elec_idx)
            
            
            # =============================================================
            #  Update variables wrt curtailment
            # =============================================================

            # Adjust capacity factors for VRE due to curtailment, and to cover efficiency losses during
            # Gross Curtailed electricity
            
            data['MCGA'] = data['MCRT'] * np.sum(Svar * data['MEWG'], axis=1)

            # Net curtailed generation
            # Remove long-term storage demand and assume that at least 45% of gross curtailment is retained.
            # On average 45% of curtailed electricity can be reused for long-term storage:
            # Source: https://www.frontiersin.org/articles/10.3389/fenrg.2020.527910/full
            data['MCNA'] = np.maximum(data['MCGA'] - 0.45 * 2 * data['MLSG'], 0.55 * data['MCGA'])
            # Impact of net curtailment on load factors for VRE technologies
            # Scale down the curtailment rate by taking into account the curtailment used for long-term storage
            data['MCTN'] = data['MCTG'] * divide(data['MCNA'], data['MCGA'])[:, None]
            
            
            # Total additional electricity that needs to be generated
            data['MADG'] = data['MCGA'] - data['MCNA'] + data['MSSG']
            
            # Update generation
            denominator = np.sum(data['MEWS'] * data['MEWL'], axis=1)
            updated_e_sup = e_demand + data['MADG'] - data_dt['MADG']

            data['MEWG'] = divide(data['MEWS'] * data['MEWL'] * updated_e_sup[:, None],
                                  denominator[:, None])
            data['MEWG share'] = divide(data['MEWG'], data['MEWG'].sum(axis=1, keepdims=True))

            # Keep capacity at the substep endpoint; accumulate generation over the year.
            data['MEWK'] = divide(data['MEWG'], data['MEWL']) / 8766
            annual_generation += data['MEWG'] * dt
            
            
            # Update investment (MEWI: up to timestep t, mewi_t is in timestep t)
            data["MEWI"], mewi_t = get_sales(
                data["MEWK"],
                data_dt["MEWK"],
                time_lag["MEWK"],
                data["MEWI"],
                data['BCET'][:, :, c2ti["9 Lifetime (years)"]],
                dt,
            )

            # =============================================================
            # Learning-by-doing
            # =============================================================

            # Cumulative global learning
            # Using a technological spill-over matrix (PG_SPILL) together with capacity
            # additions (PG_CA) we can estimate total global spillover of similar techs
            mewi0 = np.sum(mewi_t, axis=0)
            dw = np.zeros(num_techs)
            
            
            for i in range(num_techs):
                dw_temp = np.copy(mewi0)
                dw_temp[dw_temp > dw_temp[i]] = dw_temp[i]
                dw[i] = np.dot(dw_temp, data['MEWB'][i])


            # Cumulative capacity incl. learning spill-over effects
            data["MEWW"] = data_dt['MEWW'] + dw
           

            # Copy over the technology cost categories. We update the investment and capacity factors below
            data['BCET'] = time_lag['BCET'].copy()

            # Add in carbon costs
            data['BCET'][:, :, c2ti['1 Carbon Costs ($/MWh)']] = set_carbon_tax(data, c2ti, year)

            # For dispatchable techs with zero share, set decision load factor at MEWL
            data['BCET'][Svar == 0, c2ti['11 Decision Load Factor']] = data["MEWL"][Svar == 0]

            # Track Power sector battery capacity additions for sector coupling
            if sector_coupling:
                data["Battery cap additions"][0, t - 1] = power_battery_additions_dt(no_it, data, data_dt, titles)

            # Learning-by-doing effects on investment
            for tech in range(len(titles['T2TI'])):

                if data['MEWW'][tech] > 0.001:

                    data['BCET'][:, tech, c2ti['3 Investment ($/kW)']] = (
                            data_dt['BCET'][:, tech, c2ti['3 Investment ($/kW)']] 
                            * (1.0 + data['BCET'][:, tech, c2ti['16 Learning exp']] * dw[tech]/data['MEWW'][tech]))
                    data['BCET'][:, tech, c2ti['4 std ($/MWh)']] = (
                            data_dt['BCET'][:, tech, c2ti['4 std ($/MWh)']] 
                             *  (1.0 + data['BCET'][:, tech, c2ti['16 Learning exp']] * dw[tech]/data['MEWW'][tech]))
                    data['BCET'][:, tech, c2ti['7 O&M ($/MWh)']] = (
                            data_dt['BCET'][:, tech, c2ti['7 O&M ($/MWh)']] 
                             * (1.0 + data['BCET'][:, tech, c2ti['16 Learning exp']] * dw[tech]/data['MEWW'][tech]))
                    data['BCET'][:, tech, c2ti['8 std ($/MWh)']] = (
                            data_dt['BCET'][:, tech, c2ti['8 std ($/MWh)']]
                            * (1.0 + data['BCET'][:, tech, c2ti['16 Learning exp']] * dw[tech]/data['MEWW'][tech]))


            
            # =================================================================
            # Cost-Supply curves
            # =================================================================  
           
            bcet, bcsc, mewl, mepd, merc, rery, mred, mres = cost_curves(
                data['BCET'], data['MCSC'], data['MEWDX'], data['MEWG'], data['MEWL'], data['MEPD'],
                data['MERC'], time_lag['MERC'], data['RERY'], data['MPTR'], data['MRED'], data['MRES'],
                num_regions, num_techs, num_resources, year, dt, tech_to_resource,
                resource_to_fuel_map, cf_multipliers, gen_tech_indices
                )

            data['BCET'] = bcet
            data['MCSC'] = bcsc
            data['MEWL'] = mewl
            data['MEPD'] = mepd
            data['MERC'] = merc
            data['RERY'] = rery
            data['MRED'] = mred
            data['MRES'] = mres
            annual_resource_demand += mepd * dt
            annual_resource_supply += rery * dt
            
            
            # Take into account curtailment, computed above:
            data["MEWL"] = data["MEWL"] * (1 - data["MCTN"])
            data['BCET'][:, :, c2ti['11 Decision Load Factor']] *= (1 - data["MCTN"])
            
            
            # Calculate levelised cost again
            data = get_lcoe(data, titles, gamma_mode)

            # =================================================================
            # Update the time-loop variables data_dt
            # =================================================================
            
            for var in vars_to_copy:
                data_dt[var] = np.copy(data[var])
        
        data['MEWG'] = annual_generation
        data['MEPD'] = annual_resource_demand
        data['RERY'] = annual_resource_supply
        data['MEWG share'] = divide(data['MEWG'], data['MEWG'].sum(axis=1, keepdims=True))
        data['MEWE'] = data['MEWG'] * data['BCET'][:, :, c2ti['15 Emissions (tCO2/GWh)']] / 1e6

        if not mset_coupling:
            data = get_marginal_fuel_prices_mewp(data, titles, Svar, wind_solar_indices, fuel_price_indices)

        # Investment
        data['MWIY'] = data['MEWI'] * data['BCET'][:, :, c2ti['3 Investment ($/kW)']]
        
    return data
