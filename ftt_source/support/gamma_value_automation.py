"""
Femke Nijsse, Rosie Hayward and Ian Burton. 

A simulated annealing algorithm for finding the gamma values used in FTT simulations.

This algorithm should find the values of gamma such that the diffusion of shares
is smooth across the boundary between the historical and simulated period.

For the power sector, MWKA (exogenous capacity) is automatically set to -1 during calibration so that
exogenous capacity constraints do not interfere with the gamma optimisation.

The data gets saved into the Inputs folder, and needs to be manually copied into the Masterfiles (to be further automated when data structures are finalised.)

"""

# %%
# Third party imports
import numpy as np
import os
from copy import deepcopy
from pathlib import Path

# Go two levels up: Support → ftt_source → repo root
repo_root = Path(__file__).resolve().parents[2]
os.chdir(repo_root)

from ftt_source import model_class
from ftt_source.Power.ftt_p_lcoe import get_lcoe


# %%

def get_model_maps(model):
    """Return a small dict of commonly used model title mappings and cache it on the model.

    The function is intentionally simple: it builds the mappings once and stores them on
    the model as ``_cached_maps`` so repeated calls are cheap.
    """
    if hasattr(model, '_cached_maps') and isinstance(model._cached_maps, dict):
        return model._cached_maps

    maps = {}
    ms = model.titles.get('Models_short', [])
    maps['shares'] = dict(zip(ms, model.titles.get('shares_var', [])))
    maps['costs'] = dict(zip(ms, model.titles.get('Cost_var', [])))
    maps['gamma_inds'] = dict(zip(ms, model.titles.get('Gamma_ind', [])))
    maps['histend'] = dict(zip(ms, model.titles.get('histend_var', [])))
    maps['gamma_value'] = dict(zip(ms, model.titles.get('Gamma_Value', [])))
    maps['techs'] = dict(zip(ms, model.titles.get('tech_var', [])))

    model._cached_maps = maps
    return maps


def set_timeline(model, modules_to_assess):
    "Run the models in parallel, so that the final year of the timeline is the max of histend"
    
    # Make sure the timeline in the settings file at least covers this range!
    maps = get_model_maps(model)
    histend_vars = maps['histend']
    
    max_end = np.max([model.histend[histend_vars[mod]] for mod in modules_to_assess]) + 5
    
    return np.arange(2010, max_end)

def initialise_state(model, power_history=None):
    """Initialise fitting state, optionally saving history for a Power-only fit.

    Rebuild the history after any change to model inputs or historical cutoffs.
    """
    
    scenario = 'S0'
    if power_history is not None:
        power_history.clear()

    # Create maps from model to specific variable name
    maps = get_model_maps(model)
    share_vars = maps['shares']
    cost_vars = maps['costs']
    gamma_inds = maps['gamma_inds']
    techs_vars = maps['techs']

    # Initialising dictionary for state variable
    state = {}
    
    # Establish timeline
    # Note: for power, we must start in 2010, otherwise things go wrong, in this model version. Why?
    model.timeline = set_timeline(model, modules_to_assess)
    
    # Set up various empty values 
    for mod in modules_to_assess:
        print(f"Initialising for model {mod}")
        
        N_regions = len(model.titles['RTI_short'])
        N_techs = len(model.titles[techs_vars[mod]])
      
        # Initialise state variable dict per model
        state[mod] = {}
            
        state[mod][share_vars[mod]] = np.zeros(
            (N_regions, N_techs, len(model.timeline))
        )

        state[mod]['gamma'] = np.zeros((N_regions, N_techs))
        state[mod]['gamma_lag'] = np.zeros_like(state[mod]['gamma'])

        # Create container for rate of change (roc) vars
        state[mod]['roc_diff'] = np.zeros((N_regions, N_techs))

        state[mod]['hist_share_avg'] = np.zeros((N_regions, N_techs))
        state[mod]['score'] =  np.zeros((N_regions, N_techs))
        state[mod]['score_lag'] =  np.zeros((N_regions, N_techs))

    # Set all gamma values to zero
    for mod in modules_to_assess:
        
        model.input[scenario][cost_vars[mod]][:, :, gamma_inds[mod]] = 0

    # Disable exogenous capacity for FTT-P: -1 means the constraint is inactive.
    # Without this, MWKA (e.g. exogenous capacity in the simulation period from incomplete data) 
    # fights the gamma optimisation and produces spuriously gamma values
    
    if 'FTT-P' in modules_to_assess:
        model.input[scenario]['MWKA'][:] = -1
          
    # Loop through timeline
    for year_index, year in enumerate(model.timeline):
        
        # Solve the model for each year
        model.variables, model.lags = model.solve_year(year, year_index, scenario)
            
        # Save initial values of interest
        for mod in modules_to_assess:
        
            # Read in the historical and simulated shares
            var = share_vars[mod]
            state[mod][var][:, :, year_index] = model.variables[var]
        
            # Compute the rate of change and score from the shares variable
            state[mod]["rate of change"] = compute_roc(state, share_vars, mod)            
            state[mod]["roc_diff"], state[mod]["hist_share_avg"] = compute_roc_logit(state, model, mod)
            state[mod]["score"] = compute_scores(state, mod)

        if power_history is not None and year == model.histend['MEWG']:
            power_history['year_index'] = year_index
            power_history['variables'] = {
                var: values.copy() for var, values in model.variables.items()
            }
            power_history['shares'] = state['FTT-P'][share_vars['FTT-P']][:, :, :year_index + 1].copy()

    return state
# %%
def run_model(state, model, power_history=None):
    """Evaluate gammas, optionally reusing history from initialise_state."""
    scenario = 'S0'

    # Identify the model vars needed
    maps = get_model_maps(model)
    share_vars = maps['shares']
    cost_vars = maps['costs']
    gamma_inds = maps['gamma_inds']
  
    model.timeline = set_timeline(model, modules_to_assess)
    
    # Loop through all FTT mods to update gamma values
    for mod in modules_to_assess:
            
        model.input[scenario][cost_vars[mod]][:, :, gamma_inds[mod]] = (
            state[mod]['gamma']
        )

    start_index = 0
    if power_history is not None:
        # Only costs depend on gamma during Power's historical period.
        model.variables = {
            var: values.copy() for var, values in power_history['variables'].items()
        }
        model.variables[cost_vars['FTT-P']][:, :, gamma_inds['FTT-P']] = state['FTT-P']['gamma']
        model.variables = get_lcoe(model.variables, model.titles, model.power_settings['gamma_mode'])
        start_index = power_history['year_index'] + 1
        state['FTT-P'][share_vars['FTT-P']][:, :, :start_index] = power_history['shares']

    # Keep original year indices when resuming from the historical boundary.
    for year_index in range(start_index, len(model.timeline)):
        year = model.timeline[year_index]
    
        # Solve the model for each year
        model.variables, model.lags = model.solve_year(year, year_index, scenario)
        
        for mod in modules_to_assess:
            
            # Save share vars for each mod
            state[mod][share_vars[mod]][:, :, year_index] = (
                 model.variables[share_vars[mod]] )
    
    for mod in modules_to_assess:
        
        # Define the ROC variable for each model
        state[mod]["rate of change"] = compute_roc(state, share_vars, mod)        
        state[mod]['roc_diff'], _ = compute_roc_logit(state, model, mod)
        state[mod]['score'] = compute_scores(state, mod)
        
    return state


def compute_roc(state, share_vars, mod):
    '''Compute the first differences (rate of change)'''
    roc = state[mod][share_vars[mod]][:, :, 1:] - state[mod][share_vars[mod]][:, :, :-1]
    
    return roc

def compute_roc_logit(state, model, mod, epsilon=1e-6, sim_window=5):
    """
    Computes the difference in logit-share trend slopes across the histend boundary.

    Uses OLS linear regression on logit(s) = log(s / (1-s)), which is the correct
    linearising transform for logistic (S-curve) diffusion:
      - Moderate-to-large shares (e.g. wind at 15-30%): log(s) flattens
        artificially; logit does not.
      - New/emerging technologies: logit(epsilon) is a large negative constant,
        so its OLS slope is zero (correctly: "not growing yet").

    Both slopes use fixed sim_window-year windows (five years by default).
    Both trend windows include the last historical year as their shared boundary.

    FTT-Tr uses TDA1, a per-country variable for the last year of historical
    share data, so the boundary index is looked up per region.
    """
    timeline = model.timeline
    maps = get_model_maps(model)
    share_vars = maps['shares']
    histend_vars = maps['histend']

    # Shape: (regions, techs, years)
    shares = state[mod][share_vars[mod]]
    s_safe = np.clip(shares, epsilon, 1 - epsilon)
    logit_shares = np.log(s_safe / (1 - s_safe))

    N_regions, N_techs = shares.shape[:2]

    def ols_slope_fixed(ls_window):
        """OLS slope over last axis for a fixed window."""
        w = ls_window.shape[-1]
        t = np.arange(w, dtype=float) - (w - 1) / 2.0
        ss = np.dot(t, t)
        return np.sum((ls_window - ls_window.mean(axis=-1, keepdims=True)) * t, axis=-1) / ss

    if mod == 'FTT-Tr':
        # Per-country boundary: TDA1 records the last historical year per region
        hist_end_years = model.input['S0']['TDA1'].astype(int)
        slope_hist     = np.zeros((N_regions, N_techs))
        slope_sim      = np.zeros((N_regions, N_techs))
        avg_share_hist = np.zeros((N_regions, N_techs))
        for r in range(N_regions):
            mid_r  = np.where(timeline == hist_end_years[r])[0][0]
            avail  = min(sim_window, mid_r)
            hist_start = max(0, mid_r + 1 - sim_window)
            slope_hist[r]     = ols_slope_fixed(logit_shares[r, :, hist_start:mid_r+1])
            slope_sim[r]      = ols_slope_fixed(logit_shares[r, :, mid_r:mid_r+sim_window])
            avg_share_hist[r] = np.mean(shares[r, :, mid_r-avail:mid_r+1], axis=-1)
    else:
        # Uniform boundary for all regions
        hist_end_year = model.histend[histend_vars[mod]]
        mid   = np.where(timeline == hist_end_year)[0][0]
        avail = min(sim_window, mid)
        hist_start = max(0, mid + 1 - sim_window)
        slope_hist     = ols_slope_fixed(logit_shares[:, :, hist_start:mid+1])
        slope_sim      = ols_slope_fixed(logit_shares[:, :, mid:mid+sim_window])
        avg_share_hist = np.mean(shares[:, :, mid-avail:mid+1], axis=-1)

    # The 'physics' difference: mismatch in trend growth rate across the boundary
    diff = slope_sim - slope_hist

    # Mask out techs that aren't present (avoid chasing noise)
    diff = np.where(avg_share_hist <= epsilon, 0, diff)

    return diff, avg_share_hist



def adjust_gamma_values_simulated_annealing(state, mod, it, search):
    """Propose one region's gammas, guided by its historical trend mismatch."""
    if it == 0:
        search['regions'] = np.flatnonzero(
            np.any(state[mod]['hist_share_avg'] > 1e-6, axis=1)
        )
        if search['regions'].size == 0:
            raise ValueError(f"No historical shares available for gamma fitting: {mod}")
        search['visits'] = np.zeros(state[mod]['gamma'].shape[0], dtype=int)
    regions = search['regions']
    if it % len(regions) == 0:
        search['order'] = np.random.permutation(regions)
    region = int(search['order'][it % len(regions)])
    active = state[mod]['hist_share_avg'][region] > 1e-6
    step = starting_step_size * decay_rate_steps ** search['visits'][region]
    search['visits'][region] += 1
    noise = np.random.normal(0, step, size=state[mod]['gamma'].shape[1])
    difference = state[mod]['roc_diff'][region]
    delta = 0.5 * noise + 0.5 * step * np.sign(difference)
    gamma = state[mod]['gamma'][region].copy()
    gamma[active] += delta[active]
    gamma[~active] = 0
    gamma = np.clip(gamma, -1, 1)
    gamma[active] -= 0.05 * gamma[active].mean()
    state[mod]['gamma'][region] = np.clip(gamma, -1, 1)
    return state

def compute_scores(state, mod):
    """
    Computes a score that balances global and local fit,
    weighted by the importance (sqrt of share) of each technology.
    """
    roc_diff = state[mod]['roc_diff']
    gamma = state[mod]['gamma']
    shares = state[mod]['hist_share_avg']
    
    # 1. Importance Weighting (Square Root)
    # This ensures big techs are prioritized without ignoring small ones.
    weights = np.sqrt(shares + 0.01)
    
    # 2. Local Score
    # We squash the weighted error so one bad tech doesn't dominate everything
    weighted_error = -np.abs(roc_diff) * weights
    local_score = np.tanh(weighted_error) - lambda_reg * (gamma**2)
    
    # 3. Global Score (Region-level performance)
    # Encourages the algorithm to fix the 'worst' regions first
    active_mask = (shares > 1e-5)
    region_error = np.sum(np.abs(roc_diff) * weights * active_mask, axis=1)
    counts = np.maximum(np.count_nonzero(active_mask, axis=1), 1)
    global_score = -region_error / counts
    
    # Combine (using tanh again on global to keep scales comparable)
    combined = (1 - global_weight) * local_score + global_weight * np.tanh(global_score[:, np.newaxis])
    
    return combined


def get_mean_score(state, modules, score_key='score'):
    """Average module objectives without weighting by the number of technologies."""
    score = np.mean([np.mean(state[mod][score_key]) for mod in modules])
    if not np.isfinite(score):
        raise ValueError("Nonfinite gamma calibration objective")
    return float(score)


def accept_or_reject_gamma_changes(state, modules, sweeps, T0):
    """Accept or reject the complete evaluated proposal, not individual cells."""
    change = get_mean_score(state, modules) - get_mean_score(state, modules, 'score_lag')
    temperature = T0 * cooling_rate**sweeps
    return change >= 0 or (
        temperature > 0 and np.random.random() < np.exp(change / temperature)
    )


def set_initial_temperature(state, model, mod):
    """ Set the initial temperature T0 based on the typical change in score
    between the first two iterations
    """
    
    score = state[mod]['score']
    score_lag = state[mod]['score_lag']
    
    # Rule of thumb is to divide by 5. Ignoring non-zero values
    non_zero_mask = (score != 0) & (score_lag != 0)
    
    differences = np.abs(score - score_lag)
    T0 = np.mean(differences[non_zero_mask]) / 5 if non_zero_mask.any() else 0
    if T0 == 0 and np.any(differences > 0):
        print(f"Initial proposal for {mod} only changed previously zero scores; using all score changes for temperature")
        T0 = np.mean(differences) / 5
    
    if T0 == 0 or np.isnan(T0):
        raise ValueError(f'T0 is {T0}. Is the module {mod} included in the settings.ini file?')
    
    return T0 


# %%
def gamma_auto(model):
    """Search a fixed iteration budget and return the best evaluated full solution.

    Zero gammas are included as the baseline. Small movements or rejected
    proposals are not evidence of convergence.
    """
    power_only = (
        modules_to_assess == ['FTT-P']
        and [mod.strip() for mod in model.ftt_modules.split(',')] == ['FTT-P']
    )
    power_history = {} if power_only else None
    state = initialise_state(model, power_history)
    run_history = {}
    for mod in modules_to_assess:
        run_history[mod] = {}
        N_regions = len(model.titles['RTI_short'])
        N_techs = state[mod]['gamma'].shape[1]
        run_history[mod]['gamma'] = np.zeros((total_runs, N_regions, N_techs))
        run_history[mod]['score'] = np.zeros((total_runs, N_regions, N_techs))

    for run in range(total_runs):
        if run > 0:
            state = initialise_state(model, power_history)
        best_state = deepcopy(state)
        best_score = get_mean_score(state, modules_to_assess)
        temperature = 0.001
        # Visits advance even when a gamma proposal is rejected.
        proposal_search = {mod: {} for mod in modules_to_assess}
        regions_per_sweep = max(
            np.count_nonzero(np.any(state[mod]['hist_share_avg'] > 1e-6, axis=1))
            for mod in modules_to_assess
        )
        if regions_per_sweep == 0:
            raise ValueError("No historical shares available for gamma fitting")

        for it in range(max_it):
            previous_state = deepcopy(state)
            for mod in modules_to_assess:
                state[mod]['gamma_lag'] = state[mod]['gamma'].copy()
                state[mod]['score_lag'] = state[mod]['score'].copy()
                state = adjust_gamma_values_simulated_annealing(state, mod, it, proposal_search[mod])
            state = run_model(state, model, power_history)
            if it == 0:
                temperature = np.mean([
                    set_initial_temperature(state, model, mod) for mod in modules_to_assess
                ])
            if not accept_or_reject_gamma_changes(
                state, modules_to_assess, it / regions_per_sweep, temperature
            ):
                state = previous_state
            score = get_mean_score(state, modules_to_assess)
            if score > best_score:
                best_state, best_score = deepcopy(state), score
            if it % 50 == 0:
                print(f"Run {run}, iteration {it}: score {score:.6f}, best {best_score:.6f}")

        state = run_model(best_state, model, power_history)
        for mod in modules_to_assess:
            run_history[mod]['gamma'][run] = state[mod]['gamma']
            run_history[mod]['score'][run] = state[mod]['score']
        print(f"Run {run}: completed {max_it} iterations, best score {best_score:.6f}")
    return state, run_history
#%%
if __name__ == "__main__":
    model = model_class.RunFTT()

    # Compute gamma values for models turned on in settings.ini
    modules_to_assess = [x.strip() for x in model.ftt_modules.split(',')]


    # %% Run combined function

    total_runs = 1
    max_it = 400
    lambda_reg = 0.05  # Regularisation strength
    starting_step_size = 0.3
    decay_rate_steps = 0.96 
    cooling_rate = 0.94  # Temperature multiplier per regional sweep
    global_weight = 0.5

    state, run_history = gamma_auto(model)

def select_best_gamma_values(run_history, modules_to_assess, state, model):
    """Mix final regional winners, then evaluate their actual combined scores."""
    for mod in modules_to_assess:
        scores = np.mean(run_history[mod]['score'], axis=2)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite saved gamma calibration scores")
        best_runs = np.argmax(scores, axis=0)
        regions = np.arange(scores.shape[1])
        state[mod]['gamma'] = run_history[mod]['gamma'][best_runs, regions].copy()
    state = run_model(state, model)
    for mod in modules_to_assess:
        run_history[mod]['best gamma'] = state[mod]['gamma'].copy()
        run_history[mod]['best score'] = state[mod]['score'].copy()
    return run_history


if __name__ == "__main__":
    run_history = select_best_gamma_values(run_history, modules_to_assess, state, model)

    for mod in modules_to_assess:
        print(f"Mean best score {mod}: {np.mean(run_history[mod]['best score']):.3f}")



    # %% Save almost to the right format (I'm naming the gamma row the same for each model.. )
    import csv

    # How many empty placeholders are in the masterfiles?
    n_placeholders = {"FTT-P": 11, "FTT-Tr": 4, "FTT-Fr": 0, "FTT-H": 7}
    for mod in modules_to_assess:
        data = run_history[mod]['best gamma'].T
        zeros = np.zeros((n_placeholders[mod], data.shape[1]))
        expanded_data = np.vstack([data, zeros])
        rounded_data = np.round(expanded_data, 2)
        
        # Save to CSV with mixed types
        with open(f"Inputs/{mod}_gamma.csv", "w", newline="") as f:
            writer = csv.writer(f)
            
            # Write four empty lines for easier copy-paste
            for _ in range(4):
                writer.writerow([])
            
            for region in range(data.shape[1]):
                writer.writerow(["Gamma"])       # Write string row separately
                writer.writerows(rounded_data[:, region, np.newaxis])  # Write numerical data
 