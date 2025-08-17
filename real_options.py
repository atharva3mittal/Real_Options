
import numpy as np

def simulate_gbm_paths(S0, mu, sigma, T_years, steps_per_year, n_paths, antithetic=True, seed=123):
    dt = 1.0/steps_per_year
    n_steps = int(T_years*steps_per_year)
    rng = np.random.default_rng(seed)
    half = n_paths//2 if antithetic else n_paths
    Z = rng.standard_normal(size=(half, n_steps))
    if antithetic:
        Z = np.vstack([Z, -Z])
    paths = np.zeros((Z.shape[0], n_steps+1))
    paths[:,0] = S0
    for t in range(n_steps):
        paths[:,t+1] = paths[:,t]*np.exp((mu - 0.5*sigma*sigma)*dt + sigma*np.sqrt(dt)*Z[:,t])
    return paths, dt

def cashflows_from_price_path(price_path, start_idx, dt, horizon_years, steps_per_year,
                              capacity_units, var_cost, fixed_opex, tax_rate):
    n_steps = len(price_path)-1
    T_steps = int(horizon_years*steps_per_year)
    annual_idx = np.arange(steps_per_year, T_steps+1, steps_per_year)
    annual_idx = annual_idx[annual_idx > start_idx]
    cfs = np.zeros(T_steps+1)
    for k in annual_idx:
        p = price_path[k]
        gross = max(p - var_cost, 0.0) * capacity_units
        op_profit = gross - fixed_opex
        after_tax = op_profit*(1.0 - tax_rate) if op_profit>0 else op_profit
        cfs[k] = after_tax
    return cfs

def present_value_of_series(cashflows, r_annual, dt):
    times = np.arange(len(cashflows))*dt
    disc = np.exp(-r_annual*times)
    return float(np.sum(cashflows * disc))

def lsm_deferral_value(price_paths, dt, steps_per_year, horizon_years, max_deferral_years,
                       capacity_units, var_cost, fixed_opex, tax_rate, capex_initial, r):
    T_steps = int(horizon_years*steps_per_year)
    exercise_times_years = list(range(0, max_deferral_years+1))
    exercise_idx = [int(y*steps_per_year) for y in exercise_times_years]

    n_paths = price_paths.shape[0]
    immediate = {idx: np.zeros(n_paths) for idx in exercise_idx}
    for idx in exercise_idx:
        for i in range(n_paths):
            cfs = cashflows_from_price_path(price_paths[i], start_idx=idx, dt=dt,
                                            horizon_years=horizon_years, steps_per_year=steps_per_year,
                                            capacity_units=capacity_units, var_cost=var_cost,
                                            fixed_opex=fixed_opex, tax_rate=tax_rate)
            pv = present_value_of_series(cashflows=cfs, r_annual=r, dt=dt)
            immediate[idx][i] = pv - capex_initial

    values = np.zeros((n_paths, T_steps+1))
    exercise_choice = -np.ones(n_paths, dtype=int)

    last_idx = exercise_idx[-1]
    itm = immediate[last_idx] > 0
    values[itm, last_idx] = immediate[last_idx][itm]
    exercise_choice[itm] = last_idx

    for idx in reversed(exercise_idx[:-1]):
        cont = values[:, idx+1]*np.exp(-r*dt)
        itm = immediate[idx] > 0
        X = price_paths[itm, idx][:,None]
        if np.sum(itm) >= 3:
            A = np.concatenate([np.ones_like(X), X, X**2], axis=1)
            beta, *_ = np.linalg.lstsq(A, cont[itm], rcond=None)
            cont_hat = (A @ beta)
            ex = np.zeros(n_paths, dtype=bool)
            # indices within itm that should exercise
            choose = immediate[idx][itm] >= cont_hat
            ex_paths = np.where(itm)[0][choose]
            ex[ex_paths] = True
        else:
            ex = itm

        for i in range(n_paths):
            if exercise_choice[i] >= 0:
                values[i, idx] = values[i, idx+1]*np.exp(-r*dt)
            else:
                if ex[i]:
                    values[i, idx] = immediate[idx][i]
                    exercise_choice[i] = idx
                else:
                    values[i, idx] = values[i, idx+1]*np.exp(-r*dt)

    V0 = float(np.mean(values[:,0]))
    stderr = float(np.std(values[:,0], ddof=1)/np.sqrt(n_paths))
    chosen_years = np.where(exercise_choice>=0, exercise_choice/steps_per_year, np.nan)
    return {"value": V0, "std_error": stderr, "exercise_years": chosen_years}

def expansion_option_value(price_paths, dt, steps_per_year, horizon_years, expansion_time_years,
                           base_capacity, extra_capacity, var_cost, fixed_opex, tax_rate,
                           capex_initial, capex_expansion, r):
    n_paths = price_paths.shape[0]
    exp_idx = int(expansion_time_years*steps_per_year)

    base_values = np.zeros(n_paths)
    for i in range(n_paths):
        cfs_base = cashflows_from_price_path(price_paths[i], start_idx=0, dt=dt,
                                             horizon_years=horizon_years, steps_per_year=steps_per_year,
                                             capacity_units=base_capacity, var_cost=var_cost,
                                             fixed_opex=fixed_opex, tax_rate=tax_rate)
        base_values[i] = present_value_of_series(cashflows=cfs_base, r_annual=r, dt=dt) - capex_initial

    incr_values = np.zeros(n_paths)
    for i in range(n_paths):
        cfs_incr = cashflows_from_price_path(price_paths[i], start_idx=exp_idx, dt=dt,
                                             horizon_years=horizon_years, steps_per_year=steps_per_year,
                                             capacity_units=extra_capacity, var_cost=var_cost,
                                             fixed_opex=0.0, tax_rate=tax_rate)
        pv_incr = present_value_of_series(cashflows=cfs_incr, r_annual=r, dt=dt) - capex_expansion*np.exp(-r*(expansion_time_years))
        incr_values[i] = max(pv_incr, 0.0)

    V0 = float(np.mean(base_values + incr_values))
    stderr = float(np.std(base_values + incr_values, ddof=1)/np.sqrt(n_paths))
    return {"value": V0, "std_error": stderr}
