
import numpy as np

def ann_to_step(rate_annual, dt):
    return (1.0 + rate_annual)**dt - 1.0

def discount_factor_from_rates(r_path, dt):
    """Compute cumulative discount factor D(0, t_k) along a path.
    r_path: array-like (T_steps+1,), instantaneous rate per annum at grid points
    dt: step size in years
    """
    cum = np.cumsum(r_path[:-1] * dt)
    D = np.exp(-np.concatenate(([0.0], cum)))
    return D

def npv(cashflows, discount_factors):
    """Present value of discrete cashflows at grid nodes."""
    return float(np.sum(np.asarray(cashflows) * np.asarray(discount_factors)))
