
import numpy as np
import pandas as pd
from .rates import VasicekShortRate, load_zero_curve
from .utils import discount_factor_from_rates

def price_payer_swaption_via_mc(curve_csv, cfg_csv):
    curve_fn = load_zero_curve(curve_csv)
    cfg = pd.read_csv(cfg_csv).set_index("param")["value"]

    notional = float(cfg["notional"])
    Te = float(cfg["expiry_years"])
    Tm = float(cfg["swap_maturity_years"])
    K = float(cfg["fixed_rate_strike"])
    m = int(cfg["pay_freq_per_year"])
    a = float(cfg["vasicek_a"]); b = float(cfg["vasicek_b"]); s = float(cfg["vasicek_sigma"])
    n_paths = int(cfg["n_paths"]); steps_per_year = int(cfg["steps_per_year"]); seed = int(cfg["seed"])

    r0 = float(curve_fn(0.5))
    model = VasicekShortRate(a=a, b=b, sigma=s, r0=r0, seed=seed)

    T_total = Tm
    r_paths, dt = model.simulate_paths(T_total, steps_per_year=steps_per_year, n_paths=n_paths, antithetic=True)

    n_steps = r_paths.shape[1]-1
    def idx_for_time(t):
        return min(int(round(t/dt)), n_steps)

    expiry_idx = idx_for_time(Te)
    tau = 1.0/m
    pay_times = np.arange(Te + tau, Tm + 1e-12 + tau, tau)
    pay_idx = np.array([idx_for_time(t) for t in pay_times])

    D_paths = np.zeros_like(r_paths)
    for i in range(r_paths.shape[0]):
        D_paths[i] = discount_factor_from_rates(r_paths[i], dt)

    pv = np.zeros(r_paths.shape[0])
    for i in range(r_paths.shape[0]):
        D0 = D_paths[i]
        De = D0[expiry_idx]
        P_e_T = D0[pay_idx] / De
        A = np.sum(tau * P_e_T)
        S = (1.0 - P_e_T[-1]) / A
        payoff_Te = max(S - K, 0.0) * A * notional
        pv[i] = De * payoff_Te

    price = float(np.mean(pv))
    stderr = float(np.std(pv, ddof=1) / np.sqrt(len(pv)))
    return {
        "price": price,
        "std_error": stderr,
        "config": {
            "notional": notional, "expiry": Te, "maturity": Tm, "strike": K, "pay_freq": m,
            "vasicek": {"a":a, "b":b, "sigma":s, "r0": r0},
            "n_paths": r_paths.shape[0], "steps_per_year": steps_per_year, "dt": dt
        }
    }
