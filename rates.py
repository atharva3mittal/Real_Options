
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

class VasicekShortRate:
    """dr_t = a(b - r_t) dt + sigma dW_t; Euler discretization"""
    def __init__(self, a=0.1, b=0.03, sigma=0.01, r0=None, seed=42):
        self.a = a
        self.b = b
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)
        self.r0 = b if r0 is None else r0

    def simulate_paths(self, T, steps_per_year=12, n_paths=10000, antithetic=True):
        dt = 1.0/steps_per_year
        n_steps = int(T*steps_per_year)
        paths = np.zeros((n_paths, n_steps+1))
        paths[:,0] = self.r0
        std = np.sqrt(dt)
        half = n_paths//2 if antithetic else n_paths
        Z = self.rng.standard_normal(size=(half, n_steps))
        if antithetic:
            Z = np.vstack([Z, -Z])
        for t in range(n_steps):
            r_t = paths[:,t]
            dr = self.a*(self.b - r_t)*dt + self.sigma*Z[:,t]*std
            paths[:,t+1] = r_t + dr
        return paths, dt

def load_zero_curve(path):
    df = pd.read_csv(path)
    tenors = df["tenor_years"].values
    zr = df["zero_rate"].values
    return interp1d(tenors, zr, kind="linear", fill_value=(zr[0], zr[-1]), bounds_error=False)
