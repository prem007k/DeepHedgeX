"""
features.py
-----------
Feature construction and normalisation for deep hedging model inputs.

For each (path, time-step) the model receives three normalised inputs:
  1. Moneyness  : S_t / K                  (log-scaled)
  2. BS Delta   : Δ_t from Black-Scholes   (already in [-1, 1])
  3. Previous δ : δ_{t-1} held by the agent
"""

import numpy as np
from src.models.black_scholes import greeks


def build_bs_features(
    price_paths: np.ndarray,
    K: float,
    r: float,
    sigma: float,
    T_total: float,
    option_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pre-compute Black-Scholes prices and deltas for all paths and time steps.

    Parameters
    ----------
    price_paths : np.ndarray, shape (num_paths, num_steps + 1)
    K, r, sigma : float  — option parameters
    T_total     : float  — total time horizon in years
    option_type : str    — 'call' or 'put'

    Returns
    -------
    bs_prices : np.ndarray, shape (num_paths, num_steps + 1)
    bs_deltas : np.ndarray, shape (num_paths, num_steps + 1)
    """
    num_paths, num_time_steps = price_paths.shape
    bs_prices = np.zeros_like(price_paths)
    bs_deltas = np.zeros_like(price_paths)

    dt = T_total / (num_time_steps - 1)

    for t in range(num_time_steps):
        T_rem = max(T_total - t * dt, 0.0)
        S_t = price_paths[:, t]
        for i, s in enumerate(S_t):
            g = greeks(s, K, T_rem, r, sigma, option_type)
            bs_prices[i, t] = g["price"]
            bs_deltas[i, t] = g["delta"]

    return bs_prices, bs_deltas


def normalise_prices(price_paths: np.ndarray, S0: float) -> np.ndarray:
    """Divide all prices by the initial price to get relative levels."""
    return price_paths / S0


def log_moneyness(S: np.ndarray, K: float) -> np.ndarray:
    """Return log(S / K), a standard normalised moneyness measure."""
    return np.log(S / K)
