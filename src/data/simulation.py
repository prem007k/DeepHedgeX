"""
simulation.py
-------------
Geometric Brownian Motion path generation for Monte Carlo option pricing
and deep hedging training data synthesis.
"""

import numpy as np


def generate_gbm_paths(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    num_steps: int,
    num_paths: int,
    seed: int | None = 42,
) -> np.ndarray:
    """
    Simulate asset price paths under Geometric Brownian Motion.

    Uses the exact log-normal transition:
        S_{t+dt} = S_t * exp((μ - σ²/2)*dt + σ*√dt*Z),  Z ~ N(0,1)

    Parameters
    ----------
    S0 : float
        Initial asset price.
    mu : float
        Drift (use risk-free rate r for risk-neutral pricing).
    sigma : float
        Annual volatility.
    T : float
        Total simulation horizon in years.
    num_steps : int
        Number of discrete time steps.
    num_paths : int
        Number of independent paths to generate.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (num_paths, num_steps + 1)
        Simulated price paths including the initial price S0.
    """
    rng = np.random.default_rng(seed)
    dt = T / num_steps

    Z = rng.standard_normal((num_paths, num_steps))
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

    paths = np.empty((num_paths, num_steps + 1))
    paths[:, 0] = S0
    np.exp(log_returns, out=paths[:, 1:])
    np.cumprod(paths, axis=1, out=paths)

    return paths


def compute_time_grid(T: float, num_steps: int) -> np.ndarray:
    """Return an array of time points [0, dt, 2*dt, ..., T]."""
    return np.linspace(0.0, T, num_steps + 1)
