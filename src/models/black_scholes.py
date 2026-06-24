"""
black_scholes.py
----------------
Black-Scholes option pricing model with Greeks calculation.

Supports European call and put options. All pricing functions assume
continuous dividends are absent and use the standard risk-neutral measure.
"""

import numpy as np
from scipy.stats import norm


def price(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """
    Compute Black-Scholes option price.

    Parameters
    ----------
    S : float
        Current underlying asset price.
    K : float
        Strike price.
    T : float
        Time to expiration in years.
    r : float
        Risk-free interest rate (annualised).
    sigma : float
        Volatility of the underlying (annualised).
    option_type : str
        'call' or 'put'.

    Returns
    -------
    float
        Theoretical option price.
    """
    if T <= 0:
        if option_type == "call":
            return max(0.0, S - K)
        return max(0.0, K - S)

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got: {option_type!r}")


def greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> dict:
    """
    Compute Black-Scholes Greeks: Delta, Gamma, Theta, Vega.

    Returns a dict with keys: price, delta, gamma, theta, vega.
    """
    if T <= 0:
        delta = (1.0 if S > K else 0.0) if option_type == "call" else (-1.0 if S < K else 0.0)
        return {"price": price(S, K, T, r, sigma, option_type),
                "delta": delta, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (S * sigma * np.sqrt(T))
    vega  = S * pdf_d1 * np.sqrt(T)

    if option_type == "call":
        opt_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        theta = (-(S * pdf_d1 * sigma) / (2 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * norm.cdf(d2))
    else:
        opt_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1
        theta = (-(S * pdf_d1 * sigma) / (2 * np.sqrt(T))
                 + r * K * np.exp(-r * T) * norm.cdf(-d2))

    return {"price": opt_price, "delta": delta, "gamma": gamma, "theta": theta, "vega": vega}


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    tol: float = 1e-5,
    max_iter: int = 200,
) -> float:
    """
    Compute implied volatility via bisection search.

    Returns the volatility σ such that BS(σ) ≈ market_price.
    Returns NaN if convergence fails (e.g. market_price is below intrinsic value).
    """
    if T <= 0:
        return 0.0

    intrinsic = max(0.0, S - K) if option_type == "call" else max(0.0, K - S)
    if market_price < intrinsic - tol:
        return float("nan")

    lo, hi = 1e-4, 5.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        bs = price(S, K, T, r, mid, option_type)
        diff = bs - market_price
        if abs(diff) < tol or (hi - lo) < tol:
            return mid
        if diff < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
