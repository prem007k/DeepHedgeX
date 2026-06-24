"""
metrics.py
----------
Risk and performance metrics for hedging strategy evaluation.

All functions accept 1-D NumPy arrays of P&L values and return scalars.
"""

import numpy as np


def mean_pnl(pnl: np.ndarray) -> float:
    """Mean P&L across all paths."""
    return float(np.mean(pnl))


def std_pnl(pnl: np.ndarray) -> float:
    """Standard deviation of P&L."""
    return float(np.std(pnl))


def var(pnl: np.ndarray, alpha: float = 0.05) -> float:
    """
    Value at Risk at confidence level (1 - alpha).

    Returns the alpha-quantile of the P&L distribution (a negative number
    when the tail is a loss).
    """
    return float(np.quantile(pnl, alpha))


def cvar(pnl: np.ndarray, alpha: float = 0.05) -> float:
    """
    Conditional Value at Risk (Expected Shortfall) at confidence level (1-alpha).

    Returns the mean P&L of all paths below the VaR threshold.
    """
    var_level = var(pnl, alpha)
    tail = pnl[pnl <= var_level]
    return float(np.mean(tail)) if len(tail) > 0 else var_level


def hedging_rmse(pnl: np.ndarray) -> float:
    """
    Root mean square of P&L values, treating zero as the ideal (no loss, no gain).
    Measures how far the hedging outcome deviates from perfect replication.
    """
    return float(np.sqrt(np.mean(pnl**2)))


def sharpe_ratio(pnl: np.ndarray) -> float:
    """
    Sharpe ratio of the P&L series (mean / std). Returns NaN if std == 0.
    """
    s = std_pnl(pnl)
    if s == 0:
        return float("nan")
    return mean_pnl(pnl) / s


def transaction_cost_total(
    deltas: np.ndarray,
    S_paths: np.ndarray,
    cost_rate: float,
) -> float:
    """
    Compute total transaction costs across all paths.

    cost_rate : proportional cost per unit of underlying traded (e.g. 0.001)
    """
    delta_changes = np.abs(np.diff(deltas, axis=1))
    return float(np.sum(delta_changes * S_paths[:, 1:] * cost_rate))


def summary_table(pnl: np.ndarray, label: str = "", alpha: float = 0.05) -> dict:
    """
    Return a dict of all key metrics for a hedging strategy's P&L array.
    """
    return {
        "Strategy"       : label,
        "Mean PnL"       : round(mean_pnl(pnl), 2),
        "PnL Std Dev"    : round(std_pnl(pnl), 3),
        "Hedging RMSE"   : round(hedging_rmse(pnl), 2),
        f"VaR{int((1-alpha)*100)}" : round(var(pnl, alpha), 2),
        f"CVaR{int((1-alpha)*100)}": round(cvar(pnl, alpha), 2),
        "Sharpe Ratio"   : round(sharpe_ratio(pnl), 4),
    }
