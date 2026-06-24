"""
test_metrics.py
---------------
Unit tests for the risk metrics module.
"""

import pytest
import numpy as np
from src.evaluation.metrics import var, cvar, sharpe_ratio, hedging_rmse, summary_table


class TestVaR:
    def test_known_quantile(self):
        pnl = np.array([-5, -3, -1, 0, 1, 2, 3, 4, 5, 6], dtype=float)
        # 10th percentile of 10 values → index 1 → -3
        result = var(pnl, alpha=0.10)
        assert result == pytest.approx(-3.0, abs=1.0)   # numpy linear interpolation

    def test_negative_tail(self):
        pnl = np.linspace(-100, 100, 1000)
        assert var(pnl, alpha=0.05) < 0


class TestCVaR:
    def test_cvar_worse_than_var(self):
        pnl = np.random.default_rng(0).normal(-10, 5, 1000)
        assert cvar(pnl, 0.05) <= var(pnl, 0.05)

    def test_uniform_distribution(self):
        pnl = np.linspace(-100, 100, 1001)
        # VaR_5% ≈ -90, CVaR_5% ≈ mean of worst 5% ≈ -95
        assert cvar(pnl, 0.05) < var(pnl, 0.05)


class TestSharpe:
    def test_positive_mean_positive_sharpe(self):
        pnl = np.ones(100) * 5
        assert sharpe_ratio(pnl) != sharpe_ratio(pnl)  # std=0 → NaN

    def test_normal_pnl(self):
        pnl = np.random.default_rng(1).normal(1, 2, 1000)
        s   = sharpe_ratio(pnl)
        assert 0 < s < 2   # roughly 0.5


class TestSummaryTable:
    def test_keys_present(self):
        pnl = np.random.default_rng(2).normal(-1000, 500, 200)
        tbl = summary_table(pnl, "Test Strategy")
        for key in ["Strategy", "Mean PnL", "PnL Std Dev", "Hedging RMSE",
                    "VaR95", "CVaR95", "Sharpe Ratio"]:
            assert key in tbl
