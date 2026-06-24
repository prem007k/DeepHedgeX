"""
test_black_scholes.py
---------------------
Unit tests for the Black-Scholes pricing and Greeks module.
"""

import pytest
import numpy as np
from src.models.black_scholes import price, greeks, implied_volatility


class TestPrice:
    def test_call_at_expiry_itm(self):
        assert price(110, 100, 0, 0.05, 0.2, "call") == pytest.approx(10.0)

    def test_put_at_expiry_itm(self):
        assert price(90, 100, 0, 0.05, 0.2, "put") == pytest.approx(10.0)

    def test_call_at_expiry_otm(self):
        assert price(90, 100, 0, 0.05, 0.2, "call") == pytest.approx(0.0)

    def test_put_at_expiry_otm(self):
        assert price(110, 100, 0, 0.05, 0.2, "put") == pytest.approx(0.0)

    def test_call_positive(self):
        assert price(100, 100, 1.0, 0.05, 0.2, "call") > 0

    def test_put_call_parity(self):
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        c = price(S, K, T, r, sigma, "call")
        p = price(S, K, T, r, sigma, "put")
        # C - P = S - K*exp(-rT)
        lhs = c - p
        rhs = S - K * np.exp(-r * T)
        assert lhs == pytest.approx(rhs, rel=1e-6)

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError):
            price(100, 100, 1.0, 0.05, 0.2, "straddle")


class TestGreeks:
    def test_call_delta_range(self):
        g = greeks(100, 100, 1.0, 0.05, 0.2, "call")
        assert 0.0 < g["delta"] < 1.0

    def test_put_delta_range(self):
        g = greeks(100, 100, 1.0, 0.05, 0.2, "put")
        assert -1.0 < g["delta"] < 0.0

    def test_gamma_positive(self):
        g = greeks(100, 100, 1.0, 0.05, 0.2, "call")
        assert g["gamma"] > 0

    def test_same_gamma_call_put(self):
        gc = greeks(100, 100, 1.0, 0.05, 0.2, "call")
        gp = greeks(100, 100, 1.0, 0.05, 0.2, "put")
        assert gc["gamma"] == pytest.approx(gp["gamma"], rel=1e-6)


class TestImpliedVolatility:
    def test_roundtrip(self):
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.25
        mkt_price = price(S, K, T, r, sigma, "call")
        recovered = implied_volatility(mkt_price, S, K, T, r, "call")
        assert recovered == pytest.approx(sigma, rel=1e-3)

    def test_atm_call(self):
        mkt_price = price(100, 100, 0.5, 0.05, 0.3, "call")
        iv = implied_volatility(mkt_price, 100, 100, 0.5, 0.05, "call")
        assert iv == pytest.approx(0.3, rel=1e-3)
