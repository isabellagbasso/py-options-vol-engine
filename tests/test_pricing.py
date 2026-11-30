import numpy as np
from src.vol_engine.black_scholes import call_price, put_price, greeks

def test_put_call_parity():
    S, K, T, r, sigma = 100.0, 105.0, 1.0, 0.05, 0.20
    c = call_price(S, K, T, r, sigma)
    p = put_price(S, K, T, r, sigma)
    assert np.isclose(c - p, S - K * np.exp(-r * T), atol=1e-8)

def test_delta_put_call_relation():
    S, K, T, r, sigma = 100.0, 100.0, 0.5, 0.03, 0.25
    c_delta = greeks(S, K, T, r, sigma, "call")["delta"]
    p_delta = greeks(S, K, T, r, sigma, "put")["delta"]
    assert np.isclose(c_delta - p_delta, 1.0, atol=1e-8)
from src.vol_engine.implied_vol import implied_volatility

def test_implied_vol_roundtrip():
    S, K, T, r, true_sigma = 100.0, 105.0, 0.75, 0.04, 0.32
    mkt_price = call_price(S, K, T, r, true_sigma)
    solved_iv = implied_volatility(mkt_price, S, K, T, r, "call")
    assert np.isclose(solved_iv, true_sigma, atol=1e-7)
