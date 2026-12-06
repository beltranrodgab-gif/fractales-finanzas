import numpy as np
from system_d.ev import expected_values, round_trip_cost, WinLossModel

COSTS = dict(commission=0.0001, half_spread_big=0.0003, half_spread_small=0.0007, slippage=0.0002, big_dollar_volume=5e7)

def test_ev_formula():
    l, s = expected_values(np.array([0.6]), np.array([0.02]), np.array([0.02]), np.array([0.001]), 0.0252, 10)
    assert np.isclose(l[0], 0.6 * 0.02 - 0.4 * 0.02 - 0.001)
    assert np.isclose(s[0], 0.4 * 0.02 - 0.6 * 0.02 - 0.001 - 0.0252 * 10 / 252)

def test_costs_by_liquidity():
    c = round_trip_cost(np.array([1e8, 1e7]), COSTS)
    assert np.allclose(c, [2 * 0.0006, 2 * 0.0010])

def test_model_learns_signal_and_no_signal():
    rng = np.random.default_rng(0); n = 40000
    X = rng.normal(size=(n, 3)); fwd = 0.01 * X[:, 0] + 0.02 * rng.normal(size=n)
    p, W, L = WinLossModel(C=1.0, sample=20000).fit(X, fwd).predict(X)
    assert np.corrcoef(p, X[:, 0])[0, 1] > 0.9 and (W > 0).all() and (L > 0).all()
    p2, *_ = WinLossModel(C=0.1, sample=20000).fit(X, 0.02 * rng.normal(size=n)).predict(X)
    assert p2.std() < 0.02                                          # pure noise → nearly flat probabilities
