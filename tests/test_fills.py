"""TRIALS row 86: fund_engine.simulate entry variants. Only the simulator's source is executed (no downloads)."""
import re, numpy as np, pandas as pd

def _sim():
    src = open("fund_engine.py").read()
    a = src.index("def rsi("); b = src.index("def stock_pass(")
    ns = {"np": np, "pd": pd, "FILL_PEN": 0.001}
    exec(src[a:b], ns)
    return ns["simulate"]

def bars(seed=0, n=400):
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = c * np.exp(rng.normal(0, 0.01, n)); h = np.maximum(o, c) * (1 + rng.uniform(0, 0.02, n)); l = np.minimum(o, c) * (1 - rng.uniform(0, 0.02, n))
    D = pd.bdate_range("2010-01-01", periods=n); A = np.full(n, 1.0); R = rng.uniform(0, 100, n)
    mask = R < 15
    return D, o, h, l, c, A, R, mask

def test_default_is_frozen_half_atr():
    sim = _sim(); D, o, h, l, c, A, R, m = bars()
    cost = np.full(len(D), 0.0005)
    a = sim("A", "X", D, o, h, l, c, A, R, m, cost, 1, False, 65)
    b = sim("A", "X", D, o, h, l, c, A, R, m, cost, 1, False, 65, entry=0.5)
    assert [x[:8] for x in a] == [x[:8] for x in b] and any(x[4] for x in a) and not all(x[4] for x in a)

def test_variants_fill_more_and_open_always_fills():
    sim = _sim(); D, o, h, l, c, A, R, m = bars(1)
    cost = np.full(len(D), 0.0005)
    rate = lambda rows: np.mean([x[4] for x in rows])
    f50 = sim("A", "X", D, o, h, l, c, A, R, m, cost, 1, False, 65)
    f25 = sim("A", "X", D, o, h, l, c, A, R, m, cost, 1, False, 65, entry=0.25)
    fop = sim("A", "X", D, o, h, l, c, A, R, m, cost, 1, False, 65, entry="open")
    assert rate(f25) >= rate(f50) and rate(fop) == 1.0
    e = [x for x in fop if x[4]][0]
    i = list(D).index(e[2]); assert e[5] == D[i + 1]          # bought the next day


def test_max_hold_caps_holding_and_default_unchanged():
    """Row 102: max_hold=5 never holds past 5 days (sell at the 6th open); max_hold=10 equals the frozen default."""
    sim = _sim(); D, o, h, l, c, A, R, m = bars(2)
    cost = np.full(len(D), 0.0005)
    base = sim("A", "X", D, o, h, l, c, A, R, m, cost, 1, False, 65)
    ten = sim("A", "X", D, o, h, l, c, A, R, m, cost, 1, False, 65, max_hold=10)
    assert [x[:8] for x in base] == [x[:8] for x in ten]
    fast = sim("A", "X", D, o, h, l, c, A, R, m, cost, 1, False, 50, max_hold=5)
    held = [len(x[8][0]) for x in fast if x[4]]
    assert held and max(held) <= 6 and len([x for x in fast if x[4]]) >= len([x for x in base if x[4]])
