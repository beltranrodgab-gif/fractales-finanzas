import numpy as np, pandas as pd
from system_d.hurst import rolling_hurst, classify

def _path(r):
    return pd.DataFrame({"x": np.cumsum(r)})

def test_random_walk_near_half():
    rng = np.random.default_rng(0)
    H = rolling_hurst(_path(rng.normal(0, 0.01, 20000)), window=2000, lag=10)["x"].dropna()
    assert abs(H.mean() - 0.5) < 0.05

def test_trending_and_reverting():
    rng = np.random.default_rng(1); e = rng.normal(0, 0.01, 6000)
    trend = np.zeros_like(e); rev = np.zeros_like(e)
    for t in range(1, len(e)):
        trend[t] = 0.4 * trend[t - 1] + e[t]          # positively autocorrelated returns → trends
        rev[t] = -0.4 * rev[t - 1] + e[t]             # negatively autocorrelated → snaps back
    assert rolling_hurst(_path(trend), 1000, 10)["x"].dropna().mean() > 0.55
    assert rolling_hurst(_path(rev), 1000, 10)["x"].dropna().mean() < 0.45

def test_classify_bands():
    assert classify([0.7, 0.52, 0.3, np.nan], 0.05).tolist() == [1, 0, -1, 0]
