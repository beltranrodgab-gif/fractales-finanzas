import numpy as np, pandas as pd
from system_d.validate import edge_ci, series_stats, overfit_flag
from system_d.data import shuffle_time, shift_circular

def test_ci_covers_zero_for_noise_and_not_for_edge():
    rng = np.random.default_rng(0); d = pd.bdate_range("2000-01-01", periods=2000)
    noise = pd.DataFrame(dict(signal=np.repeat(d, 3), net=rng.normal(0, 0.02, 6000)))
    m, lo, hi = edge_ci(noise, 500); assert lo < 0 < hi
    edge = noise.assign(net=noise.net + 0.005); m, lo, hi = edge_ci(edge, 500); assert lo > 0

def test_series_stats():
    s = series_stats(pd.Series([0.01, -0.01, 0.01, -0.01]))
    assert s["max_drawdown"] < 0 and abs(s["sharpe"]) < 1e-9

def test_controls_keep_distribution():
    rng = np.random.default_rng(0); d = pd.bdate_range("2000-01-01", periods=500)
    C = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (500, 3)), 0)), index=d)
    C.iloc[:50, 1] = np.nan                                                  # a stock listed later
    for f in (shuffle_time, shift_circular):
        X = f(C, 1)
        r0, r1 = np.log(C).diff(), np.log(X).diff()
        assert X.iloc[:50, 1].isna().all() and np.isclose(X.iloc[50, 1], C.iloc[50, 1])
        for j in range(3):
            assert np.allclose(np.sort(r0.iloc[:, j].dropna()), np.sort(r1.iloc[:, j].dropna()))
            assert not np.allclose(r0.iloc[:, j].dropna(), r1.iloc[:, j].dropna())

def test_overfit_flag():
    assert overfit_flag(pd.DataFrame(dict(sharpe=[0.1, 0.5], ev_ci_low=[-0.01, -0.01])))
    assert not overfit_flag(pd.DataFrame(dict(sharpe=[0.1, 0.2], ev_ci_low=[-0.01, 0.0])))
