import numpy as np
from spectral import rolling_features, window_features, with_changes, NAMES, ALL_NAMES

rng = np.random.default_rng(0)

def test_causal_future_changes_nothing():
    r = rng.normal(0, 0.01, 1200)
    F = rolling_features(r)
    r2 = r.copy(); r2[700:] = rng.normal(0, 0.05, 500)           # rewrite the future after t = 699
    F2 = rolling_features(r2)
    assert np.allclose(F[:700], F2[:700], equal_nan=True)
    assert not np.allclose(F[700:], F2[700:])
    assert np.isnan(F[:255]).all() and np.isfinite(F[255]).all()  # first full window ends at t = 255

def test_white_noise_vs_cycle():
    noise = window_features(rng.normal(0, 0.01, (200, 256)))
    t = np.arange(256)
    cyc = window_features(np.sin(2 * np.pi * t / 32)[None, :] * 0.01 + rng.normal(0, 0.002, (200, 256)))
    i = {n: k for k, n in enumerate(NAMES)}
    assert noise[:, i["spec_entropy"]].mean() > 0.9 > cyc[:, i["spec_entropy"]].mean()
    assert cyc[:, i["peak_ratio"]].mean() > 10 * noise[:, i["peak_ratio"]].mean()

def test_trend_has_more_slow_power():
    def ar1(phi, n=(200, 256)):
        e = rng.normal(0, 1, n); x = np.zeros(n)
        for j in range(1, n[1]):
            x[:, j] = phi * x[:, j - 1] + e[:, j]
        return x
    k = NAMES.index("low_share")
    assert window_features(ar1(0.6))[:, k].mean() > 2 * window_features(ar1(0.0))[:, k].mean()

def test_volatility_memory_slope():
    iid = rng.standard_t(4, (200, 256)) * 0.01
    vol = np.exp(np.cumsum(rng.normal(0, 0.15, (200, 256)), 1))   # slowly wandering volatility
    clus = rng.normal(0, 1, (200, 256)) * 0.01 * vol
    k = NAMES.index("abs_slope")
    assert window_features(clus)[:, k].mean() < window_features(iid)[:, k].mean() - 0.2

def test_missing_and_subset_and_changes():
    r = rng.normal(0, 0.01, 600); r[400] = np.nan
    F = rolling_features(r)
    assert np.isnan(F[400:400 + 256]).all() and np.isfinite(F[399]).all()
    S = rolling_features(r, rows=[300, 350])
    assert np.allclose(S[[300, 350]], F[[300, 350]]) and np.isnan(S[301]).all()
    C = with_changes(F)
    assert C.shape[1] == len(ALL_NAMES) == 10 and np.allclose(C[300, 5:], F[300] - F[280])

def test_lowpass_is_causal_and_filters():
    from spectral import fourier_lowpass
    t = np.arange(1500)
    slow = np.sin(2 * np.pi * t / 120); fast = 0.5 * np.sin(2 * np.pi * t / 5)
    y = fourier_lowpass(slow + fast + 0.001 * t)
    y2 = fourier_lowpass(np.r_[(slow + fast + 0.001 * t)[:900], rng.normal(0, 5, 600)])
    assert np.allclose(y[:900], y2[:900], equal_nan=True)                  # the future never matters
    assert np.isnan(y[:255]).all() and np.isfinite(y[255:]).all()
    seg = slice(400, 1500)
    resid_fast = np.std(y[seg] - (slow + 0.001 * t)[seg]); raw_fast = np.std(fast)
    assert resid_fast < 0.5 * raw_fast                                     # most of the 5-day wiggle removed
    assert np.corrcoef(y[seg], slow[seg])[0, 1] > 0.8                      # the slow wave survives
