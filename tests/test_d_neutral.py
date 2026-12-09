import numpy as np, pandas as pd
from system_d.neutral import market_return, yearly_betas, hedged, relative, awareness_features, AW_FEATS
from system_d.validate import diff_ci, beats_control

def _panel(T=750, N=60, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.01, T); beta = np.linspace(0.2, 2.0, N)
    R = m[:, None] * beta + rng.normal(0, 0.01, (T, N))
    return R, beta, np.repeat([2000, 2001, 2002], 250)

def test_market_is_equal_weight_universe_mean():
    R = np.array([[0.01, 0.03, np.nan], [0.02, -0.02, 0.5]])
    uni = np.array([[True, True, True], [True, True, False]])
    assert np.allclose(market_return(R, uni), [0.02, 0.0])
    assert market_return(R, np.zeros_like(uni)).tolist() == [0.0, 0.0]

def test_betas_recovered_and_walk_forward():
    R, beta, years = _panel()
    M = market_return(R, np.ones_like(R, bool))
    B = yearly_betas(R, M, years, window=250, min_obs=150)
    assert np.isnan(B[:250]).all()                                         # first year: no past window
    est = B[300]                                                           # market = average of these stocks → betas are relative to it
    assert np.corrcoef(est, beta)[0, 1] > 0.98
    R2 = R.copy(); R2[500:] *= 10                                          # changing the test year must not change its betas
    assert np.allclose(yearly_betas(R2, M, years)[500], B[500])

def test_hedge_removes_market_and_needs_history():
    R, _, years = _panel()
    M = market_return(R, np.ones_like(R, bool))
    E, LE = hedged(R, M, yearly_betas(R, M, years))
    e = E[250:]
    assert np.mean([abs(np.corrcoef(e[:, j], M[250:])[0, 1]) for j in range(60)]) < 0.15
    assert np.mean([abs(np.corrcoef(R[250:, j], M[250:])[0, 1]) for j in range(60)]) > 0.5
    R3 = R.copy(); R3[:, 0] = np.nan; R3[260:, 0] = 0.01                   # listed after the window → no beta that year
    B3 = yearly_betas(R3, M, years)
    assert np.isnan(B3[260, 0]) and np.isfinite(B3[600, 0])
    assert np.allclose(LE[-1], np.nan_to_num(E).sum(0))

def test_drift_cannot_pay_in_relative_target():
    # every stock drifts up (survivorship); the relative target is centred on 0 each day
    rng = np.random.default_rng(1)
    day = np.repeat(np.arange(200), 30)
    fwd = 0.02 + rng.normal(0, 0.05, len(day))
    rel = relative(fwd, day)
    med = pd.Series(rel).groupby(day).median()
    assert np.allclose(med, 0) and abs(rel.mean()) < 0.003 < fwd.mean()

def test_awareness_features_interact_and_fill():
    f = {k: np.ones((3, 2), np.float32) * 2 for k in ["ret1z", "ret5z", "ret20z", "dist20z", "trend_sig", "revert_sig",
                                                       "leadlag", "mkt_corr", "logvol"]}
    out = awareness_features(f, np.array([np.nan, 1.0, -2.0]), np.array([0.5, np.nan, 1.0]))
    assert set(AW_FEATS) <= set(out)
    assert out["aw_comp"][:, 0].tolist() == [0.0, 1.0, -2.0]               # missing early history → neutral 0
    assert out["aw_x_ret5z"][:, 1].tolist() == [0.0, 2.0, -4.0]
    assert out["aw_vixz"][1, 0] == 0.0

def _trades(mean, n_days=300, per=5, seed=0):
    rng = np.random.default_rng(seed)
    sig = np.repeat(pd.bdate_range("2005-01-03", periods=n_days), per)
    return pd.DataFrame({"signal": sig, "net": rng.normal(mean, 0.03, len(sig))})

def test_diff_ci_separates_real_from_control():
    d, lo, hi = diff_ci(_trades(0.01), _trades(0.0, seed=1))
    assert lo > 0 and lo < d < hi
    d, lo, hi = diff_ci(_trades(0.0), _trades(0.0, seed=1))
    assert lo < 0 < hi
    assert np.isnan(diff_ci(_trades(0.0).iloc[:0], _trades(0.0))[0])

def test_beats_control_needs_both_ci_and_sharpe():
    rep = lambda s: pd.DataFrame({"period": ["2005-2005"], "sharpe": [s]})
    per = [("2005", "2005")]
    ok = beats_control(_trades(0.01), rep(1.0), _trades(0.0, seed=1), rep(0.2), per)
    assert ok.passed.all()
    worse_sharpe = beats_control(_trades(0.01), rep(0.2), _trades(0.0, seed=1), rep(1.0), per)
    assert not worse_sharpe.passed.any()

def test_feature_matrix_matches_full_arrays():
    """The memory-light builder (row 67) gives exactly the old full-array result."""
    from system_d.pipeline_v62 import feature_matrix
    rng = np.random.default_rng(0); T, N = 40, 7
    base = {k: rng.normal(size=(T, N)) for k in ["ret1z", "ret5z", "ret20z", "dist20z", "trend_sig", "revert_sig",
                                                   "leadlag", "mkt_corr", "logvol", "hurst"]}
    base["ret5z"][3, 2] = np.nan
    comp = rng.normal(size=T); comp[:4] = np.nan; vixz = rng.normal(size=T); vixz[7] = np.nan
    FEATS = list(base) + AW_FEATS
    full = awareness_features({k: v.copy() for k, v in base.items()}, comp, vixz)
    rt, ri = np.nonzero(rng.random((T, N)) > 0.4)
    old = np.column_stack([full[k][rt, ri] for k in FEATS]).astype(np.float32)
    new = feature_matrix({k: (lambda v=v: v) for k, v in base.items()}, FEATS, rt, ri, (comp, vixz))
    assert np.array_equal(old, new, equal_nan=True)
