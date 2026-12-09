"""System D v2 (TRIALS.md rows 84-85): signals, book mechanics and the no-look-ahead property, on synthetic data."""
import numpy as np, pandas as pd
from system_d2 import signals as S, book as B, evaluate as E


def panel(n=30, days=1300, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2001-01-01", periods=days)
    mkt = rng.normal(0.0003, 0.01, days)
    beta = rng.uniform(0.5, 1.5, n)
    r = mkt[:, None] * beta + rng.normal(0, 0.015, (days, n))
    C = pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=dates, columns=[f"S{i}" for i in range(n)])
    spy = pd.Series(100 * np.exp(np.cumsum(mkt)), index=dates)
    DV = pd.DataFrame(60e6, index=dates, columns=C.columns); P = C.copy()
    return C, DV, P, spy


def test_month_end_index():
    d = pd.bdate_range("2020-01-01", "2020-03-31")
    me = S.month_end_index(d)
    assert [str(d[i].date()) for i in me] == ["2020-01-31", "2020-02-28", "2020-03-31"]


def test_resmom_matches_manual_ols():
    rng = np.random.default_rng(1)
    mkt = rng.normal(0, 0.04, 40); rm = 0.002 + 1.2 * mkt[:, None] + rng.normal(0, 0.05, (40, 3))
    m = 39
    got = S.resmom(rm, mkt, m)
    Y, x = rm[4:40], mkt[4:40]
    for j in range(3):
        b, a = np.polyfit(x, Y[:, j], 1); e = Y[:, j] - a - b * x
        seg = e[36 - 1 - 1 - 11 + 1:36 - 1]
        assert len(seg) == 11
        assert np.isclose(got[j], seg.sum() / seg.std(ddof=1))
    rm2 = rm.copy(); rm2[10, 1] = np.nan                       # a missing month in the window → no score
    assert np.isnan(S.resmom(rm2, mkt, m)[1]) and np.isfinite(S.resmom(rm2, mkt, m)[0])


def test_composite_is_sector_neutral():
    rng = np.random.default_rng(2)
    g = np.array(["A"] * 50 + ["B"] * 50)
    sig = [rng.normal(size=100) + np.r_[np.full(50, 5.0), np.zeros(50)] for _ in range(3)]   # sector A scores higher
    p = S.composite(sig, g)
    for s in "AB":
        assert 9 <= (p[g == s] >= 0.8).sum() <= 12 and 9 <= (p[g == s] <= 0.2).sum() <= 12   # a fifth of EACH sector (ties ±)


def test_lowvol_needs_enough_weeks():
    rw = np.random.default_rng(3).normal(0, 0.02, (200, 2)); rw[:150, 1] = np.nan
    v = S.lowvol(rw, 199)
    assert np.isfinite(v[0]) and np.isnan(v[1]) and v[0] < 0


def test_targets_dollar_neutral_and_hedged():
    C, DV, P, spy = panel()
    g = np.array(["X"] * 15 + ["Y"] * 15)
    pct = S.sector_pct(np.arange(30.0), g); beta = np.linspace(0.5, 1.5, 30)
    w, h = B.targets(dict(t=100, pct=pct, beta=beta, groups=g), C)
    assert np.isclose(w[w > 0].sum(), 0.5) and np.isclose(w[w < 0].sum(), -0.5)
    assert np.isclose(h, -(w * beta).sum())


def test_simulate_costs_drift_and_failure_delisting():
    dates = pd.bdate_range("2020-01-01", periods=12)
    C = pd.DataFrame({"L": 100 * 1.01 ** np.arange(12), "F": np.r_[np.linspace(10, 2, 8), [np.nan] * 4]}, index=dates)
    P = C.copy(); DV = pd.DataFrame(100e6, index=dates, columns=C.columns)
    R = B.daily_returns(C); Rs = np.zeros(12)
    last, fail = B.delisting(C, P, tail=2)
    assert last[0] == -1 and last[1] == 7 and fail[1]
    w0 = np.array([0.5, 0.5])
    r = B.simulate(C, DV, R, Rs, last, fail, [(1, w0, 0.0)])
    assert np.isclose(r.iloc[0], -(0.5 + 0.5) * 0.0004)                      # entry cost only on the trade day
    r0 = B.simulate(C, DV, R, Rs, last, np.zeros(2, bool), [(1, w0, 0.0)])  # same, delisting not a failure
    assert np.allclose(r.loc[:dates[6]], r0.loc[:dates[6]])
    wF = 0.5 * (C.F.iloc[7] / C.F.iloc[1]) / (1 + r0.loc[dates[2]:dates[6]]).prod()  # failed stock's weight before day 7
    assert np.isclose(r.loc[dates[7]] - r0.loc[dates[7]], -0.30 * wF, rtol=1e-6)   # extra −30% on that weight
    assert (r.loc[dates[8]:] > 0).all()                                     # afterwards only the 1%/day stock


def test_vol_schedule():
    books = [(i, None, None) for i in range(0, 400, 21)]
    u = pd.Series(np.random.default_rng(4).normal(0, 0.001, 400))          # ~1.6%/yr → capped at 2
    ks = B.vol_schedule(books, u)
    assert ks[0] == 1.0 and all(k == 1.0 for k, (e, _, _) in zip(ks, books) if e < 126)
    assert all(k == 2.0 for k, (e, _, _) in zip(ks, books) if e >= 126)


def test_no_look_ahead_in_scores():
    C, DV, P, spy = panel()
    g = np.array(["X"] * 15 + ["Y"] * 15)
    a = B.scores(C, DV, P, spy, g, start_year=2004, log=lambda m: None)
    cut = a[3]["date"]
    C2 = C.copy(); C2.loc[C2.index > cut] *= np.random.default_rng(9).uniform(0.5, 1.5, C2.loc[C2.index > cut].shape)
    b = B.scores(C2, DV, P, spy, g, start_year=2004, log=lambda m: None)
    for x, y in zip(a[:4], b[:4]):
        assert np.allclose(x["pct"], y["pct"], equal_nan=True) and np.allclose(x["beta"], y["beta"], equal_nan=True)
    assert not all(np.allclose(x["pct"], y["pct"], equal_nan=True) for x, y in zip(a[4:], b[4:]))


def test_filter_diff_and_stats():
    tr = pd.DataFrame(dict(net=[0.02, 0.01, -0.03, -0.02] * 30, drop=[False, False, True, True] * 30,
                           month=np.repeat(np.arange(30), 4)))
    d, lo, hi = E.filter_diff(tr, n=500)
    assert np.isclose(d, 0.04) and lo > 0
    r = pd.Series(0.001, index=pd.bdate_range("2013-01-01", periods=300))
    s = E.stats(r, "2013-01-01", "2100-01-01")
    assert s["max_dd"] == 0 and s["mo_ci_low"] > 0
