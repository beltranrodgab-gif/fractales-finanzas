import numpy as np, pandas as pd
from regimes.discovery.clean import spikes, stale, impossible, clean_panel


def _walk(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)


def test_spike_removed_real_crash_kept():
    s = _walk()
    s.iloc[600] *= 1.5                                  # bad print: +50% then back
    s.iloc[700:] *= 0.8                                 # real crash: −20% that stays
    b = spikes(s, "price")
    assert b.iloc[600] and not b.iloc[700] and b.sum() == 1


def test_confirmed_move_is_kept():
    s = _walk(); s.iloc[600] *= 1.5
    conf = pd.Series(False, index=s.index); conf.iloc[600] = True
    assert not spikes(s, "price", conf).any()


def test_stale_and_impossible():
    s = _walk(); s.iloc[100:110] = s.iloc[99]
    st = stale(s)
    assert st.iloc[100:110].all() and st.sum() == 10
    s2 = s.copy(); s2.iloc[5] = -1
    assert impossible(s2, "asset:x", "price").iloc[5]


def test_clean_panel_cross_source_and_gaps():
    a = _walk(seed=1)
    P = pd.DataFrame({"asset:spy": a, "asset:vfinx": a * 1.001, "world:US:index": a * 0.999})
    P.iloc[400, 0] *= 1.06                              # only one source jumps 6% → removed by the cross-source check
    P.iloc[500:502, 1] = np.nan                         # 2-day gap → filled
    C, usable, L = clean_panel(P, {c: "price" for c in P})
    row = L.set_index("series")
    assert row.loc["asset:spy", "cross_source"] >= 1 and row.loc["asset:vfinx", "filled_gaps"] == 2
    assert usable.iloc[:700].sum().sum() == 0           # 3-year warm-up


def test_market_wide_crash_with_rebound_is_kept():
    base = [_walk(seed=k) for k in range(5)]
    P = pd.DataFrame({f"industry:f{k}": b for k, b in enumerate(base)})
    P.iloc[600:] *= 0.88                                   # all fall 12% on day 600…
    P.iloc[601:] *= 1.12                                   # …and rebound the next day (like 12 Mar 2020)
    P.iloc[650:, 0] *= 1.5; P.iloc[651:, 0] /= 1.5         # one lonely bad print in one series
    C, usable, L = clean_panel(P, {c: "price" for c in P})
    assert C.iloc[600].notna().all()
    assert np.isnan(C.iloc[650, 0]) and L.spikes.sum() == 1


def test_industry_member_filter():
    from regimes.discovery.data import _filter_members
    rng = np.random.default_rng(3); idx = pd.bdate_range("2010-01-04", periods=400)
    C = pd.DataFrame({f"s{k}": 50 * np.exp(np.cumsum(rng.normal(0, 0.015, 400))) for k in range(12)}, index=idx)
    V = C * 1e5
    C.iloc[200:, 0] *= 1.6; C.iloc[201:, 0] /= 1.6       # lonely +60% print, reversed next day → removed
    C.iloc[300:, :] *= 0.75                              # whole industry −25% (real) → kept
    C.iloc[100:110, 1] = C.iloc[99, 1]                  # stale stock → removed
    r = _filter_members(C, V)
    assert np.isnan(r.iloc[200, 0]) and r.iloc[300].notna().sum() >= 10 and r.iloc[101:110, 1].isna().all()


def test_local_crisis_confirmed_by_same_market():
    a, b = _walk(seed=7), _walk(seed=8)
    P = pd.DataFrame({"country_etf:tur": a, "world:Turkey:index": b, "asset:x": _walk(seed=9)})
    P.iloc[600:, :2] *= 0.85; P.iloc[601:, :2] /= 0.87    # Turkey only: −15% then rebound
    C, usable, L = clean_panel(P, {c: "price" for c in P},
                               {"country_etf:tur": ["world:Turkey:index"], "world:Turkey:index": ["country_etf:tur"]})
    assert C.iloc[600, :2].notna().all()


def test_foreign_listing_filter_s7():
    from regimes.discovery.data import _home_mask
    rng = np.random.default_rng(1); idx = pd.bdate_range("2015-01-01", periods=600)
    us = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, 600))), idx)
    lo = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, 600))), idx)
    C = pd.DataFrame({"local": lo * np.exp(np.cumsum(rng.normal(0, .01, 600))),
                      "receipt_of_us_firm": us * np.exp(np.cumsum(rng.normal(0, .005, 600)))}, index=idx)
    m = _home_mask(C, lo, us).iloc[300:].mean()
    assert m["local"] > 0.95 and m["receipt_of_us_firm"] < 0.05


def test_s7_keeps_thin_local_stocks():
    from regimes.discovery.data import _home_mask
    rng = np.random.default_rng(2); idx = pd.bdate_range("2015-01-01", periods=600)
    us = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, 600))), idx)
    lo = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, 600))), idx)
    C = pd.DataFrame({"thin_local": 10 * np.exp(np.cumsum(rng.normal(0, .03, 600)))}, index=idx)   # correlates with nothing
    assert _home_mask(C, lo, us).iloc[300:].mean()["thin_local"] > 0.95
