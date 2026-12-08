import os, numpy as np, pandas as pd, pytest
import market_states as MS

rng = np.random.default_rng(0)

def _bars(n=2400, seed=0, start="2010-01-04"):
    r = np.random.default_rng(seed)
    regime = np.repeat(r.choice([0.006, 0.012, 0.03], n // 60 + 1), 60)[:n]   # slow volatility regimes
    lr = r.normal(0.0003, regime)
    idx = pd.bdate_range(start, periods=n)
    close = pd.Series(100 * np.exp(np.cumsum(lr)), index=idx)
    vol = pd.Series(r.lognormal(15, 0.3, n), index=idx)
    return pd.DataFrame({"Close": close, "Volume": vol})

# ---------------------------------------------------------------- probabilities
def test_transition_matrix_rows_sum_to_one_and_horizons():
    s = rng.integers(0, 3, 1000)
    P = MS.transition_matrix(s)
    assert P.shape == (3, 3) and np.allclose(P.sum(1), 1) and (P > 0).all()
    for cur in range(3):
        end1, stay1 = MS.horizon_probs(P, cur, 1)
        assert np.allclose(end1, P[cur]) and np.allclose(stay1, P[cur])           # 1 day: both are tomorrow's probs
        end, stay = MS.horizon_probs(P, cur, 20)
        assert np.isclose(end.sum(), 1) and (stay <= end + 1e-12).all() and stay.sum() <= 1 + 1e-12

def test_duration_model_probabilities_sum_to_one_even_with_missing_and_unseen():
    st = np.r_[np.zeros(300, int), np.ones(300, int)]                        # GAS never seen in training
    days = np.tile(np.arange(1, 31), 20)
    extra = rng.normal(size=(600, 2)); extra[::7, 0] = np.nan
    X = MS.DurationModel.design(st, days, extra)
    m = MS.DurationModel().fit(X, np.roll(st, -1))
    p = m.predict(MS.DurationModel.design([2, 0], [5, 1], np.array([[np.nan, np.nan], [0.1, 0.2]])))
    assert np.allclose(p.sum(1), 1) and np.all(p >= 0) and np.allclose(p[:, 2], 0)

# ---------------------------------------------------------------- states, boundaries and timing
def test_boundaries_use_training_years_only_and_stay_fixed_within_a_year():
    b = _bars()
    v20 = MS.ann_vol(np.log(b.Close).diff(), 20)
    B = MS.yearly_boundaries(v20)
    for y in np.unique(B.dropna().index.year):
        yrB = B[B.index.year == y]
        assert yrB.lo.nunique() == 1 and yrB.hi.nunique() == 1             # fixed for the year
        past = v20[v20.index < f"{y}-01-01"].dropna()
        assert np.isclose(yrB.lo.iloc[0], past.quantile(0.5)) and np.isclose(yrB.hi.iloc[0], past.quantile(0.85))
    assert B[B.index.year == 2010].isna().all().all()                       # < 500 earlier days → no state yet

def test_no_look_ahead_future_data_changes_nothing():
    b = _bars(); cut = 1700
    b2 = b.copy(); b2.iloc[cut:, 0] = b2.Close.iloc[cut - 1] * np.exp(np.cumsum(rng.normal(0, 0.05, len(b) - cut)))
    b2.iloc[cut:, 1] *= 9
    S1, S2 = MS.sensors(b.Close, b.Volume), MS.sensors(b2.Close, b2.Volume)
    pd.testing.assert_frame_equal(S1.iloc[:cut], S2.iloc[:cut])
    o1 = MS.observe(b.Close.iloc[:cut], b.Volume.iloc[:cut]); o2 = MS.observe(b2.Close.iloc[:cut], b2.Volume.iloc[:cut])
    assert o1 == o2                                                          # same answer whatever happens later

def test_classify_time_in_state_and_direction():
    v = pd.Series([0.1, 0.2, 0.3, np.nan, 0.3, 0.3])
    B = pd.DataFrame({"lo": [0.15] * 6, "hi": [0.25] * 6})
    s = MS.classify(v, B)
    assert s.tolist() == [MS.SOLID, MS.LIQUID, MS.GAS, -1, MS.GAS, MS.GAS]
    assert MS.time_in_state(s).tolist() == [1, 1, 1, 0, 1, 2]
    lp = pd.Series(np.r_[np.linspace(0, 1, 30), np.linspace(1, 0, 30)])
    d = MS.direction(lp)
    assert d.iloc[25] == 1 and d.iloc[55] == -1 and d.iloc[0] == 0

# ---------------------------------------------------------------- sensors and missing data
def test_missing_volume_and_spread_are_marked_unavailable_not_invented():
    b = _bars()
    S = MS.sensors(b.Close, None, None)
    assert S.volume_ratio.isna().all() and S.spread.isna().all()
    av = MS.availability(S)
    assert av["volume_ratio"] is False and av["spread"] is False and av["vol_ratio"] is True
    o = MS.observe(b.Close)
    assert o["available_spread"] is False and np.isnan(o["volume_ratio"])
    assert np.isclose(sum(o[f"markov_p_{n}"] for n in MS.NAMES), 1)

def test_short_history_gives_unknown_state_not_a_crash():
    b = _bars(300)
    o = MS.observe(b.Close, b.Volume)
    assert o["state"] == "unknown" and "markov_p_SOLID" not in o

def test_cusum_warns_on_a_volatility_break_and_is_past_only():
    r = pd.Series(np.r_[rng.normal(0, 0.01, 600), rng.normal(0, 0.04, 100)], index=pd.bdate_range("2015-01-01", periods=700))
    w = MS.cusum_warning(r)
    assert w.warn.iloc[:600].mean() < 0.02 and w.warn.iloc[600:620].sum() >= 1 and (w.side.iloc[600:620] >= 0).all()
    r2 = r.copy(); r2.iloc[650:] = 0.5
    pd.testing.assert_frame_equal(w.iloc[:650], MS.cusum_warning(r2).iloc[:650])

# ---------------------------------------------------------------- feature flag: off by default, observation only
def test_flag_off_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("MARKET_STATES_OBSERVE", raising=False)
    assert MS.is_enabled() is False                                         # the repository's market_states.toml
    assert MS.is_enabled(str(tmp_path / "missing.toml")) is False
    monkeypatch.setenv("MARKET_STATES_OBSERVE", "1"); assert MS.is_enabled() is True
    monkeypatch.setenv("MARKET_STATES_OBSERVE", "0"); assert MS.is_enabled() is False

def test_off_does_nothing_on_writes_only_its_log_and_never_raises(monkeypatch, tmp_path):
    b = _bars(); logs = tmp_path / "logs"; (tmp_path / "keep.csv").write_text("x\n1\n")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setenv("MARKET_STATES_OBSERVE", "0")
    assert MS.run_if_enabled(b, str(logs), log=lambda m: None) is None and not logs.exists()
    monkeypatch.setenv("MARKET_STATES_OBSERVE", "1")
    row = MS.run_if_enabled(b, str(logs), log=lambda m: None)
    assert row is not None and (logs / "market_states.csv").exists()
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert {p for p in after if p not in before} == {logs / "market_states.csv"}
    assert all(after[p] == before[p] for p in before)                        # nothing else touched
    assert MS.run_if_enabled(b.drop(columns="Close"), str(logs), log=lambda m: None) is None   # errors are caught

def test_paper_daily_calls_the_layer_last_and_only_through_the_flag():
    src = open(os.path.join(os.path.dirname(MS.__file__), "paper_daily.py")).read()
    main = src[src.index("def main():"):src.index("def AD_universe")]
    i = main.index("MS.run_if_enabled(")
    assert main.count("MS.") == 1                                            # no other use inside the trading program
    for must_be_before in ["O.to_csv(", "targets.csv", "write_report(", 'print(f"report:']:
        assert main.index(must_be_before) < i
    assert main[i:].strip().splitlines()[0].startswith("MS.run_if_enabled(") and len(main[i:].strip().splitlines()) == 1
