"""TRIALS.md row 66 — how well can tomorrow's solid / liquid / gas state be forecast? MEASUREMENT only: nothing here
trades, and the frozen engine is read, never changed. Rules (boundaries, sensors, models, scoring, verdict) were written
in TRIALS.md before this file.

Every forecast for day t+1 is made after day t's close from data up to t. Walk-forward: each model is refit each January
on rows whose next-day state was known before that January; first test year 2003.
  B0 persistence (tomorrow = today)        B1 the existing system: frozen engine 6-state HMM probabilities → 3 states
  M1 simple 3×3 transition matrix          M2 duration-aware (state + log days in state)   M3–M7 + one sensor at a time
Scores: multiclass Brier, log-loss, accuracy, counts, calibration (10 bins per state), Brier on transition days.
Run: PYTHONPATH=. python fund_v25_states.py        (writes out/v25_*.csv)
"""
import io, os, contextlib, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import market_states as MS
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)
pd.set_option("display.width", 230); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 30)
PER = {"2003-2012": ("2003", "2012"), "2013-2026": ("2013", "2026")}
FIRST = 2003; N_BOOT = 2000
SENSOR_STEPS = ["vol_ratio", "volume_ratio", "entropy", "hurst", "change_warn"]

# ---------------------------------------------------------------- scoring helpers (pure; unit-tested)
def brier(P, y):
    """Multiclass Brier per row: Σ_j (p_j − 1{y = j})²  (0 = perfect, 2 = worst)."""
    return ((P - np.eye(P.shape[1])[y]) ** 2).sum(1)

def logloss(P, y, eps=1e-6):
    return -np.log(np.clip(P[np.arange(len(y)), y], eps, 1))

def calibration(P, y, bins=10):
    rows = []
    for j in range(P.shape[1]):
        b = np.minimum((P[:, j] * bins).astype(int), bins - 1)
        for k in range(bins):
            m = b == k
            if m.any():
                rows.append(dict(state=MS.NAMES[j], bin=f"{k / bins:.1f}-{(k + 1) / bins:.1f}", n=int(m.sum()),
                                 mean_pred=P[m, j].mean(), observed=(y[m] == j).mean()))
    C = pd.DataFrame(rows)
    ece = (C.n * (C.mean_pred - C.observed).abs()).groupby(C.state).sum() / C.groupby("state").n.sum()
    return C, ece

def block_ci(loss_a, loss_b, months, n_boot=N_BOOT, seed=66):
    """Mean of (a − b) with a 95% CI, resampling calendar months (days within a month are not independent)."""
    um, inv = np.unique(months, return_inverse=True)
    d = np.bincount(inv, loss_a - loss_b, len(um)); c = np.bincount(inv, None, len(um))
    ix = np.random.default_rng(seed).integers(0, len(um), (n_boot, len(um)))
    b = d[ix].sum(1) / c[ix].sum(1)
    return d.sum() / c.sum(), np.quantile(b, 0.025), np.quantile(b, 0.975)

# ---------------------------------------------------------------- data
def spy_bars():
    f = "data_cache/spy_ohlcv.pkl"
    if os.path.exists(f):
        return pd.read_pickle(f)
    import yfinance as yf
    with contextlib.redirect_stderr(io.StringIO()):
        raw = yf.download("SPY", start="1993-01-01", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    b = raw[["Close", "Volume"]].dropna(); b.index = b.index.tz_localize(None)
    if len(b) < 5000:
        raise RuntimeError("SPY download incomplete — no results are produced from partial data")
    os.makedirs("data_cache", exist_ok=True); pd.to_pickle(b, f)
    return b

def engine_probs():
    """The frozen engine's per-year 6-state HMM filtered probabilities, or None (reported as unavailable)."""
    try:
        NS = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
        return NS["HPS"][(6, "macro")]
    except Exception as e:
        log(f"existing system (engine HMM) UNAVAILABLE: {type(e).__name__}: {e}")
        return None

# ---------------------------------------------------------------- the evaluation
def evaluate(bars, engine=None):
    close, volume = bars.Close, bars.Volume
    S = MS.sensors(close, volume); B = MS.yearly_boundaries(S.v20); st = MS.classify(S.v20, B)
    days = MS.time_in_state(st); nxt = st.shift(-1).fillna(-1).astype(int)
    idx = close.index; yr = idx.year.values
    print("\nSensor availability:", MS.availability(S))
    print("State boundaries (v20, annualized) for a few years:")
    print(B.groupby(idx.year).first().dropna().iloc[::4].round(3).to_string())
    valid = (st >= 0).values & (nxt >= 0).values
    preds = {}
    names = ["B0 persistence", "B1 existing engine HMM", "M1 Markov matrix", "M2 duration-aware"] + \
            [f"M{3 + i} + {s}" for i, s in enumerate(SENSOR_STEPS)]
    for n in names:
        preds[n] = np.full((len(idx), 3), np.nan)
    for y in range(FIRST, yr[-1] + 1):
        t0 = pd.Timestamp(f"{y}-01-01")
        te = valid & (yr == y)
        if not te.any():
            continue
        nxt_date = pd.Series(idx, index=idx).shift(-1)
        tr = valid & (nxt_date < t0).values                                  # next-day outcome known before January
        preds["B0 persistence"][te] = np.eye(3)[st.values[te]]
        P = MS.transition_matrix(st.values[idx < t0])
        preds["M1 Markov matrix"][te] = P[st.values[te]]
        extra = None
        for k, n in enumerate(names[3:]):
            if k > 0:
                col = S[SENSOR_STEPS[k - 1]].values.reshape(-1, 1)
                extra = col if extra is None else np.column_stack([extra, col])
            X = MS.DurationModel.design(st.values, days.values, extra)
            m = MS.DurationModel().fit(X[tr], nxt.values[tr])
            preds[n][te] = m.predict(X[te])
        if engine is not None and y in engine:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import make_pipeline
            E = engine[y][0].reindex(idx).values
            ok_tr = tr & np.isfinite(E).all(1); ok_te = te & np.isfinite(E).all(1)
            if ok_tr.sum() > 250 and ok_te.any():
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(E[ok_tr], nxt.values[ok_tr])
                p = np.zeros((ok_te.sum(), 3)); p[:, m.classes_] = m.predict_proba(E[ok_te]); preds["B1 existing engine HMM"][ok_te] = p
    log("walk-forward forecasts done")

    # ------------------------------------------------ scores, calibration, comparisons
    rows, cal, comp = [], [], []
    for per, (a, b) in PER.items():
        pm = valid & (idx >= f"{a}-01-01") & (idx <= f"{b}-12-31")
        common = pm & np.all([np.isfinite(preds[n]).all(1) for n in names if not np.isnan(preds[n][pm]).all()], axis=0)
        y_ = nxt.values[common]; trans = st.values[common] != y_; months = idx[common].to_period("M").astype(str).values
        L = {}
        for n in names:
            P = preds[n][common]
            if np.isnan(P).any():
                rows.append(dict(model=n, period=per, n=0, note="unavailable")); continue
            br = brier(P, y_); L[n] = br
            C, ece = calibration(P, y_)
            cal.append(C.assign(model=n, period=per))
            rows.append(dict(model=n, period=per, n=int(len(y_)), brier=br.mean(), logloss=logloss(P, y_).mean(),
                             accuracy=(P.argmax(1) == y_).mean(), n_transition_days=int(trans.sum()),
                             brier_transition_days=br[trans].mean() if trans.any() else np.nan,
                             ece_solid=ece.get("SOLID", np.nan), ece_liquid=ece.get("LIQUID", np.nan), ece_gas=ece.get("GAS", np.nan)))
        pairs = [(n, "B0 persistence") for n in names[1:]] + [(n, "B1 existing engine HMM") for n in names[2:]]
        pairs += [(names[3 + k], names[2 + k]) for k in range(1, len(SENSOR_STEPS) + 1)]   # each sensor vs the step before
        for n, ref in pairs:
            if n in L and ref in L:
                d, lo, hi = block_ci(L[ref], L[n], months)
                comp.append(dict(model=n, reference=ref, period=per, brier_gain=d, ci_low=lo, ci_high=hi, better=bool(lo > 0)))
    SC = pd.DataFrame(rows); CA = pd.concat(cal, ignore_index=True); CO = pd.DataFrame(comp)
    SC.to_csv("out/v25_states_scores.csv", index=False); CA.to_csv("out/v25_calibration.csv", index=False); CO.to_csv("out/v25_comparisons.csv", index=False)
    print("\n=== Tomorrow's state: out-of-sample scores (Brier: lower = better; persistence log-loss is huge because it is never unsure) ===")
    print(SC.round(4).to_string(index=False))
    print("\n=== Comparisons (brier_gain > 0 = the model beats the reference; 'better' needs the 95% CI above 0) ===")
    print(CO.round(5).to_string(index=False))
    V = CO.groupby(["model", "reference"]).better.all().rename("better in BOTH periods").reset_index()
    print("\n=== Verdicts (pre-registered: lower Brier in BOTH periods, CI above 0) ==="); print(V.to_string(index=False))
    V.to_csv("out/v25_verdicts.csv", index=False)
    print("\nCalibration, M1 Markov matrix, 2013–now (mean predicted vs observed frequency, with counts):")
    print(CA[(CA.model == "M1 Markov matrix") & (CA.period == "2013-2026")].round(3).to_string(index=False))

    # ------------------------------------------------ longer horizons (Markov matrix): end state vs stayed all along
    hz = []
    stv = st.values
    for h in (5, 20):
        for per, (a, b) in PER.items():
            pr = {"M1 end": [], "B0 end": [], "M1 stay": [], "B0 stay": []}; yend, ystay = [], []
            for y in range(max(FIRST, int(a)), int(b) + 1):
                t0 = pd.Timestamp(f"{y}-01-01"); P = MS.transition_matrix(stv[idx < t0])
                for t in np.where((yr == y) & (stv >= 0))[0]:
                    if t + h >= len(stv) or (stv[t + 1:t + h + 1] < 0).any():
                        continue
                    end, stay = MS.horizon_probs(P, stv[t], h)
                    pr["M1 end"].append(end); pr["M1 stay"].append(stay)
                    pr["B0 end"].append(np.eye(3)[stv[t]]); pr["B0 stay"].append(np.eye(3)[stv[t]])
                    yend.append(stv[t + h]); seg = stv[t + 1:t + h + 1]
                    ystay.append(np.array([(seg == j).all() for j in range(3)], float))
            yend = np.array(yend); ystay = np.array(ystay)
            for k in pr:
                P = np.array(pr[k])
                b_ = brier(P, yend).mean() if "end" in k else ((P - ystay) ** 2).sum(1).mean()
                hz.append(dict(horizon_days=h, period=per, forecast=k, n=len(P), brier=b_))
    HZ = pd.DataFrame(hz); HZ.to_csv("out/v25_horizons.csv", index=False)
    print("\n=== Longer horizons: 'end' = in that state on day h (may have left and come back); 'stay' = in it every day ===")
    print(HZ.round(4).to_string(index=False))

    # ------------------------------------------------ change warning (descriptive) and direction (separate)
    wr = []
    chg5 = pd.Series([(st.values[t + 1:t + 6] != st.values[t]).any() if t + 5 < len(st) and st.values[t] >= 0 else np.nan
                      for t in range(len(st))], index=idx, dtype=float)
    for per, (a, b) in PER.items():
        m = (idx >= f"{a}-01-01") & (idx <= f"{b}-12-31") & chg5.notna().values
        for w in (1, 0):
            mm = m & (S.change_warn.values == w)
            wr.append(dict(period=per, warning="on" if w else "off", days=int(mm.sum()), share_state_changes_within_5d=chg5[mm].mean()))
    WR = pd.DataFrame(wr); WR.to_csv("out/v25_warning.csv", index=False)
    print("\n=== Change warning (descriptive: a warning is not proof of a transition) ==="); print(WR.round(3).to_string(index=False))
    dirn = MS.direction(np.log(close))
    print("\nState × direction, share of days since 2003 (a GAS market can rise or fall):")
    m = (idx >= "2003-01-01") & (st >= 0).values
    print(pd.crosstab(st[m].map(dict(enumerate(MS.NAMES))), dirn[m].map({1: "rising", -1: "falling", 0: "flat"}), normalize=True).round(3).to_string())
    return dict(scores=SC, comparisons=CO, verdicts=V, horizons=HZ, warning=WR)

if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    bars = spy_bars(); log(f"SPY {bars.index[0].date()} → {bars.index[-1].date()} ({len(bars):,} days)")
    evaluate(bars, engine_probs())
    print("\nLatest observation (what paper_daily.py would log with the flag on):")
    for k, v in MS.observe(bars.Close, bars.Volume).items():
        print(f"  {k}: {v}")
    log("done")
