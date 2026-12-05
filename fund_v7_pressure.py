"""Shadow test (TRIALS.md row 27, 1 trial): does "pressure" (volume vs price) improve the probability model?

Pressure clues at the signal day's close (past data only, prob_model.pressure_features definitions):
  vol_spike   volume today ÷ 50-day average volume          (panic selling?)
  drop_vol    average volume over the 5-day drop ÷ 50-day avg
  updown_vol  volume on up days ÷ volume on down days, 20 days (who is pushing harder)
  impact      |5-day move| ÷ (5-day $volume ÷ normal)        (price moved far on little volume = weak push)
  close_loc   where today closed in its high-low range (0 = low, 1 = high: buyers stepped in?)
  close_loc5  its 5-day average
Same walk-forward logistic model as fund_v7_prob.py, with and without these clues; fund test "pick + size".
Adopt rule (written before results): fund return AND Sharpe above the no-pressure model in BOTH 2000-12 and
2013-now.  Also writes models/prob_model.pkl (the model the daily shadow book uses).
Run: python fund_v7_pressure.py   (~10 min; needs tools/fetch_ohlcv.py first)
"""
import io, glob, pickle, contextlib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from prob_model import FEATS, PRESSURE

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"]
SECT, hu = g["SECT"], g["hu"]
SC = pd.read_pickle("data_cache/v7_scores.pkl")
SA = g["SA"].merge(SC[["ticker", "signal", "ou", "frac", "kappa", "age"]], on=["ticker", "signal"], how="left").reset_index(drop=True)

# ---------------------------------------------------------------- pressure clues per signal
P = {k: np.full(len(SA), np.nan) for k in PRESSURE}
by_t = SA.groupby("ticker").indices
for f in sorted(glob.glob("data_cache/ohlcv_*.pkl")):
    for t, df in pd.read_pickle(f).items():
        if t not in by_t or df is None or len(df) < 60:
            continue
        df = df.astype(float)
        c, h, l, v = df.Close, df.High, df.Low, df.Volume
        v50 = v.rolling(50).mean(); r = c.pct_change()
        up = v.where(r > 0, 0).rolling(20).sum(); dn = v.where(r < 0, 0).rolling(20).sum()
        loc = ((c - l) / (h - l).replace(0, np.nan)).clip(0, 1)
        dv = c * v
        X = pd.DataFrame(dict(vol_spike=v / v50, drop_vol=v.rolling(5).mean() / v50,
                              updown_vol=up / dn.where(dn > 0),
                              impact=(c / c.shift(5) - 1).abs() / (dv.rolling(5).sum() / (dv.rolling(50).mean() * 5)),
                              close_loc=loc, close_loc5=loc.rolling(5).mean()))
        X = X.replace([np.inf, -np.inf], np.nan)
        ix = by_t[t]
        pos = X.index.get_indexer(SA.signal.values[ix])
        ok = pos >= 0
        for k in PRESSURE:
            P[k][ix[ok]] = X[k].values[pos[ok]]
for k in PRESSURE:
    SA[k] = P[k]
print(f"pressure clues found for {np.isfinite(SA.vol_spike).mean():.0%} of {len(SA):,} A signals")

# ---------------------------------------------------------------- walk-forward model, with and without pressure
def fit(trn, feats):
    med = trn[feats].median(); lo, hi = trn[feats].quantile(0.01), trn[feats].quantile(0.99)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    m.fit(trn[feats].fillna(med).clip(lo, hi, axis=1), (trn.ret > 0).astype(int))
    return dict(model=m, feats=feats, med=med, lo=lo, hi=hi)

def walk(feats):
    p = np.full(len(SA), np.nan); last = None
    for y in range(2002, DATES[-1].year + 1):
        start = pd.Timestamp(f"{y}-01-01")
        te = ((SA.signal >= start) & (SA.signal < pd.Timestamp(f"{y + 1}-01-01"))).values
        if te.sum() == 0:
            continue
        last = fit(SA[SA.filled & (SA.exit < start)], feats)
        Z = SA.loc[te, feats].astype(float).fillna(last["med"]).clip(last["lo"], last["hi"], axis=1)
        p[te] = last["model"].predict_proba(Z)[:, 1]
        last["trained_on"] = f"trades closed before {start.date()}"
    return p, last

MODELS = {}
for name, feats in {"no pressure": FEATS, "with pressure": FEATS + PRESSURE}.items():
    SA[f"p_{name}"], MODELS[name] = walk(feats)

F = SA[SA.filled & (SA.hurst < 0.5)].copy()
F["period"] = np.where(F.signal <= "2012-12-31", "2002-2012", "2013-2026")
F = F[F[["p_no pressure", "p_with pressure"]].notna().all(axis=1)]
AUC = pd.DataFrame({n: {per: roc_auc_score(d.ret > 0, d[f"p_{n}"]) for per, d in F.groupby("period")} for n in MODELS})
cal = []
for n in MODELS:
    b = pd.cut(F[f"p_{n}"], [0, 0.55, 0.60, 0.65, 0.70, 0.75, 1], labels=["< 55%", "55-60%", "60-65%", "65-70%", "70-75%", "> 75%"])
    c = F.groupby(["period", b], observed=True).agg(trades=("ret", "size"), predicted=(f"p_{n}", "mean"),
                                                   actual_win=("ret", lambda r: (r > 0).mean()), avg_trade=("ret", "mean"))
    cal.append(c.assign(model=n))
CAL = pd.concat(cal)
# pressure on its own: average trade by quintile of each clue
Q = []
for k in PRESSURE:
    d = F.dropna(subset=[k]).copy()
    d["q"] = d.groupby("period")[k].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    t = d.groupby(["period", "q"]).ret.mean().unstack()
    for per in t.index:
        Q.append(dict(clue=k, period=per, **{f"Q{int(q) + 1}": t.loc[per, q] for q in t.columns}))
Q = pd.DataFrame(Q)

# ---------------------------------------------------------------- A sleeve (same as fund_v7_prob.py)
def sleeve(order, weight, slots=20, cap=5):
    s = SA.assign(_o=order, _w=weight)
    s = s[s.signal >= "1999-06-01"]
    if hu is not None:
        s = s[s.hurst < hu[1]]
    s = s.sort_values(["signal", "_o"])
    sd = s.signal.values; sec = s.ticker.map(SECT).replace("", "Unknown").fillna("Unknown").values
    filled = s.filled.values; ex = s.exit.values; paths = s.path.values; ws = s._w.values; rets = s.ret.values
    pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES)); open_x = []; taken = []
    i, n = 0, len(s)
    while i < n:
        d = sd[i]; j = i
        while j < n and sd[j] == d:
            j += 1
        open_x = [x for x in open_x if x[0] > d]; orders = slots - len(open_x)
        for k in range(i, j):
            if orders <= 0:
                break
            if sec[k] != "Unknown" and sum(x[1] == sec[k] for x in open_x) >= cap:
                continue
            orders -= 1
            if filled[k]:
                open_x.append((ex[k], sec[k])); taken.append((d, rets[k], ws[k]))
                days, pth = paths[k]; idx = DATES.get_indexer(days); ok = idx >= 0
                np.add.at(pnl, idx[ok], ws[k] * pth[ok]); np.add.at(occ, idx[ok], ws[k])
        i = j
    return (pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.5), None), \
           pd.DataFrame(taken, columns=["signal", "ret", "w"])

TR = {}
_, TR["Frozen"] = sleeve(SA.rsi.values, np.full(len(SA), 0.05))
for n in MODELS:
    p = SA[f"p_{n}"]
    o = np.where(p.notna(), -p, 1e9 + SA.rsi); w = np.where(p.notna(), 0.05 * np.clip((p - 0.50) / 0.15, 0.5, 1.5), 0.05)
    A_VER[n], TR[n] = sleeve(o, w)

VERS = {"Frozen": "sector cap", "no pressure": "no pressure", "with pressure": "with pressure"}
PER = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
rows, yearly = [], {}
for name, key in VERS.items():
    r, *_ = run6(a_key=key, fomc=True, return_parts=True)
    yr = (1 + r["2000":]).groupby(r["2000":].index.year).prod() - 1; yearly[name] = yr
    for per, (a, b) in PER.items():
        x = r[a:b]; ex = x - RF[a:b]; eq = (1 + x).cumprod(); m = (1 + x).resample("ME").prod() - 1
        t = TR[name]; t = t[(t.signal >= a) & (t.signal <= f"{b}-12-31")]
        rows.append(dict(version=name, period=per, ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252),
                         worst_drop=(eq / eq.cummax() - 1).min(), worst_year=yr.loc[int(a):int(b)].min(), up_months=(m > 0).mean(),
                         A_trades=len(t), A_win=(t.ret > 0).mean(), A_avg=t.ret.mean()))
R = pd.DataFrame(rows); Y = pd.DataFrame(yearly)
R.to_csv("out/v7_pressure_fund.csv", index=False); Y.to_csv("out/v7_pressure_yearly.csv"); CAL.to_csv("out/v7_pressure_calibration.csv")

base = R[R.version == "no pressure"].set_index("period"); pr = R[R.version == "with pressure"].set_index("period")
PASS = all(pr.loc[pp, "ret"] > base.loc[pp, "ret"] and pr.loc[pp, "sharpe"] > base.loc[pp, "sharpe"] for pp in ["2000-2012", "2013-2026"])
use = "with pressure" if PASS else "no pressure"
bundle = MODELS[use]; bundle.update(name=use, size_rule="0.05 x clip((p-0.50)/0.15, 0.5, 1.5)")
with open("models/prob_model.pkl", "wb") as fh:
    pickle.dump(bundle, fh)

pd.set_option("display.width", 220)
print("\nPressure clues on their own — average A trade by quintile (Q1 = lowest value):")
print(Q.set_index(["clue", "period"]).map(lambda v: f"{v:+.2%}").to_string())
print("\nAUC (0.5 = coin flip):"); print(AUC.round(3).to_string())
print("\nHonesty check:")
print(CAL.assign(predicted=CAL.predicted.map("{:.0%}".format), actual_win=CAL.actual_win.map("{:.0%}".format),
                 avg_trade=CAL.avg_trade.map("{:+.2%}".format)).to_string())
coef = pd.Series(MODELS["with pressure"]["model"].named_steps["logisticregression"].coef_[0], index=FEATS + PRESSURE).sort_values()
print("\n2026 model with pressure — standardized weights:"); print(coef.round(3).to_string())
fmt = {"ret": "{:.1%}", "sharpe": "{:.2f}", "worst_drop": "{:.1%}", "worst_year": "{:.1%}", "up_months": "{:.0%}",
       "A_win": "{:.1%}", "A_avg": "{:+.2%}"}
print("\nWhole fund (pick + size):"); print(R.assign(**{k: R[k].map(v.format) for k, v in fmt.items()}).to_string(index=False))
print("\nReturn by year:"); print(Y.map("{:+.1%}".format).to_string())
print(f"\nAdopt rule (beat the no-pressure model on return AND Sharpe in BOTH periods): {'PASS' if PASS else 'reject'}")
print(f"models/prob_model.pkl = '{use}' model, {bundle['trained_on']}")
