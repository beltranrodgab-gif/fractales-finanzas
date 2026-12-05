"""Shadow test: a probability of profit for every System A bargain, and what the fund gains from using it.

1. Model: logistic regression, refit every January on trades that had CLOSED before that January (no peeking).
   Clues known at the signal: RSI(2) drop size, snap-back score, fractal-speed score, Hurst, spring strength,
   daily volatility, 5/21/252-day momentum, $volume, yesterday's VIX, days the market has been nervous,
   SPY vs its 200-day average.  Output: P(profit) per signal.
2. Honesty check (calibration): of the trades given ~70%, did ~70% win?  + AUC (0.5 = coin flip, 1 = perfect).
3. Fund tests (TRIALS.md row 26, rule written before results): pick by probability · pick + size by
   probability (2.5–7.5% per stock) · pick + skip below 55%.  Adopt only if fund return AND Sharpe rise
   in BOTH 2000–2012 and 2013–now; shadow book only until paper trading ends.
Run after fund_v7_shadow.py:  python fund_v7_prob.py   (~8 min)
"""
import io, contextlib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"]
SECT, hu = g["SECT"], g["hu"]
SC = pd.read_pickle("data_cache/v7_scores.pkl")
SA = g["SA"].merge(SC[["ticker", "signal", "ou", "frac", "kappa", "age"]], on=["ticker", "signal"], how="left")
SA = SA.reset_index(drop=True)
FEATS = ["rsi", "ou", "frac", "hurst", "kappa", "vol_d", "ret5", "ret21", "ret252", "ldv", "vix", "age", "spy_d200"]

# ---------------------------------------------------------------- 1. walk-forward probability model
p = np.full(len(SA), np.nan)
for y in range(2002, DATES[-1].year + 1):
    start = pd.Timestamp(f"{y}-01-01")
    trn = SA[SA.filled & (SA.exit < start)]
    te = ((SA.signal >= start) & (SA.signal < pd.Timestamp(f"{y + 1}-01-01"))).values
    if te.sum() == 0:
        continue
    med = trn[FEATS].median()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    m.fit(trn[FEATS].fillna(med).clip(trn[FEATS].quantile(0.01), trn[FEATS].quantile(0.99), axis=1), (trn.ret > 0).astype(int))
    p[te] = m.predict_proba(SA.loc[te, FEATS].fillna(med).clip(trn[FEATS].quantile(0.01), trn[FEATS].quantile(0.99), axis=1))[:, 1]
SA["p"] = p
coef = pd.Series(m.named_steps["logisticregression"].coef_[0], index=FEATS).sort_values()

# ---------------------------------------------------------------- 2. honesty check
F = SA[SA.filled & SA.p.notna() & (SA.hurst < 0.5)].copy()
F["period"] = np.where(F.signal <= "2012-12-31", "2002-2012", "2013-2026")
F["bucket"] = pd.cut(F.p, [0, 0.55, 0.60, 0.65, 0.70, 0.75, 1], labels=["< 55%", "55-60%", "60-65%", "65-70%", "70-75%", "> 75%"])
CAL = F.groupby(["period", "bucket"], observed=True).agg(trades=("ret", "size"), predicted=("p", "mean"),
                                                         actual_win=("ret", lambda r: (r > 0).mean()), avg_trade=("ret", "mean"))
AUC = {per: roc_auc_score(d.ret > 0, d.p) for per, d in F.groupby("period")}

# ---------------------------------------------------------------- 3. A sleeve with a pick order and a weight per signal
def sleeve(order, weight, keep=None, slots=20, cap=5):
    """capped_sleeve of the frozen backtest, with the day's signals taken by `order` and sized by `weight`."""
    s = SA.assign(_o=order, _w=weight)
    if keep is not None:
        s = s[keep]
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

eq_w = np.full(len(SA), 0.05)
base, tb = sleeve(SA.rsi.values, eq_w)
same = np.allclose(base[0].values, A_VER["sector cap"][0].values)
print(f"reproduces the frozen A sleeve exactly: {same}")
order_p = np.where(SA.p.notna(), -SA.p, 1e9 + SA.rsi)
size_p = np.where(SA.p.notna(), 0.05 * np.clip((SA.p - 0.50) / 0.15, 0.5, 1.5), 0.05)
VARS = {"P pick": (order_p, eq_w, None), "P pick + size": (order_p, size_p, None),
        "P pick + skip <55%": (order_p, eq_w, ~(SA.p < 0.55).values)}
TR = {"Frozen": tb}
for name, (o, w, keep) in VARS.items():
    A_VER[name], TR[name] = sleeve(o, w, keep)

# ---------------------------------------------------------------- fund runs
VERS = {"Frozen": "sector cap", **{k: k for k in VARS}}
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
R.to_csv("out/v7_prob_fund.csv", index=False); Y.to_csv("out/v7_prob_yearly.csv"); CAL.to_csv("out/v7_prob_calibration.csv")

pd.set_option("display.width", 220)
print("\nHonesty check — of the trades given each chance, how many really won:")
print(CAL.assign(predicted=CAL.predicted.map("{:.0%}".format), actual_win=CAL.actual_win.map("{:.0%}".format),
                 avg_trade=CAL.avg_trade.map("{:+.2%}".format)).to_string())
print("AUC (0.5 = coin flip):", {k: round(v, 3) for k, v in AUC.items()})
print("\nWhat the 2026 model leans on (standardized weight; + = raises the chance of profit):")
print(coef.round(3).to_string())
fmt = {"ret": "{:.1%}", "sharpe": "{:.2f}", "worst_drop": "{:.1%}", "worst_year": "{:.1%}", "up_months": "{:.0%}",
       "A_win": "{:.1%}", "A_avg": "{:+.2%}"}
print("\nWhole fund:"); print(R.assign(**{k: R[k].map(v.format) for k, v in fmt.items()}).to_string(index=False))
print("\nReturn by year:"); print(Y.map("{:+.1%}".format).to_string())
fz = R[R.version == "Frozen"].set_index("period")
print("\nAdopt rule (fund return AND Sharpe up in BOTH 2000-2012 and 2013-2026):")
for name in VARS:
    v = R[R.version == name].set_index("period")
    ok = all(v.loc[pp, "ret"] > fz.loc[pp, "ret"] and v.loc[pp, "sharpe"] > fz.loc[pp, "sharpe"] for pp in ["2000-2012", "2013-2026"])
    print(f"  {name:22s} {'PASS → shadow book' if ok else 'reject'}")
