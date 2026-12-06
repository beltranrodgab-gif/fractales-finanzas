"""TRIALS.md rows 41-42 (shadow; rules written before results).

41 probability model (pick + size) + 30 A slots when yesterday's VIX > 30
42 bolder sizing by predicted profit: ridge forecast of each trade's return → size 1.25%–8.75%, order by P
Comparator for both: the probability model alone (pick + size, row 26).
Run: python fund_v15_combo.py   (~6 min)
"""
import io, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from prob_model import FEATS
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"]
SECT, hu = g["SECT"], g["hu"]
SC = pd.read_pickle("data_cache/v7_scores.pkl")
SA = g["SA"].merge(SC[["ticker", "signal", "ou", "frac", "kappa", "age"]], on=["ticker", "signal"], how="left").reset_index(drop=True)
VIX_Y = pd.read_pickle("data_cache/vol_iVIX.pkl").Close.shift(1).reindex(DATES, method="ffill")
vy = VIX_Y.to_dict()
log("engine loaded")

def walk(make, target, proba):
    out = np.full(len(SA), np.nan)
    for y in range(2002, DATES[-1].year + 1):
        start = pd.Timestamp(f"{y}-01-01")
        te = ((SA.signal >= start) & (SA.signal < pd.Timestamp(f"{y + 1}-01-01"))).values
        if te.sum() == 0:
            continue
        trn = SA[SA.filled & (SA.exit < start)]
        med = trn[FEATS].median(); lo, hi = trn[FEATS].quantile(0.01), trn[FEATS].quantile(0.99)
        Xtr = trn[FEATS].fillna(med).clip(lo, hi, axis=1); Xte = SA.loc[te, FEATS].fillna(med).clip(lo, hi, axis=1)
        m = make(); m.fit(Xtr, target(trn))
        if proba:
            out[te] = m.predict_proba(Xte)[:, 1]
        else:
            ptr = np.sort(m.predict(Xtr)); out[te] = np.searchsorted(ptr, m.predict(Xte)) / len(ptr)
    return out
SA["p"] = walk(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), lambda d: (d.ret > 0).astype(int), True)
SA["rq"] = walk(lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                lambda d: d.ret.clip(d.ret.quantile(0.01), d.ret.quantile(0.99)), False)
log("models done")

def sleeve(order, weight, slots_fn=lambda d: 20, cap=5):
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
        open_x = [x for x in open_x if x[0] > d]; orders = slots_fn(d) - len(open_x)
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
    return (pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.5), None), pd.DataFrame(taken, columns=["signal", "ret", "w"])

o_p = np.where(SA.p.notna(), -SA.p, 1e9 + SA.rsi)
w_p = np.where(SA.p.notna(), 0.05 * np.clip((SA.p - 0.50) / 0.15, 0.5, 1.5), 0.05)
w_r = np.where(SA.rq.notna(), 0.05 * (0.25 + 1.5 * SA.rq.fillna(0.5)), 0.05)
big = lambda d: 30 if vy.get(pd.Timestamp(d), 0) > 30 else 20
TR = {}
A_VER["prob model"], TR["prob model"] = sleeve(o_p, w_p)
A_VER["41 prob + big-panic slots"], TR["41 prob + big-panic slots"] = sleeve(o_p, w_p, big)
A_VER["42 prob order + profit sizing"], TR["42 prob order + profit sizing"] = sleeve(o_p, w_r)
_, TR["Frozen fund"] = sleeve(SA.rsi.values, np.full(len(SA), 0.05))

F = SA[SA.filled & (SA.hurst < 0.5) & SA.rq.notna()].copy()
F["period"] = np.where(F.signal <= "2012-12-31", "2002-2012", "2013-2026")
F["q"] = pd.qcut(F.rq, 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
RQ = F.groupby(["period", "q"], observed=True).ret.agg(trades="size", avg="mean", win=lambda r: (r > 0).mean())

P = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
rows, yearly = [], {}
for name, key in [("Frozen fund", "sector cap"), ("prob model", "prob model"), ("41 prob + big-panic slots", "41 prob + big-panic slots"),
                  ("42 prob order + profit sizing", "42 prob order + profit sizing")]:
    r, *_ = run6(a_key=key, fomc=True, return_parts=True)
    yearly[name] = (1 + r["2000":]).groupby(r["2000":].index.year).prod() - 1
    for per, (a, b) in P.items():
        x = r[a:b]; ex = x - RF[a:b]; eq = (1 + x).cumprod(); t = TR[name]; t = t[(t.signal >= a) & (t.signal <= f"{b}-12-31")]
        rows.append(dict(version=name, period=per, ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252),
                         worst_drop=(eq / eq.cummax() - 1).min(), worst_year=yearly[name].loc[int(a):int(b)].min(),
                         A_trades=len(t), A_win=(t.ret > 0).mean(), A_avg=t.ret.mean()))
R = pd.DataFrame(rows); Y = pd.DataFrame(yearly)
R.to_csv("out/v15_combo_fund.csv", index=False); Y.to_csv("out/v15_combo_yearly.csv")
pd.set_option("display.width", 220)
print("\nProfit forecast — real A trades by forecast fifth:")
print(RQ.assign(avg=RQ.avg.map("{:+.2%}".format), win=RQ.win.map("{:.1%}".format)).to_string())
fmt = {"ret": "{:.1%}", "sharpe": "{:.3f}", "worst_drop": "{:.1%}", "worst_year": "{:.1%}", "A_win": "{:.1%}", "A_avg": "{:+.2%}"}
print("\nWhole fund:"); print(R.assign(**{k: R[k].map(v.format) for k, v in fmt.items()}).to_string(index=False))
print("\nReturn by year:"); print(Y.map("{:+.1%}".format).to_string())
f = R.set_index(["version", "period"])
for v in ["41 prob + big-panic slots", "42 prob order + profit sizing"]:
    ok = all(f.loc[(v, p), c] > f.loc[("prob model", p), c] for p in ["2000-2012", "2013-2026"] for c in ["ret", "sharpe"])
    print(f"Adopt rule {v} (return AND Sharpe above the probability model, both periods): {'PASS' if ok else 'reject'}")
log("done")
