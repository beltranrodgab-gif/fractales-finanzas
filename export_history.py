"""Export the FROZEN fund's backtest (fund_v6 run6, frozen settings) for the website's History page (history.html).
Reads the frozen engine, changes nothing. Writes out/history/:
  daily.csv      date, fund return, SPY return, T-bill, equity on a $100,000 start, each sleeve's contribution and weight
  trades_A.csv   every System A (US dip buyer) trade the backtest actually took (20 slots, max 5 per sector, frozen
                 order: lowest RSI first): signal, entry, exit, ticker, sector, RSI, return, days held, and an approximate
                 dollar P&L on the $100,000 account (equity at entry × A's sleeve weight × 5% slot × return)
  summary.json   periods (2000–12 design, 2013–now check, all), yearly and monthly returns, trade stats
Backtest on free, survivor-only data: optimistic (see FROZEN_SYSTEM.md).
  PYTHONPATH=. python export_history.py       (GitHub: Actions → Research trial → export_history.py)
"""
import io, os, json, contextlib, time
import numpy as np, pandas as pd

T0 = time.time()
log = lambda m: print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)
NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES, SPY_RET = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"], NS["SPY_RET"]
SECT, hu = g["SECT"], g["hu"]
SA = g["SA"].reset_index(drop=True)
log("engine loaded")

ret, W2, worst, X = run6(a_key="sector cap", fomc=True, return_parts=True)
ret = ret.loc["2000":].dropna()
eq = 100_000 * (1 + ret).cumprod()
contrib = (W2 * X).reindex(ret.index)
OUT = "out/history"; os.makedirs(OUT, exist_ok=True)
D = pd.DataFrame({"ret": ret, "spy": SPY_RET.reindex(ret.index), "rf": RF.reindex(ret.index), "equity": eq})
for c in contrib.columns:
    D[f"c_{c}"] = contrib[c]
for c in W2.columns:
    D[f"w_{c}"] = W2[c].reindex(ret.index)
D.index.name = "date"
D.round(6).to_csv(f"{OUT}/daily.csv")
log(f"daily: {len(D)} days, sleeves {list(contrib.columns)}")

# ---- System A trades actually taken (same loop as fund_v3.capped_sleeve / fund_v14.sleeve, recording the picks)
s = SA[SA.signal >= "1999-06-01"]
if hu is not None:
    s = s[s.hurst < hu[1]]
s = s.sort_values(["signal", "rsi"])
sd = s.signal.values; sec = s.ticker.map(SECT).replace("", "Unknown").fillna("Unknown").values
filled = s.filled.values; ex = s.exit.values; paths = s.path.values
pnl = np.zeros(len(DATES)); open_x, taken = [], []
i, n = 0, len(s)
while i < n:
    d = sd[i]; j = i
    while j < n and sd[j] == d:
        j += 1
    open_x = [x for x in open_x if x[0] > d]; orders = 20 - len(open_x)
    for k in range(i, j):
        if orders <= 0:
            break
        if sec[k] != "Unknown" and sum(x[1] == sec[k] for x in open_x) >= 5:
            continue
        orders -= 1
        if filled[k]:
            open_x.append((ex[k], sec[k])); taken.append(k)
            days, pth = paths[k]; idx = DATES.get_indexer(days); ok = idx >= 0
            np.add.at(pnl, idx[ok], 0.05 * pth[ok])
    i = j
same = np.allclose(pnl, A_VER["sector cap"][0].values)
log(f"A trades taken: {len(taken)}; reproduces the frozen A sleeve: {same}")
T = s.iloc[taken][["signal", "entry", "exit", "ticker", "rsi", "ret"]].copy()
T["sector"] = sec[taken]
T["days"] = [len(p[0]) for p in paths[taken]]
eq_all = eq.reindex(DATES).ffill()
wA = W2["A"].reindex(DATES).ffill()
T["pnl_usd"] = [float(eq_all.asof(pd.Timestamp(e)) * wA.asof(pd.Timestamp(e)) * 0.05 * r) if pd.notna(eq_all.asof(pd.Timestamp(e))) else np.nan
                for e, r in zip(T.entry, T.ret)]
T = T[T.entry >= "2000-01-01"]
for c in ["signal", "entry", "exit"]:
    T[c] = pd.to_datetime(T[c]).dt.date
T.round({"rsi": 2, "ret": 5, "pnl_usd": 2}).to_csv(f"{OUT}/trades_A.csv", index=False)

# ---- summary
def stats(r):
    e = (1 + r).cumprod(); x = r - RF.reindex(r.index)
    return dict(ret=float(e.iloc[-1] ** (252 / len(r)) - 1), sharpe=float(x.mean() / x.std() * np.sqrt(252)),
                vol=float(r.std() * np.sqrt(252)), worst_drop=float((e / e.cummax() - 1).min()),
                best_day=float(r.max()), worst_day=float(r.min()), up_days=float((r > 0).mean()), days=int(len(r)),
                start=str(r.index[0].date()), end=str(r.index[-1].date()))
per = {"2000-2012 (design)": ret["2000":"2012"], "2013-now (check)": ret["2013":], "All years": ret}
yr = (1 + ret).groupby(ret.index.year).prod() - 1
spy_yr = (1 + D.spy.fillna(0)).groupby(ret.index.year).prod() - 1
mo = (1 + ret).groupby([ret.index.year, ret.index.month]).prod() - 1
contrib_yr = contrib.groupby(contrib.index.year).sum()
summary = dict(
    note="Backtest of the frozen fund on free survivor-only data (optimistic). Not paper or live results.",
    periods={k: stats(v) for k, v in per.items()},
    spy_periods={k: stats(D.spy.fillna(0)[v.index]) for k, v in per.items()},
    yearly=[dict(year=int(y), fund=float(v), spy=float(spy_yr[y])) for y, v in yr.items()],
    monthly=[dict(year=int(y), month=int(m), ret=float(v)) for (y, m), v in mo.items()],
    sleeve_contrib_yearly=[dict(year=int(y), **{k: float(v) for k, v in row.items()}) for y, row in contrib_yr.iterrows()],
    sleeves=list(contrib.columns), worst_1987_day_estimate=float(worst),
    a_trades=dict(n=int(len(T)), win_rate=float((T.ret > 0).mean()), avg=float(T.ret.mean()),
                  best=float(T.ret.max()), worst=float(T.ret.min()), avg_days=float(T.days.mean()), reproduces_frozen_sleeve=bool(same)))
with open(f"{OUT}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)
for k, v in summary["periods"].items():
    print(f"{k:22s} return {v['ret']:+.1%}/yr  Sharpe {v['sharpe']:.2f}  worst drop {v['worst_drop']:.1%}")
log("done")
