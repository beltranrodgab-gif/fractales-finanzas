"""Shadow test (TRIALS.md row 33, 1 trial): the row-32 ranking with every cost fix.

Lessons from row 32: the cross-sectional signal is real (t ≈ 3) but weekly trading of fast clues cost ~13%/yr.
Fixes:
  * slow clues only: mom12_1 (12-1 month momentum), lowvol (20-day volatility, low = good), hi52 (closeness to the
    52-week high), rev21 (21-day reversal); weights = average MONTHLY IC over all prior years (walk-forward)
  * monthly: signal at the month's last close, trade at the next close
  * buffer: buy on entering the top 10%, sell only below the top 30% (or on leaving the universe)
  * long only, equal weight; market hedged with SPY futures × past-252-day beta (clipped 0.5–1.5)
  * costs 0.10% per side per stock, 0.02% on hedge changes
Adopt (written before results): sleeve Sharpe after costs > 0.5 in BOTH 2002-12 and 2013-now AND fund (+0.5 ×
sleeve) return AND Sharpe up in BOTH periods.
Run: python fund_v12_slow.py   (~6 min)
"""
import io, glob, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

closes, dvols = {}, {}
for f in sorted(glob.glob("data_cache/fund2_*.pkl")):
    _, cl, dv = pd.read_pickle(f); closes.update(cl); dvols.update(dv)
_, spy, _ = pd.read_pickle(sorted(glob.glob("data_cache/market_*.pkl"))[-1])
DATES = spy.index; SPYR = spy.Close.squeeze().pct_change()
C = pd.DataFrame(closes).reindex(DATES).astype("float64"); DV = pd.DataFrame(dvols).reindex(DATES)[C.columns]
del closes, dvols
RET = C.pct_change(fill_method=None)
log(f"{C.shape[1]} stocks × {C.shape[0]} days")

# ---------------------------------------------------------------- monthly signal dates and clues
me = pd.Series(DATES, index=DATES).groupby(DATES.to_period("M")).last().values
pos = DATES.get_indexer(me); pos = pos[(pos >= 260) & (pos + 22 < len(DATES))]
SIG = DATES[pos]
CL = {"mom12_1": C.shift(21) / C.shift(252) - 1, "lowvol": -RET.rolling(20).std(),
      "hi52": C / C.rolling(252).max(), "rev21": -(C / C.shift(21) - 1)}
CL = {k: v.iloc[pos] for k, v in CL.items()}
UNI = (C.iloc[pos] > 5) & (DV.iloc[pos] > 10e6) & (C.notna().cumsum().iloc[pos] > 300)
FWD = pd.DataFrame(C.iloc[pos + 22].values / C.iloc[pos + 1].values - 1, index=SIG, columns=C.columns).where(UNI)
def xrank(df): return df.where(UNI).rank(axis=1, pct=True) - 0.5
RK = {k: xrank(v) for k, v in CL.items()}; FR = xrank(FWD)
def ic(rk):
    a, b = rk.where(FR.notna()), FR.where(rk.notna())
    a = a.sub(a.mean(1), axis=0); b = b.sub(b.mean(1), axis=0)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
IC = pd.DataFrame({k: ic(v) for k, v in RK.items()})
log(f"{len(SIG)} month-ends, median universe {int(UNI.sum(1).median())} stocks")

SCORE = pd.DataFrame(np.nan, index=SIG, columns=C.columns); WTS = {}
for y in range(2002, DATES[-1].year + 1):
    w = IC[IC.index < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=35)].mean(); WTS[y] = w   # forward months ended before January
    rows = SIG[SIG.year == y]
    if len(rows):
        SCORE.loc[rows] = sum(RK[k].loc[rows].fillna(0) * w[k] for k in RK).where(UNI.loc[rows])
SCORE = SCORE[SCORE.index >= "2002-01-01"]
IC["combined"] = ic(xrank(SCORE).reindex(SIG))
PCT = SCORE.rank(axis=1, pct=True)

# ---------------------------------------------------------------- buffered long-only portfolio
COST, HCOST = 0.001, 0.0002
trade_pos = DATES.get_indexer(SCORE.index) + 1
held = set(); Wt = {}; names = []
for d, tp in zip(SCORE.index, trade_pos):
    p = PCT.loc[d]
    held = {t for t in held if p.get(t, np.nan) > 0.70}               # keep while inside the top 30%
    held |= set(p.index[p > 0.90])                                     # add new top-10% names
    w = pd.Series(0.0, index=C.columns)
    if held:
        w[list(held)] = 1 / len(held)
    Wt[DATES[tp]] = w; names.append(len(held))
Wtr = pd.DataFrame(Wt).T
Wd = Wtr.reindex(DATES).ffill().fillna(0.0)
port = (Wd.shift(1) * RET.fillna(0.0)).sum(1)
turn = Wtr.diff().abs().sum(1); turn.iloc[0] = Wtr.iloc[0].abs().sum()
cost = (turn * COST).reindex(DATES).fillna(0.0)
start = Wtr.index[0]
# hedge: beta of the (before-cost) portfolio on SPY over the past 252 days, fixed at each rebalance
beta_d = port.rolling(252, min_periods=126).cov(SPYR) / SPYR.rolling(252, min_periods=126).var()
beta = beta_d.shift(1).reindex(Wtr.index).fillna(1.0).clip(0.5, 1.5)
hb = beta.reindex(DATES).ffill().fillna(1.0)
hcost = (beta.diff().abs().fillna(beta.iloc[0]) * HCOST).reindex(DATES).fillna(0.0)
hedged_gross = port - hb.shift(1).fillna(1.0) * SPYR.fillna(0.0)
SLV_g = hedged_gross[start:].iloc[1:]
SLV = (hedged_gross - cost - hcost)[start:].iloc[1:]
LONG = (port - cost)[start:].iloc[1:]
log(f"portfolio: median {int(np.median(names))} stocks held; turnover {turn.iloc[1:].mean():.2f} a month (2.0 = all replaced); "
    f"costs {(cost + hcost)[start:].sum() / ((DATES[-1] - start).days / 365.25):.2%} a year; average hedge beta {beta.mean():.2f}")

# ---------------------------------------------------------------- frozen fund + sleeve
NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
r0, *_ = NS["run6"](a_key="sector cap", fomc=True, return_parts=True)
RF = NS["RF"]
r1 = r0 + 0.5 * SLV.reindex(r0.index).fillna(0.0)
log("fund run done")

def st(x, excess):
    eq = (1 + x).cumprod(); e = x if excess else x - RF.reindex(x.index)
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=e.mean() / e.std() * np.sqrt(252), vol=x.std() * np.sqrt(252),
                worst_drop=(eq / eq.cummax() - 1).min())
PER = {"2002-2012": ("2002", "2012"), "2013-2026": ("2013", "2026"), "All 2002-2026": ("2002", "2026")}
rows = []
for per, (a, b) in PER.items():
    rows.append(dict(version="Sleeve before costs", period=per, **st(SLV_g[a:b], True)))
    rows.append(dict(version="Sleeve after costs", period=per, **st(SLV[a:b], True), corr_with_fund=SLV[a:b].corr(r0[a:b])))
    rows.append(dict(version="(long only, no hedge, after costs)", period=per, **st(LONG[a:b], False)))
    rows.append(dict(version="SPY", period=per, **st(SPYR[a:b].fillna(0), False)))
    rows.append(dict(version="Frozen fund", period=per, **st(r0[a:b], False)))
    rows.append(dict(version="Fund + 0.5 × sleeve", period=per, **st(r1[a:b], False)))
R = pd.DataFrame(rows)
ICS = pd.concat([pd.DataFrame({"period": per, "mean IC": IC[a:b].mean(), "t-stat": IC[a:b].mean() / IC[a:b].std() * np.sqrt(IC[a:b].count()),
                               "% months > 0": (IC[a:b] > 0).mean()}) for per, (a, b) in list(PER.items())[:2]])
Y = pd.DataFrame({"sleeve": (1 + SLV).groupby(SLV.index.year).prod() - 1,
                  "frozen fund": (1 + r0["2002":]).groupby(r0["2002":].index.year).prod() - 1,
                  "fund + sleeve": (1 + r1["2002":]).groupby(r1["2002":].index.year).prod() - 1})
R.to_csv("out/v12_slow_fund.csv", index=False); ICS.to_csv("out/v12_slow_ic.csv"); Y.to_csv("out/v12_slow_yearly.csv")

pd.set_option("display.width", 220)
print("\nEach slow clue: monthly rank correlation with next month's return (IC); |t| > 3 = reliable:")
print(ICS.round(4).to_string())
print("\nWeights the 2026 model uses:"); print(WTS[DATES[-1].year].round(4).to_string())
fmt = {"ret": "{:.1%}", "sharpe": "{:.2f}", "vol": "{:.1%}", "worst_drop": "{:.1%}", "corr_with_fund": "{:.2f}"}
print("\nResults:"); print(R.assign(**{k: R[k].map(lambda v, f=f: "" if pd.isna(v) else f.format(v)) for k, f in fmt.items()}).to_string(index=False))
print("\nReturn by year:"); print(Y.map("{:+.1%}".format).to_string())
f = R.set_index(["version", "period"])
s_ok = all(f.loc[("Sleeve after costs", p), "sharpe"] > 0.5 for p in ["2002-2012", "2013-2026"])
f_ok = all(f.loc[("Fund + 0.5 × sleeve", p), c] > f.loc[("Frozen fund", p), c] for p in ["2002-2012", "2013-2026"] for c in ["ret", "sharpe"])
print(f"\nRow 33 adopt rule: sleeve Sharpe > 0.5 both periods: {s_ok}; fund return AND Sharpe up both periods: {f_ok} → "
      f"{'PASS' if s_ok and f_ok else 'reject'}")
log("done")
