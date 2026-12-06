"""Shadow test (TRIALS.md row 32, 1 trial): breadth — rank every US stock every week, long the best 10%, short the worst 10%.

Why: skill ≈ signal quality × √(independent bets). System A makes a few hundred bets a year, mostly on the same
panic days; ranking ~1,000-3,000 stocks every week turns weak clues into thousands of small bets.
Clues (closes and $volume only): rev5, rev21 (short-term reversal), mom12_1 (12-1 month momentum), lowvol
(20-day volatility, low = good), dev20 (distance below the 20-day average), hi52 (closeness to the 52-week high),
hurst (100-day variance-ratio Hurst).
  1. each clue's weekly rank correlation (IC) with next week's return, per period, with t-stat
  2. combined score = clue ranks × each clue's average IC over all PRIOR years (walk-forward, from 2002)
  3. long-short sleeve: top 10% long, bottom 10% short, equal weight, $-neutral; signal at Friday's close, trade at
     the next close, hold 5 days; 0.10% per side + 1.5%/yr borrow on the short side
  4. frozen fund + 0.5 × sleeve
Adopt (written before results): sleeve Sharpe after costs > 0.5 in BOTH 2002-12 and 2013-now AND fund return AND
Sharpe up in BOTH periods.
Run: python fund_v11_crosssection.py   (~10 min)
"""
import io, glob, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

closes, dvols = {}, {}
for f in sorted(glob.glob("data_cache/fund2_*.pkl")):
    _, cl, dv = pd.read_pickle(f); closes.update(cl); dvols.update(dv)
_, spy, _ = pd.read_pickle(sorted(glob.glob("data_cache/market_*.pkl"))[-1])
DATES = spy.index
C = pd.DataFrame(closes).reindex(DATES).astype("float64"); DV = pd.DataFrame(dvols).reindex(DATES)[C.columns]
del closes, dvols
RET = C.pct_change(fill_method=None)
log(f"{C.shape[1]} stocks × {C.shape[0]} days")

# ---------------------------------------------------------------- clues at weekly signal dates (Friday or last day of the week)
wk = pd.Series(DATES, index=DATES).groupby(DATES.to_period("W-FRI")).last().values
pos = DATES.get_indexer(wk); pos = pos[(pos >= 260) & (pos + 6 < len(DATES))]
SIG = DATES[pos]
lc = np.log(C)
CL = {"rev5": -(C / C.shift(5) - 1), "rev21": -(C / C.shift(21) - 1), "mom12_1": C.shift(21) / C.shift(252) - 1,
      "lowvol": -RET.rolling(20).std(), "dev20": -(lc - lc.rolling(20).mean()), "hi52": C / C.rolling(252).max(),
      "hurst": (0.5 * np.log(lc.diff(10).rolling(100).var() / (10 * lc.diff().rolling(100).var())) / np.log(10) + 0.5).clip(0, 1)}
CL = {k: v.iloc[pos] for k, v in CL.items()}
hist = C.notna().cumsum().iloc[pos]
UNI = (C.iloc[pos] > 5) & (DV.iloc[pos] > 10e6) & (hist > 300)
FWD = pd.DataFrame(C.iloc[pos + 6].values / C.iloc[pos + 1].values - 1, index=SIG, columns=C.columns)   # trade at next close, hold 5 days
FWD = FWD.where(UNI)
log(f"{len(SIG)} weekly dates, median universe {int(UNI.sum(1).median())} stocks")

def xrank(df):            # cross-sectional percentile rank centred on 0, universe only
    return df.where(UNI).rank(axis=1, pct=True) - 0.5
RK = {k: xrank(v) for k, v in CL.items()}
FR = xrank(FWD)
def ic(rk):               # weekly Spearman IC = Pearson of ranks
    a, b = rk.where(FR.notna()), FR.where(rk.notna())
    a = a.sub(a.mean(1), axis=0); b = b.sub(b.mean(1), axis=0)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
IC = pd.DataFrame({k: ic(v) for k, v in RK.items()})
log("clue ICs done")

# ---------------------------------------------------------------- walk-forward combined score
SCORE = pd.DataFrame(np.nan, index=SIG, columns=C.columns); WTS = {}
for y in range(2002, DATES[-1].year + 1):
    past = IC[IC.index < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=10)]   # forward windows that ended before January
    w = past.mean(); WTS[y] = w
    rows = SIG[(SIG.year == y)]
    if len(rows):
        SCORE.loc[rows] = sum(RK[k].loc[rows].fillna(0) * w[k] for k in RK).where(UNI.loc[rows])
SCORE = SCORE[SCORE.index >= "2002-01-01"]
IC["combined"] = ic(xrank(SCORE).reindex(SIG))
dec = SCORE.rank(axis=1, pct=True)
D = pd.DataFrame({f"D{q + 1}": FWD.loc[SCORE.index].where((dec > q / 10) & (dec <= (q + 1) / 10)).mean(1) for q in range(10)})

# ---------------------------------------------------------------- long-short sleeve, daily P&L
COST, BORROW = 0.001, 0.015 / 252
W = pd.DataFrame(0.0, index=DATES, columns=C.columns)
trade_pos = DATES.get_indexer(SCORE.index) + 1
for d, tp in zip(SCORE.index, trade_pos):
    q = dec.loc[d]; lo_, hi_ = q <= 0.1, q > 0.9
    w = pd.Series(0.0, index=C.columns)
    if hi_.sum() >= 20 and lo_.sum() >= 20:
        w[hi_] = 1 / hi_.sum(); w[lo_] = -1 / lo_.sum()
    W.iloc[tp] = w.values
Wd = W.iloc[trade_pos].reindex(DATES).ffill().fillna(0.0)          # held from the trade close until the next trade close
gross = (Wd.shift(1) * RET.fillna(0.0)).sum(1)
turn = Wd.diff().abs().sum(1).where(pd.Series(DATES.isin(DATES[trade_pos]), index=DATES), 0.0)
net = gross - turn * COST - BORROW * (Wd.shift(1) < 0).astype(float).mul(-Wd.shift(1)).sum(1)
SLV = net[net.index >= DATES[trade_pos[0]]]
log(f"sleeve built; average weekly turnover {turn[turn > 0].mean():.2f} (4.0 = both sides fully replaced)")

# ---------------------------------------------------------------- frozen fund + sleeve
NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
r0, *_ = NS["run6"](a_key="sector cap", fomc=True, return_parts=True)
RF = NS["RF"]
r1 = r0 + 0.5 * SLV.reindex(r0.index).fillna(0.0)
log("fund runs done")

PER = {"2002-2012": ("2002", "2012"), "2013-2026": ("2013", "2026"), "All 2002-2026": ("2002", "2026")}
def st(x, excess):
    eq = (1 + x).cumprod(); e = x if excess else x - RF.reindex(x.index)
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=e.mean() / e.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())
rows = []
for per, (a, b) in PER.items():
    rows.append(dict(version="Sleeve before costs", period=per, **st(gross[a:b], True)))
    rows.append(dict(version="Sleeve after costs", period=per, **st(SLV[a:b], True), corr_with_fund=SLV[a:b].corr(r0[a:b])))
    rows.append(dict(version="Frozen fund", period=per, **st(r0[a:b], False)))
    rows.append(dict(version="Fund + 0.5 × sleeve", period=per, **st(r1[a:b], False)))
R = pd.DataFrame(rows)
ICS = []
for per, (a, b) in {"2002-2012": ("2002", "2012"), "2013-2026": ("2013", "2026")}.items():
    x = IC[a:b]
    ICS.append(pd.DataFrame({"period": per, "mean IC": x.mean(), "t-stat": x.mean() / x.std() * np.sqrt(x.count()),
                             "% weeks > 0": (x > 0).mean()}))
ICS = pd.concat(ICS)
Y = pd.DataFrame({"sleeve": (1 + SLV).groupby(SLV.index.year).prod() - 1,
                  "frozen fund": (1 + r0["2002":]).groupby(r0["2002":].index.year).prod() - 1,
                  "fund + sleeve": (1 + r1["2002":]).groupby(r1["2002":].index.year).prod() - 1})
R.to_csv("out/v11_cross_fund.csv", index=False); ICS.to_csv("out/v11_cross_ic.csv"); Y.to_csv("out/v11_cross_yearly.csv")

pd.set_option("display.width", 220)
print("\nEach clue: weekly rank correlation with next week's return (IC); |t| > 3 = reliable:")
print(ICS.round(4).to_string())
print("\nWeights the 2026 model uses (average IC of past years):"); print(WTS[DATES[-1].year].round(4).to_string())
print("\nAverage 5-day return by decile of the combined score (D10 = best):")
print(pd.DataFrame({"2002-2012": D["2002":"2012"].mean(), "2013-2026": D["2013":].mean()}).map("{:+.3%}".format).T.to_string())
fmt = {"ret": "{:.1%}", "sharpe": "{:.2f}", "worst_drop": "{:.1%}", "corr_with_fund": "{:.2f}"}
print("\nResults:"); print(R.assign(**{k: R[k].map(lambda v, f=f: "" if pd.isna(v) else f.format(v)) for k, f in fmt.items()}).to_string(index=False))
print("\nReturn by year:"); print(Y.map("{:+.1%}".format).to_string())
s_ok = all(R[(R.version == "Sleeve after costs") & (R.period == p)].sharpe.iloc[0] > 0.5 for p in ["2002-2012", "2013-2026"])
f = R.set_index(["version", "period"])
f_ok = all(f.loc[("Fund + 0.5 × sleeve", p), c] > f.loc[("Frozen fund", p), c] for p in ["2002-2012", "2013-2026"] for c in ["ret", "sharpe"])
print(f"\nRow 32 adopt rule: sleeve Sharpe > 0.5 both periods: {s_ok}; fund return AND Sharpe up both periods: {f_ok} → "
      f"{'PASS' if s_ok and f_ok else 'reject'}")
log("done")
