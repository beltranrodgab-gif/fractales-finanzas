"""TRIALS.md rows 55-57 (shadow overlays; the frozen engine and its Markov chains are only READ).

55 calm-time insurance: 2-month puts 10% out, 0.5% premium, when VIX is low AND an early warning is on
56 risk-driven put spreads: buy 5%-out put, sell 15%-out put, row 53's timing and budget
57 sell put spreads (5% / 15% out) when the bear-risk score > 0.7, max loss 2% of the fund
Run: PYTHONPATH=. python fund_v20_options.py   (~6 min)
"""
import io, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import norm
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)
pd.set_option("display.width", 220)

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, run6, RF, DATES, HPS, RAW = NS["g"], NS["run6"], NS["RF"], NS["DATES"], NS["HPS"], NS["RAW"]
V5 = NS["V5"]; FR, P_EXT, COMP = V5["FR"], V5["P_EXT"], V5["COMP"]
r0, *_ = run6(a_key="sector cap", fomc=True, return_parts=True)
log("engine loaded")

# same bear-risk score as row 53
HP = HPS[(6, "macro")]
PRH = pd.concat([HP[y][0][lambda d, y=y: d.index.year == y] for y in sorted(HP)]).reindex(DATES)
READ = pd.DataFrame({"hmm": PRH[[4, 5]].sum(1), "msm": FR.msm_vol.reindex(DATES), "tail": -FR.tail_mkt.reindex(DATES),
                     "pext": P_EXT.reindex(DATES), "comp": COMP.reindex(DATES)}, index=DATES)
SCORE = READ.apply(lambda s: s.expanding(250).rank(pct=True)).mean(axis=1).fillna(0.5)
SPY = g["E"]["SPY"].reindex(DATES).ffill()
VIX = pd.read_pickle("data_cache/vol_iVIX.pkl").Close.reindex(DATES).ffill() / 100
RATE = (RF.reindex(DATES).fillna(0) * 252).clip(lower=0)
# row 55 conditions (all as of yesterday)
vix_low = VIX <= VIX.expanding(250).quantile(0.40)
p345 = PRH[[3, 4, 5]].sum(1)
warn = (RAW.credit_chg.reindex(DATES) > 0) | (p345.rolling(20).mean() > p345.rolling(60).mean())
CALM_ON = (vix_low & warn).shift(1).fillna(False)
prev_score = SCORE.shift(1)

def bs(S, K, T, r, v, call=False):
    T = max(T, 1e-6); d1 = (np.log(S / K) + (r + 0.5 * v * v) * T) / (v * np.sqrt(T)); d2 = d1 - v * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2) if call else K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

month = pd.Series(DATES.month, index=DATES); first = DATES[(month != month.shift(1)).values]
first = first[first >= "2000-01-01"]
def overlay(legs, size_fn, days, side=+1, cost=0.05):
    """legs = [(otm, skew, +1 bought / −1 sold)]. side +1: buy the package with `size_fn` of NET premium;
    side −1: sell it, sized so the maximum loss = size_fn. Daily P&L as a fraction of the fund."""
    pnl = pd.Series(0.0, index=DATES); rows = []
    for i0 in DATES.get_indexer(first):
        b = size_fn(DATES[i0])
        if not (b > 0) or not np.isfinite(SPY.iloc[i0]) or not np.isfinite(VIX.iloc[i0]):
            continue
        S0 = SPY.iloc[i0]; Ks = [S0 * (1 + o) for o, _, _ in legs]
        val = lambda i, left: sum(q * (max(K - SPY.iloc[i], 0) if left <= 0 else bs(SPY.iloc[i], K, left, RATE.iloc[i], VIX.iloc[i] * sk))
                                  for K, (_, sk, q) in zip(Ks, legs))
        legp = [bs(S0, K, days / 252, RATE.iloc[i0], VIX.iloc[i0] * sk) for K, (_, sk, _) in zip(Ks, legs)]
        v0 = val(i0, days / 252); gross = sum(legp)
        if v0 <= 1e-6:
            continue
        if side > 0:
            n = b / (v0 + cost * gross)
        else:
            width = abs(Ks[0] - Ks[1]); n = b / max(width - v0 * (1 - cost), 1e-6)
        pnl.iloc[i0] -= n * cost * gross
        prev = v0; end = min(i0 + days, len(DATES) - 1)
        for i in range(i0 + 1, end + 1):
            v = val(i, (i0 + days - i) / 252); pnl.iloc[i] += side * n * (v - prev); prev = v
        rows.append(dict(day=DATES[i0], size=b, result=side * n * (prev - v0) - n * cost * gross))
    return pnl, pd.DataFrame(rows)

O55, L55 = overlay([(-0.10, 1.20, +1)], lambda d: 0.005 if CALM_ON.loc[d] else 0.0, 42)
O56, L56 = overlay([(-0.05, 1.10, +1), (-0.15, 1.30, -1)], lambda d: 0.015 * max(0.0, (prev_score.loc[d] - 0.5) / 0.5), 21)
O57, L57 = overlay([(-0.05, 1.10, +1), (-0.15, 1.30, -1)], lambda d: 0.02 if prev_score.loc[d] > 0.7 else 0.0, 21, side=-1)
log("overlays done")

P = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
def st(x):
    eq = (1 + x).cumprod(); e = x - RF.reindex(x.index)
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=e.mean() / e.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())
VERS = [("Frozen fund", r0, None), ("55 calm-time insurance", r0 + O55, O55), ("56 risk-driven put spreads", r0 + O56, O56),
        ("57 sell put spreads in fear", r0 + O57, O57)]
rows, Y = [], {}
for name, r, o in VERS:
    Y[name] = (1 + r["2000":]).groupby(r["2000":].index.year).prod() - 1
    if o is not None:
        Y[name[:2] + " overlay alone"] = o["2000":].groupby(o["2000":].index.year).sum()
    for per, (a, b) in P.items():
        rows.append(dict(version=name, period=per, **st(r[a:b])))
R = pd.DataFrame(rows); Y = pd.DataFrame(Y)
R.to_csv("out/v20_options_fund.csv", index=False); Y.to_csv("out/v20_options_yearly.csv")
for k, L in [("55", L55), ("56", L56), ("57", L57)]:
    if len(L):
        print(f"{k}: traded in {len(L)} of {len(first)} months; average size {L['size'].mean():.2%}; "
              f"won in {(L.result > 0).mean():.0%} of them; total result {L.result.sum():+.1%} of the fund; "
              f"best month {L.loc[L.result.idxmax(), 'day']:%Y-%m} ({L.result.max():+.2%}), worst {L.loc[L.result.idxmin(), 'day']:%Y-%m} ({L.result.min():+.2%})")
print("\nWhole fund:")
print(R.assign(ret=R.ret.map("{:.1%}".format), sharpe=R.sharpe.map("{:.3f}".format), worst_drop=R.worst_drop.map("{:.1%}".format)).to_string(index=False))
print("\nBy year:"); print(Y.map("{:+.1%}".format).to_string())
f = R.set_index(["version", "period"]); P2 = ["2000-2012", "2013-2026"]; B = "Frozen fund"
ins = lambda v: all(f.loc[(v, p), "sharpe"] > f.loc[(B, p), "sharpe"] and f.loc[(v, p), "worst_drop"] > f.loc[(B, p), "worst_drop"] for p in P2)
ok57 = all(f.loc[("57 sell put spreads in fear", p), c] > f.loc[(B, p), c] for p in P2 for c in ["ret", "sharpe"]) and \
       all(f.loc[("57 sell put spreads in fear", p), "worst_drop"] >= f.loc[(B, p), "worst_drop"] for p in P2)
print(f"\nAdopt rule 55 (Sharpe up AND worst drop better, both periods): {'PASS' if ins('55 calm-time insurance') else 'reject'}")
print(f"Adopt rule 56 (Sharpe up AND worst drop better, both periods): {'PASS' if ins('56 risk-driven put spreads') else 'reject'}")
print(f"Adopt rule 57 (return AND Sharpe up, worst drop no worse, both periods): {'PASS' if ok57 else 'reject'}")
log("done")
