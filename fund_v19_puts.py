"""TRIALS.md rows 53-54 (shadow overlays; the frozen engine and its Markov chains are only READ).

53a risk-driven protective puts: monthly 1-month SPY puts 5% out of the money, premium budget
    1.5% of the fund × max(0, (bear-risk score − 0.5) / 0.5)
53b = 53a + always 0.5% a month of 1-month SPY calls 5% out of the money
Pricing: Black-Scholes with VIX (× 1.10 puts, × 0.85 calls), T-bill rate, +5% of premium cost, held to expiry.
Run: PYTHONPATH=. python fund_v19_puts.py   (~6 min)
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
g, run6, RF, DATES, HPS = NS["g"], NS["run6"], NS["RF"], NS["DATES"], NS["HPS"]
V5 = NS["V5"]; FR, P_EXT, COMP = V5["FR"], V5["P_EXT"], V5["COMP"]
r0, *_ = run6(a_key="sector cap", fomc=True, return_parts=True)
log("engine loaded")

HP = HPS[(6, "macro")]
PRH = pd.concat([HP[y][0][lambda d, y=y: d.index.year == y] for y in sorted(HP)]).reindex(DATES)
READ = pd.DataFrame({"HMM wild states": PRH[[4, 5]].sum(1), "MSM volatility": FR.msm_vol.reindex(DATES),
                     "fat left tail (−α)": -FR.tail_mkt.reindex(DATES), "P(extreme stress)": P_EXT.reindex(DATES),
                     "composite stress": COMP.reindex(DATES)}, index=DATES)
PCT = READ.apply(lambda s: s.expanding(250).rank(pct=True))
SCORE = PCT.mean(axis=1).fillna(0.5)

SPY = g["E"]["SPY"].reindex(DATES).ffill()
VIX = pd.read_pickle("data_cache/vol_iVIX.pkl").Close.reindex(DATES).ffill() / 100
RATE = (RF.reindex(DATES).fillna(0) * 252).clip(lower=0)

def bs(S, K, T, r, v, call):
    T = max(T, 1e-6); d1 = (np.log(S / K) + (r + 0.5 * v * v) * T) / (v * np.sqrt(T)); d2 = d1 - v * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2) if call else K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

month = pd.Series(DATES.month, index=DATES); first = DATES[(month != month.shift(1)).values]
first = first[first >= "2000-01-01"]
def overlay(kind, budget_fn, otm, skew, cost=0.05):
    """Daily P&L (fraction of fund) of buying `budget_fn(day)` of premium each month and holding to expiry."""
    pnl = pd.Series(0.0, index=DATES); log_rows = []
    pos = DATES.get_indexer(first)
    for k, i0 in enumerate(pos):
        b = budget_fn(DATES[i0])
        if b <= 0 or not np.isfinite(SPY.iloc[i0]) or not np.isfinite(VIX.iloc[i0]):
            continue
        S0 = SPY.iloc[i0]; K = S0 * (1 + otm); n_days = 21
        v = lambda i: VIX.iloc[i] * skew
        p0 = bs(S0, K, n_days / 252, RATE.iloc[i0], v(i0), kind == "call")
        if p0 <= 1e-6:
            continue
        n = b / (p0 * (1 + cost))                                  # options per $1 of fund
        pnl.iloc[i0] -= n * p0 * cost                              # trading cost on the purchase day
        prev = p0; end = min(i0 + n_days, len(DATES) - 1)
        for i in range(i0 + 1, end + 1):
            left = (i0 + n_days - i) / 252
            val = max(SPY.iloc[i] - K, 0) if (kind == "call" and left <= 0) else (max(K - SPY.iloc[i], 0) if left <= 0 else
                  bs(SPY.iloc[i], K, left, RATE.iloc[i], v(i), kind == "call"))
            pnl.iloc[i] += n * (val - prev); prev = val
        log_rows.append(dict(day=DATES[i0], score=SCORE.loc[:DATES[i0]].iloc[-2] if i0 > 0 else np.nan, budget=b,
                             payoff_x=prev / (p0 * (1 + cost))))
    return pnl, pd.DataFrame(log_rows)

prev_score = lambda d: SCORE.shift(1).loc[d]
put_budget = lambda d: 0.015 * max(0.0, (prev_score(d) - 0.5) / 0.5)
PUT, PL = overlay("put", put_budget, -0.05, 1.10)
CALL, CL = overlay("call", lambda d: 0.005, 0.05, 0.85)
r53a = r0 + PUT; r53b = r0 + PUT + CALL
log("overlays done")

P = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
def st(x):
    eq = (1 + x).cumprod(); e = x - RF.reindex(x.index)
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=e.mean() / e.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())
rows, yearly = [], {}
for name, r in [("Frozen fund", r0), ("53a + risk-driven puts", r53a), ("53b + calls always + puts", r53b)]:
    yearly[name] = (1 + r["2000":]).groupby(r["2000":].index.year).prod() - 1
    for per, (a, b) in P.items():
        rows.append(dict(version=name, period=per, **st(r[a:b])))
R = pd.DataFrame(rows); Y = pd.DataFrame(yearly)
Y["puts alone"] = PUT["2000":].groupby(PUT["2000":].index.year).sum(); Y["calls alone"] = CALL["2000":].groupby(CALL["2000":].index.year).sum()
R.to_csv("out/v19_puts_fund.csv", index=False); Y.to_csv("out/v19_puts_yearly.csv"); PL.to_csv("out/v19_put_months.csv", index=False)

print("\nBear-risk score: correlation of its readings (past-only percentiles):"); print(PCT["2002":].corr().round(2).to_string())
print(f"\nMonths with puts: {len(PL)} of {len(first)}; average premium when bought {PL.budget.mean():.2%} of the fund; "
      f"premium spent per year ≈ {PL.budget.sum() / len(first) * 12:.2%}")
print("Months where puts paid ≥ 2× their cost:", [(d.strftime('%Y-%m'), round(x, 1)) for d, x in zip(PL.day, PL.payoff_x) if x >= 2])
print(f"Calls: paid ≥ 2× in {(CL.payoff_x >= 2).sum()} of {len(CL)} months; expired worthless in {(CL.payoff_x < 0.01).mean():.0%}")
print("\nWhole fund:")
print(R.assign(ret=R.ret.map("{:.1%}".format), sharpe=R.sharpe.map("{:.3f}".format), worst_drop=R.worst_drop.map("{:.1%}".format)).to_string(index=False))
print("\nBy year:"); print(Y.map("{:+.1%}".format).to_string())
f = R.set_index(["version", "period"]); P2 = ["2000-2012", "2013-2026"]
ok_a = all(f.loc[("53a + risk-driven puts", p), "sharpe"] > f.loc[("Frozen fund", p), "sharpe"] and
           f.loc[("53a + risk-driven puts", p), "worst_drop"] > f.loc[("Frozen fund", p), "worst_drop"] for p in P2)
ok_b = all(f.loc[("53b + calls always + puts", p), c] > f.loc[("Frozen fund", p), c] for p in P2 for c in ["ret", "sharpe"])
print(f"\nAdopt rule 53a (Sharpe up AND worst drop better, both periods): {'PASS' if ok_a else 'reject'}")
print(f"Adopt rule 53b (return AND Sharpe up, both periods): {'PASS' if ok_b else 'reject'}")
log("done")
