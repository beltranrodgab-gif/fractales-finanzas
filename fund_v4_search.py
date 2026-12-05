# %% [markdown]
# # Fund v4 — search over every reasonable variation of the strategy
# Rules fixed before running (2026-12-05). Built on `fund_v3.py` (strict fills, futures account,
# 6-state HMM per-state Kelly, sleeves A B C H T M TOM AI).
#
# **Grid (5,184 versions):**
# * HMM states: 4 / 6 / 8;  HMM features: market only / + macro (yield curve, credit)
# * Kelly fraction: 0.25 / 0.35 / 0.5
# * System A version: base / ML filter / sector cap / ML filter + sector cap
# * Trend sleeve M: "12m" (v3) / "fast" (blend of 1-, 3- and 12-month signals, + oil, silver,
#   copper and 10-year Treasury futures)
# * Gross cap: 1.5 / 2.0 / 2.5
# * NEW crash cap (stock beta cap): none / 1.75 / 1.25 — scale all weights so that the estimated
#   stock-market exposure (yesterday's positions) stays under the cap; a 1987-style −20% day then
#   costs at most 20% × cap
# * NEW account volatility target: none / 20%/yr (trailing 60 days, only scales DOWN, floor 0.3)
# * Drawdown brake: off / on
# Gross cap and crash cap use YESTERDAY's slot occupancy (no same-day information).
#
# **"Reasonable risk"** (all three, design 2000–12): worst drop ≥ −25%, volatility ≤ 25%/yr, and the
# worst 1987-style day over 2000–now ≥ −35% (estimated stock exposure × −20%).
# **Selection (design only, plateau rule):** score = ½ own design return + ½ average design return of
# its neighbours (one setting changed by one step; for categories, every other choice).
# Highest score wins. Check 2013–now is reported, never used to choose.

# %%
import numpy as np, pandas as pd, io, contextlib, time, itertools, os, yfinance as yf
from math import sqrt
from statistics import NormalDist
T0 = time.time()
NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v3.py").read().split("# %% Versions")[0], NS)
g = NS
DATES, RF, SPY_RET, perf, with_brake = g["DATES"], g["RF"], g["SPY_RET"], g["perf"], g["with_brake"]
A_VER, HP, hmm_probs, kelly_weights = g["A_VER"], g["HP"], g["hmm_probs"], g["kelly_weights"]
B_gate, B5050, B_cost, C1, BOND_RET, GOLD_RET = g["B_gate"], g["B5050"], g["B_cost"], g["C1"], g["BOND_RET"], g["GOLD_RET"]
TOM_ON, TOM_UNIT, AI_UNIT, ai_occ = g["TOM_ON"], g["TOM_UNIT"], g["AI_UNIT"], g["ai_occ"]
FUT_DRAG, CASH_SPREAD = g["FUT_DRAG"], g["CASH_SPREAD"]
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 80)
print(f"v3 loaded ({time.time() - T0:.0f}s)")

# %% A version: ML filter + sector cap
A_VER["ML + sector cap"] = g["capped_sleeve"](g["SA_filter"])

# %% Trend sleeve, fast version (1/3/12-month blend, more futures markets)
f = f"{g['CACHE']}/v4_futures.pkl"
if os.path.exists(f):
    FX = pd.read_pickle(f)
else:
    with g["quiet"]():
        raw = yf.download(["CL=F", "SI=F", "HG=F", "ZN=F"], start="1998-01-01", auto_adjust=True, progress=False,
                          group_by="ticker")
    FX = pd.DataFrame({s: raw[s].Close for s in ["CL=F", "SI=F", "HG=F", "ZN=F"]}); FX.to_pickle(f)
FXd = FX.reindex(FX.index.union(DATES)).ffill().reindex(DATES)
FXd = FXd.where(FX.reindex(FX.index.union(DATES)).bfill().reindex(DATES).notna())
EXR2 = g["EXR"].join(FXd.pct_change().clip(-0.5, 0.5))
lx = np.log1p(EXR2)
sig = (np.sign(lx.rolling(21, min_periods=21).sum()) + np.sign(lx.rolling(63, min_periods=63).sum())
       + np.sign(lx.rolling(252, min_periods=252).sum())) / 3
sig = sig.where(lx.rolling(252, min_periods=252).sum().notna())
vol2 = EXR2.rolling(60, min_periods=60).std() * np.sqrt(252)
w2 = (sig * 0.10 / vol2).clip(-2, 2)
w2 = w2.div(w2.notna().sum(axis=1).replace(0, np.nan), axis=0)
Wm2 = w2.loc[g["month_end"]].reindex(DATES).ffill().shift(1).fillna(0)
M_FAST = (Wm2 * EXR2.fillna(0)).sum(axis=1) - 0.0003 * Wm2.diff().abs().sum(axis=1).fillna(0) \
         - Wm2.abs().sum(axis=1) * FUT_DRAG
EQ = ["SPY", "QQQ", "VGTSX", "VEIEX", "VGSIX"]
M_VER = {"12m": (g["M_UNIT"], g["Wm"][EQ].sum(axis=1)), "fast": (M_FAST, Wm2[EQ].sum(axis=1))}
print("M fast alone:", perf(M_FAST + RF), "| M 12m alone:", perf(g["M_UNIT"] + RF))

# %% HMM probabilities for every state count / feature set
FEATS = {"market": g["FEAT0"], "macro": g["FEAT_MACRO"]}
HPS = {(6, "market"): HP["base"], (6, "macro"): HP["macro"]}
for n in (4, 8):
    for k, F in FEATS.items():
        HPS[(n, k)] = hmm_probs(n, F)
print(f"HMMs ready ({time.time() - T0:.0f}s)")

# %% Kelly weights for every (states, features, Kelly, A, M) — 144 runs
SL = ["A", "B", "C", "H", "T", "M", "TOM", "AI"]
def make_X(a_key, m_key):
    a_pnl, a_occ = A_VER[a_key][0], A_VER[a_key][1]
    a_lag = a_occ.shift(1).fillna(0)
    b_exp = B_gate * (1 - a_lag).clip(lower=0)
    X = pd.DataFrame({"A": a_pnl - a_occ * RF, "B": b_exp * (B5050 - RF) - B_cost - b_exp * FUT_DRAG, "C": C1[0],
                      "H": -a_occ * (SPY_RET - RF) - a_occ * FUT_DRAG,
                      "T": 0.5 * BOND_RET + 0.5 * GOLD_RET - RF - FUT_DRAG,
                      "M": M_VER[m_key][0], "TOM": TOM_UNIT, "AI": AI_UNIT}).fillna(0)
    return X, a_occ, a_lag, b_exp

KW = {}
for a_key in ("base", "ML filter", "sector cap", "ML + sector cap"):
    for m_key in M_VER:
        X, *_ = make_X(a_key, m_key)
        for (n, fk), hp in HPS.items():
            for c in (0.25, 0.35, 0.5):
                KW[(n, fk, c, a_key, m_key)] = kelly_weights(X, hp, c)[0]
print(f"{len(KW)} Kelly weight sets ({time.time() - T0:.0f}s)")

# %% Account with gross cap, crash cap, volatility target, drawdown brake
ONE = pd.Series(1.0, index=DATES)
ai_lag = ai_occ.shift(1).fillna(0)

def account(W, a_key, m_key, gcap, bcap, vt, brake, return_parts=False):
    X, a_occ, a_lag, b_exp = XC[(a_key, m_key)]
    m_eq = M_VER[m_key][1]
    gross = W.A * a_lag + W.B * b_exp + 0.5 * W.H * a_lag + W["T"] + W.TOM * TOM_ON + W.AI * ai_lag
    beta = (1.2 * W.A * a_lag + 1.1 * W.B * b_exp - W.H * a_lag + W.TOM * TOM_ON + 0.8 * W.AI * ai_lag
            + W.M * m_eq).clip(lower=0)
    scale = (gcap / gross.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    if bcap:
        scale = np.minimum(scale, (bcap / beta.replace(0, np.nan)).clip(upper=1.0).fillna(1.0))
    W2 = W.mul(scale, axis=0)
    cash_used = W2.A * a_occ + W2.AI * ai_occ
    ret = RF + (W2 * X).sum(axis=1) - (cash_used - 1).clip(lower=0) * CASH_SPREAD
    if vt:
        s3 = (vt / (ret.rolling(60).std() * np.sqrt(252))).shift(1).clip(0.3, 1.0).fillna(1.0)
        ret = RF + s3 * (ret - RF); beta = beta * s3
    else:
        s3 = 1.0
    if brake:
        ret = with_brake(ret, ONE)
    worst_day = -0.20 * (beta * scale).loc["2000":].max()
    if return_parts:
        return ret, W2 * (s3 if vt else 1), worst_day
    return ret, worst_day

XC = {(a, m): make_X(a, m) for a in ("base", "ML filter", "sector cap", "ML + sector cap") for m in M_VER}

def stats(r, a, b):
    d = r[(r.index >= a) & (r.index <= b)]; ex = d - RF.loc[d.index]; eq = (1 + d).cumprod()
    return ((eq.iloc[-1] ** (252 / len(d)) - 1) * 100, ex.mean() / ex.std() * np.sqrt(252),
            (eq / eq.cummax() - 1).min() * 100, d.std() * np.sqrt(252) * 100)

DIMS = dict(n=[4, 6, 8], feat=["market", "macro"], c=[0.25, 0.35, 0.5],
            a=["base", "ML filter", "sector cap", "ML + sector cap"], m=["12m", "fast"],
            gcap=[1.5, 2.0, 2.5], bcap=[None, 1.75, 1.25], vt=[None, 0.20], brake=[False, True])
ORDERED = {"n", "c", "gcap", "bcap"}
rows = []
for combo_ in itertools.product(*DIMS.values()):
    p = dict(zip(DIMS, combo_))
    r, wd = account(KW[(p["n"], p["feat"], p["c"], p["a"], p["m"])], p["a"], p["m"], p["gcap"], p["bcap"], p["vt"],
                    p["brake"])
    dC, dS, dD, dV = stats(r, "2000-01-01", "2012-12-31")
    cC, cS, cD, cV = stats(r, "2013-01-01", "2100-01-01")
    aC, aS, aD, aV = stats(r, "2000-01-01", "2100-01-01")
    rows.append({**p, "d_CAGR": dC, "d_Sharpe": dS, "d_MaxDD": dD, "d_vol": dV, "c_CAGR": cC, "c_Sharpe": cS,
                 "c_MaxDD": cD, "all_CAGR": aC, "all_Sharpe": aS, "all_MaxDD": aD, "worst_1987_day": wd * 100})
    if len(rows) % 500 == 0:
        print(f"  {len(rows)} versions ({time.time() - T0:.0f}s)", flush=True)
R = pd.DataFrame(rows)
R["bcap"] = R.bcap.fillna(0); R["vt"] = R.vt.fillna(0)
DIMS["bcap"] = [0, 1.75, 1.25]; DIMS["vt"] = [0, 0.20]
R.to_pickle(f"{g['CACHE']}/v4_grid.pkl")

# %% Risk rule + plateau score (design only)
R["ok"] = (R.d_MaxDD >= -25) & (R.d_vol <= 25) & (R.worst_1987_day >= -35 - 1e-6)   # tolerance: the 1.75 cap gives exactly −35.0
key = list(DIMS)
idx = {tuple(r): i for i, r in enumerate(R[key].itertuples(index=False))}
dC = R.d_CAGR.values
def neighbours(i):
    row = R.loc[i, key].to_dict(); out = []
    for d, vals in DIMS.items():
        vals = list(vals); j = vals.index(row[d])
        cand = [vals[k] for k in (j - 1, j + 1) if 0 <= k < len(vals)] if d in ORDERED else \
            [v for v in vals if v != row[d]]
        for v in cand:
            out.append(idx[tuple({**row, d: v}[k] for k in key)])
    return out
R["plateau"] = [0.5 * dC[i] + 0.5 * dC[neighbours(i)].mean() for i in range(len(R))]
R["nb_ok_share"] = [R.ok.values[neighbours(i)].mean() for i in range(len(R))]
ok = R[R.ok]
print(f"\n{len(R)} versions, {len(ok)} pass the risk rule")

show = ["n", "feat", "c", "a", "m", "gcap", "bcap", "vt", "brake", "d_CAGR", "d_Sharpe", "d_MaxDD", "plateau",
        "c_CAGR", "c_Sharpe", "c_MaxDD", "all_CAGR", "all_Sharpe", "all_MaxDD", "worst_1987_day"]
best = ok.sort_values("plateau", ascending=False)
print("\n=== Top 15 by the plateau score (design only) ==="); print(best[show].head(15).round(2).to_string())
naive = ok.sort_values("d_CAGR", ascending=False)
print("\n=== For comparison: top 5 by raw design return (no plateau) ==="); print(naive[show].head(5).round(2).to_string())

# %% What each setting does on average (passing versions, design and check)
print("\n=== Average effect of each setting (versions that pass the risk rule) ===")
for d in key:
    t = ok.groupby(d)[["d_CAGR", "d_Sharpe", "c_CAGR", "c_Sharpe", "all_MaxDD", "worst_1987_day"]].mean().round(2)
    t["n_pass"] = ok.groupby(d).size(); t["pass_rate_%"] = (R.groupby(d).ok.mean() * 100).round(0)
    print(f"\n-- {d}"); print(t.to_string())

# %% The chosen version in detail
ch = best.iloc[0]
p = {k: ch[k] for k in key}
bc = None if p["bcap"] == 0 else p["bcap"]; vt = None if p["vt"] == 0 else p["vt"]
r, W, wd = account(KW[(p["n"], p["feat"], p["c"], p["a"], p["m"])], p["a"], p["m"], p["gcap"], bc, vt, p["brake"],
                   return_parts=True)
v3 = account(KW[(6, "market", 0.25, "ML filter", "12m")], "ML filter", "12m", 2.0, None, None, True)[0]
print(f"\nCHOSEN: {p}")
tabl = pd.DataFrame({(k, lab): perf(s, a, b) for k, s in {"chosen": r, "v3 pick (lagged caps)": v3, "SPY": SPY_RET + 0}.items()
                     for lab, (a, b) in {"design": ("2000-01-01", "2012-12-31"), "check": ("2013-01-01", "2100"),
                                         "ALL": ("2000-01-01", "2100")}.items()}).T
print(tabl)
yr = pd.DataFrame({"chosen": r, "v3 pick": v3, "SPY": SPY_RET}).loc["2000":]
print("\nYearly returns %:"); print(((1 + yr).groupby(yr.index.year).prod() - 1).mul(100).round(1).T)
print("\nAverage weights by year:"); print(W.loc["2000":].groupby(W.loc["2000":].index.year).mean().round(2).T)
print(f"\nworst 1987-style day estimate: {wd:.1%}")

# robustness of the chosen version
blocks = [("2000", "2004"), ("2005", "2009"), ("2010", "2014"), ("2015", "2019"), ("2020", "2100")]
print(pd.DataFrame({f"{a}-{b[:4] if b != '2100' else 'now'}": perf(r, f"{a}-01-01", f"{b}-12-31") for a, b in blocks}).T)
sl = g["sleeve"]; SRC = {"base": g["SA"], "ML filter": g["SA_filter"]}
if "sector" in p["a"]:
    A_VER["costx2"] = g["capped_sleeve"](g["SA_filter"] if "ML" in p["a"] else g["SA"], extra_cost=0.001)
else:
    A_VER["costx2"] = sl(SRC[p["a"]], sizing=g["sz"], heat=g["ht"], hurst=g["hu"], extra_cost=0.001)
XC[("costx2", p["m"])] = make_X("costx2", p["m"])
Xc = XC[("costx2", p["m"])][0]
Wc = kelly_weights(Xc, HPS[(p["n"], p["feat"])], p["c"])[0]
r2 = account(Wc, "costx2", p["m"], p["gcap"], bc, vt, p["brake"])[0]
print(pd.DataFrame({"as chosen": perf(r), "stock costs ×2": perf(r2), "start 2003": perf(r.loc["2003":])}).T)
rng = np.random.default_rng(0); yrs = sorted(set(r.loc["2000":].index.year)); wins = 0
for _ in range(1000):
    pick = rng.choice(yrs, len(yrs))
    a_ = pd.concat([r.loc[str(y)] - RF.loc[str(y)] for y in pick]); b_ = pd.concat([SPY_RET.loc[str(y)] - RF.loc[str(y)] for y in pick])
    wins += (a_.mean() / a_.std()) > (b_.mean() / b_.std())
print(f"bootstrap (12-month blocks): Sharpe beats SPY in {wins / 10:.0f}% of 1000 resamples")

# %% Deflated Sharpe with every version tried
N_TRIALS = 247 + len(R)
ex = (r - RF).loc["2000":]
sr = ex.mean() / ex.std(); Tn = len(ex); sk = ex.skew(); ku = ex.kurt() + 3
sr_var = (1 - sk * sr + (ku - 1) / 4 * sr ** 2) / (Tn - 1)
gm = 0.5772156649; nd = NormalDist()
sr0 = sqrt(sr_var) * ((1 - gm) * nd.inv_cdf(1 - 1 / N_TRIALS) + gm * nd.inv_cdf(1 - 1 / (N_TRIALS * np.e)))
print(f"\nDeflated Sharpe: annual Sharpe {sr * np.sqrt(252):.2f}, luck hurdle after {N_TRIALS} trials "
      f"{sr0 * np.sqrt(252):.2f} → probability the edge is real {nd.cdf((sr - sr0) / sqrt(sr_var)):.1%}")
print(f"\nToday's weights: {W.iloc[-1].round(2).to_dict()}")
print(f"total run time {time.time() - T0:.0f}s")
