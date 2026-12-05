# %% [markdown]
# # Fund v6 — fixing the weak spots
# Rules fixed before running (2026-12-05). Base = v5 chosen (v4 pick + fractal tail-adjusted Kelly +
# soft awareness tilts). Each fix changes one thing; all judged by the frozen rule.
#
# | # | Weak spot | Fix |
# |---|---|---|
# | W1 | C pays only in extreme crashes, stock shorts cost 5% borrow | **C sectors**: extra sleeve CS — in the crash regime, short the 3 weakest S&P sectors (lowest 3-month return) with sector futures (no borrow fee; 0.25%/yr drag, 0.02% per switch) |
# | W2 | C starts late | **C fast trigger**: SPY below its 200-day average AND (VIX > 25 OR credit spread up ≥ 0.40 points in 20 days OR VIX term structure inverted: VIX > VIX3M), all as of yesterday |
# | W3 | | W1 + W2 |
# | W4 | A idle in calm markets (2015–19) | **A calm 5**: add signals when VIX ≤ 20 with RSI(2) < 5 (same exits, same slots) |
# | W5 | | **A calm 10**: VIX ≤ 20 with RSI(2) < 10 |
# | W6 | fills cost ~5 pts/yr | **limit 0.25×ATR** below the close (fills more often, cheaper entry lost) |
# | W7 | | **limit 0.75×ATR** (deeper, fills less, better price) |
# | W8 | new independent stream | **Fed-meeting drift**: sleeve FOMC = long S&P futures the day before and the day of every scheduled Fed decision |
# | W9 | stress signals reversed after 2009 | **QE regime in the HMM**: + Fed money growth (monetary base, 6 months) as a market-model input |
# | W10 | | **tilts off in QE**: awareness tilts switched off while the Fed balance sheet grew > 5% in 26 weeks |
# | W11 | | winners combined (every fix whose design Sharpe beat the base) |
# | W12 | | everything (one A version: calm 10 if it beat calm 5 on design, else calm 5; depth likewise) |
# Selection: v4 risk rule + design Sharpe ≥ base; highest design return. Check 2013–now only reported.

# %%
import numpy as np, pandas as pd, io, contextlib, time, os, glob
from math import sqrt
from statistics import NormalDist
T0 = time.time()
V5 = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v5.py").read().split("# %% Frozen selection")[0], V5)
g, V2, E, AE, AD = V5["g"], V5["V2"], V5["E"], V5["AE"], V5["AD"]
DATES, RF, SPY_RET, perf, BOUNDS = V5["DATES"], V5["RF"], V5["SPY_RET"], V5["perf"], V5["BOUNDS"]
make_X, kelly5, HPS, BASE, M_VER = V5["make_X"], V5["kelly5"], V5["HPS"], V5["BASE"], V5["M_VER"]
Z, VER, RAW, A_VER = V5["Z"], V5["VER"], V5["RAW"], V5["A_VER"]
TOM_ON, ai_occ, ai_lag, CASH_SPREAD, FUT_DRAG = V5["TOM_ON"], V5["ai_occ"], V5["ai_lag"], V5["CASH_SPREAD"], g["FUT_DRAG"]
SPY_UP, VIX_Y, CRASH = E["SPY_UP"], E["VIX_Y"], E["CRASH"]
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
print(f"v5 engine loaded ({time.time() - T0:.0f}s)")

# %% New building blocks
# W2: fast crash trigger (all as of yesterday's close)
lag = lambda s: s.reindex(DATES).shift(1)
FAST = (~SPY_UP) & ((VIX_Y > 25) | (lag(RAW.credit_chg) >= 0.40) | (lag(RAW.vix_term) > 1.0))
FAST = FAST.fillna(False)
print(f"crash regime on {CRASH.loc['2000':].mean():.1%} of days, fast trigger {FAST.loc['2000':].mean():.1%}")
C_FAST = g["sleeve"](V2["SC"], 10, 0.04, gate=FAST, descending=True)

# W1: short the 3 weakest sectors in the crash regime
SECT = V2["SECT"]; SR = SECT.pct_change()
weak = SECT.pct_change(63).rank(axis=1) <= 3                                   # weakest 3 at today's close
def cs_unit(gate):
    pos = weak.shift(1).astype(float).where(gate.reindex(DATES).fillna(False), 0.0) / 3   # decided yesterday
    on = (pos.sum(axis=1) > 0).astype(float)
    return (-(pos * SR.sub(RF, axis=0)).sum(axis=1) - pos.diff().abs().sum(axis=1).fillna(0) * 0.0002
            - on * FUT_DRAG).fillna(0), on
CS_CRASH, CS_ON_CRASH = cs_unit(CRASH); CS_FAST, CS_ON_FAST = cs_unit(FAST)
print("C sectors alone (crash regime):", perf(CS_CRASH + RF))

# W8: Fed-meeting drift (calendar known in advance)
FOMC_ON = RAW.days_to_fomc.reindex(DATES).isin([0, 1]).astype(float)
FOMC_UNIT = FOMC_ON * (SPY_RET - RF) - FOMC_ON.diff().abs().fillna(0) * 0.0001 - FOMC_ON * FUT_DRAG
print("Fed-meeting drift alone:", perf(FOMC_UNIT + RF), f"(on {FOMC_ON.loc['2000':].mean():.1%} of days)")

# W9 / W10: Fed balance-sheet regime (weekly, public ~1 day later → 7 calendar days to be safe)
walcl = AD.fred("WALCL")
qe_g = AD._on(DATES, walcl.pct_change(26), 7, calendar=True).fillna(0)
QE_ON = (qe_g > 0.05)
print(f"QE regime (balance sheet +5% in 26 weeks) on {QE_ON.loc['2000':].mean():.1%} of days")
FM = g["FEAT_MACRO"]
# HMM input: monetary base 6-month growth (FRED BOGMBASE, monthly since 1959, public ~6 weeks later → 50 days).
# (WALCL starts only in Dec 2002, so it is constant in the early training years and cannot be standardized.)
mb = AD.fred("BOGMBASE")
qe_hmm = AD._on(DATES, mb.pct_change(6), 50, calendar=True)
FEAT_QE = FM.join(qe_hmm.rename("qe").reindex(FM.index)).dropna()
HP_QE = g["hmm_probs"](6, FEAT_QE)
print(f"HMM with QE feature done ({time.time() - T0:.0f}s)")

# W4–W7: new System A trade sets (fund_v6_signals.py)
S6 = pd.concat([pd.DataFrame(pd.read_pickle(f), columns=["sys", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])
                for f in sorted(glob.glob(f"{g['CACHE']}/v6sig_*.pkl"))], ignore_index=True)
attach, cap = V2["attach"], g["capped_sleeve"]
SA_base = g["SA"][["sys", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path", "vol_d", "hurst"]]
for k in ("A calm5", "A calm10"):
    A_VER[k] = cap(pd.concat([SA_base, attach(S6[S6.sys == k])], ignore_index=True))
for k in ("A d025", "A d075"):
    A_VER[k] = cap(attach(S6[S6.sys == k]))
f6 = S6[S6.filled]
print("new trade sets:", f6.groupby("sys").ret.agg(["count", "mean"]).assign(win=f6.groupby("sys").ret.apply(lambda x: (x > 0).mean())).round(4).to_dict("index"))
print("fill rates:", S6.groupby("sys").filled.mean().round(3).to_dict(), f"(base 0.5×ATR: {g['SA'].filled.mean():.3f})")

BOUNDS["CS"] = (0.0, 1.5, 0.0); BOUNDS["FOMC"] = (0.0, 1.0, 0.5)

# %% Account (v5 chosen settings: tail-adjusted Kelly + tilts) with the new options
def run6(a_key="sector cap", c_series=None, cs=None, fomc=False, hp=None, tilts_off=None, return_parts=False):
    X, a_occ, a_lag, b_exp = make_X(a_key, BASE["m"]); X = X.copy()
    if c_series is not None:
        X["C"] = c_series
    cs_on = 0.0
    if cs is not None:
        X["CS"], cs_on = cs
    if fomc:
        X["FOMC"] = FOMC_UNIT
    W = kelly5(X, hp or HPS[(BASE["n"], BASE["feat"])], BASE["c"], False, True)
    for s in ["A", "B", "C", "M", "TOM", "AI"]:
        sc, _ = AE.system_score(Z, VER, s)
        t_ = AE.tilt(sc).reindex(DATES).fillna(1.0).shift(1).fillna(1.0)
        if tilts_off is not None:
            t_ = t_.where(~tilts_off.shift(1).fillna(False).astype(bool), 1.0)
        W[s] = W[s] * t_
    m_eq = M_VER[BASE["m"]][1]
    gross = W.A * a_lag + W.B * b_exp + 0.5 * W.H * a_lag + W["T"] + W.TOM * TOM_ON + W.AI * ai_lag
    beta = 1.2 * W.A * a_lag + 1.1 * W.B * b_exp - W.H * a_lag + W.TOM * TOM_ON + 0.8 * W.AI * ai_lag + W.M * m_eq
    if "CS" in W:
        gross = gross + W.CS * cs_on; beta = beta - W.CS * cs_on
    if "FOMC" in W:
        gross = gross + W.FOMC * FOMC_ON; beta = beta + W.FOMC * FOMC_ON
    beta = beta.clip(lower=0)
    scale = (BASE["gcap"] / gross.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    scale = np.minimum(scale, (BASE["bcap"] / beta.replace(0, np.nan)).clip(upper=1.0).fillna(1.0))
    W2 = W.mul(scale, axis=0)
    cash_used = W2.A * a_occ + W2.AI * ai_occ
    ret = RF + (W2 * X).sum(axis=1) - (cash_used - 1).clip(lower=0) * CASH_SPREAD
    worst = -0.20 * (beta * scale).loc["2000":].max()
    return (ret, W2, worst, X) if return_parts else (ret, worst)

VERS = {"W0 base (v5 chosen)": dict(),
        "W1 C sectors (crash regime)": dict(cs=(CS_CRASH, CS_ON_CRASH)),
        "W2 C fast trigger": dict(c_series=C_FAST[0]),
        "W3 C sectors + fast trigger": dict(c_series=C_FAST[0], cs=(CS_FAST, CS_ON_FAST)),
        "W4 A calm 5": dict(a_key="A calm5"),
        "W5 A calm 10": dict(a_key="A calm10"),
        "W6 limit 0.25 ATR": dict(a_key="A d025"),
        "W7 limit 0.75 ATR": dict(a_key="A d075"),
        "W8 Fed-meeting drift": dict(fomc=True),
        "W9 QE regime in the HMM": dict(hp=HP_QE),
        "W10 tilts off in QE": dict(tilts_off=QE_ON)}
RES = {k: run6(**v) for k, v in VERS.items()}
print(f"versions done ({time.time() - T0:.0f}s); v5 chosen reproduced: ALL {perf(RES['W0 base (v5 chosen)'][0])['CAGR']}%")

def tab(res):
    rows = {}
    for k, (r, wd) in res.items():
        for lab, (a, b) in {"design 2000-12": ("2000-01-01", "2012-12-31"), "check 2013-now": ("2013-01-01", "2100"),
                            "ALL": ("2000-01-01", "2100")}.items():
            rows[(k, lab)] = {**perf(r, a, b), "worst_1987_day": round(wd * 100, 1)}
    return pd.DataFrame(rows).T

T1 = tab(RES); print("\n=== Each fix on its own ==="); print(T1)
b_s = T1.loc[("W0 base (v5 chosen)", "design 2000-12"), "Sharpe"]
picked = [k for k in VERS if not k.startswith("W0") and T1.loc[(k, "design 2000-12"), "Sharpe"] > b_s]
print(f"\nbeat the base on design Sharpe: {picked or 'none'}")

def merge(keys):
    cfg = {}
    for k in keys:
        v = VERS[k]
        if "cs" in v:                                    # W3 wins over W1 if both
            cfg["cs"] = v["cs"] if ("cs" not in cfg or k.startswith("W3")) else cfg["cs"]
        for kk in ("c_series", "fomc", "hp", "tilts_off"):
            if kk in v:
                cfg[kk] = v[kk]
        if "a_key" in v:
            cfg.setdefault("a_keys", []).append(v["a_key"])
    a_keys = cfg.pop("a_keys", [])
    if a_keys:                                           # one A version: best design Sharpe among the A fixes chosen
        best_a = max(a_keys, key=lambda a: T1.loc[([k for k in VERS if VERS[k].get("a_key") == a][0], "design 2000-12"), "Sharpe"])
        cfg["a_key"] = best_a
    return cfg

COMB = {}
if picked:
    COMB["W11 winners combined"] = run6(**merge(picked))
COMB["W12 everything"] = run6(**merge([k for k in VERS if not k.startswith("W0")]))
T2 = tab(COMB); print("\n=== Combinations ==="); print(T2)

# %% Frozen selection
ALLT = pd.concat([T1, T2]); allres = {**RES, **COMB}
ok = [k for k in allres if not k.startswith("W0")
      and ALLT.loc[(k, "design 2000-12"), "MaxDD"] >= -25 and ALLT.loc[(k, "design 2000-12"), "vol"] <= 25
      and ALLT.loc[(k, "design 2000-12"), "worst_1987_day"] >= -35 - 1e-6
      and ALLT.loc[(k, "design 2000-12"), "Sharpe"] >= b_s]
best = max(ok, key=lambda k: ALLT.loc[(k, "design 2000-12"), "CAGR"]) if ok else "W0 base (v5 chosen)"
print(f"\npass the frozen rule: {ok or 'none'}\n→ CHOSEN: {best}")
cfg = VERS[best] if best in VERS else merge(picked if best.startswith("W11") else [k for k in VERS if not k.startswith("W0")])
print("chosen settings:", {k: (v if not isinstance(v, (pd.Series, tuple, dict)) else "…") for k, v in cfg.items()})
r, W, wd, Xb = run6(**cfg, return_parts=True)
r0 = RES["W0 base (v5 chosen)"][0]
yr = pd.DataFrame({"chosen": r, "base": r0, "SPY": SPY_RET}).loc["2000":]
print("\nYearly returns %:"); print(((1 + yr).groupby(yr.index.year).prod() - 1).mul(100).round(1).T)
blocks = [("2000", "2004"), ("2005", "2009"), ("2010", "2014"), ("2015", "2019"), ("2020", "2100")]
print(pd.DataFrame({f"{a}-{b[:4] if b != '2100' else 'now'}": perf(r, f"{a}-01-01", f"{b}-12-31") for a, b in blocks}).T)
print("\nAverage weights by year:"); print(W.loc["2000":].groupby(W.loc["2000":].index.year).mean().round(2).T)
rng = np.random.default_rng(0); yrs = sorted(set(r.loc["2000":].index.year)); wins = 0
for _ in range(1000):
    pick = rng.choice(yrs, len(yrs))
    a_ = pd.concat([r.loc[str(y)] - RF.loc[str(y)] for y in pick]); b_ = pd.concat([SPY_RET.loc[str(y)] - RF.loc[str(y)] for y in pick])
    wins += (a_.mean() / a_.std()) > (b_.mean() / b_.std())
print(f"bootstrap (12-month blocks): Sharpe beats SPY in {wins / 10:.0f}% of 1000 resamples")

# %% Deflated Sharpe
N_TRIALS = 5559 + len(VERS) - 1 + len(COMB)
ex = (r - RF).loc["2000":]
sr = ex.mean() / ex.std(); Tn = len(ex); sk = ex.skew(); ku = ex.kurt() + 3
sr_var = (1 - sk * sr + (ku - 1) / 4 * sr ** 2) / (Tn - 1)
gm = 0.5772156649; nd = NormalDist()
sr0 = sqrt(sr_var) * ((1 - gm) * nd.inv_cdf(1 - 1 / N_TRIALS) + gm * nd.inv_cdf(1 - 1 / (N_TRIALS * np.e)))
print(f"\nDeflated Sharpe: annual Sharpe {sr * np.sqrt(252):.2f}, luck hurdle after {N_TRIALS} trials "
      f"{sr0 * np.sqrt(252):.2f} → probability the edge is real {nd.cdf((sr - sr0) / sqrt(sr_var)):.1%}")
print(f"today's weights: {W.iloc[-1].round(2).to_dict()}")
print(f"total run time {time.time() - T0:.0f}s")
