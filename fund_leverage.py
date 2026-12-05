# %% [markdown]
# # Smarter leverage with risk controls (on top of fund v2 final, System B = 50/50 SPY+QQQ)
# Chosen on DESIGN 2000–2012: highest return among versions whose design worst drop is no worse than −25%
# and whose design Sharpe is at least the unlevered base. Reported on CHECK 2013–now. Borrowing: T-bill + 1.5%.
# Leverage tools:
#  * calm-only: lever up only when the account's own 60-day volatility is low (never below 1×)
#  * Markov-gated: 1.5× only when chain 1 says P(up in 4 weeks) > 70% and chain 2 says P(high vol) < 20%;
#    0.8× when risk-off (P(up) < 40% or P(high vol) > 50%)
#  * drawdown brake: leverage × 0.75 when the account is >10% below its peak, × 0.5 when >20% below
#  * B-only: lever only System B (target 18% vol, cap 2×), keep System A at 1×

# %%
import numpy as np, pandas as pd, io, contextlib, yfinance as yf
src = open("fund_v2.py").read().split("# %% Final account + robustness again")[0]
src = src.replace("sb = (target / (b_unit.rolling(60).std() * np.sqrt(252))).clip(0.25, 1.0)",
                  "sb = (target / (b_unit.rolling(60).std() * np.sqrt(252))).clip(0.25, B_CAP)")
src = src.replace("    return risky + (1 - gross).clip(lower=0) * RF",
                  "    return risky + (1 - gross).clip(lower=0) * RF - (gross - 1).clip(lower=0) * (RF + 0.015 / 252)")
G = {"B_CAP": 1.0}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src, G)
acc, perf, RF, SPY_RET, DATES = G["account"], G["perf"], G["RF"], G["SPY_RET"], G["DATES"]
A1, C1, B_gate, B_cost, P_UP, P_HIVOL = G["A1"], G["C1"], G["B_gate"], G["B_cost"], G["P_UP"], G["P_HIVOL"]
CFG = dict(markov=G["best_m"], tactical=G["tac"], **G["vts"][G["best_v"]])
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    qqq = yf.download("QQQ", start="1998-01-01", auto_adjust=True, progress=False)["Close"].squeeze()
Q_RET = qqq.reindex(DATES).pct_change().fillna(SPY_RET)
B5050 = 0.5 * SPY_RET + 0.5 * Q_RET
pd.set_option("display.width", 230)
BORROW = RF + 0.015 / 252

def base(b_target=0.12, b_cap=1.0):
    G["B_CAP"] = b_cap
    return acc(A1, B5050, B_gate, C1[0], **{**CFG, "target": b_target}) - B_cost

def apply_lev(r, L):
    L = L.reindex(DATES).fillna(1.0)
    return L * r - (L - 1).clip(lower=0) * BORROW + (1 - L).clip(lower=0) * RF

def with_brake(r, L, d1=-0.10, d2=-0.20):
    """drawdown brake computed day by day on the levered account (uses yesterday's drawdown)"""
    Lv = L.reindex(DATES).fillna(1.0).values; rv = r.values; bv = BORROW.values; fv = RF.values
    eq, peak, out = 1.0, 1.0, np.zeros(len(rv))
    for t in range(len(rv)):
        dd = eq / peak - 1
        l = Lv[t] * (1.0 if dd > d1 else 0.75 if dd > d2 else 0.5)
        out[t] = l * rv[t] - max(l - 1, 0) * bv[t] + max(1 - l, 0) * fv[t]
        eq *= 1 + out[t]; peak = max(peak, eq)
    return pd.Series(out, index=DATES)

r0 = base()
vol = r0.rolling(60).std().shift(1) * np.sqrt(252)
calm_bull = ((P_UP > 0.7) & (P_HIVOL < 0.2)).astype(float)
risk_off = ((P_UP < 0.4) | (P_HIVOL > 0.5)).astype(float)
L_markov = pd.Series(1.0, index=DATES) + 0.5 * calm_bull - 0.2 * risk_off * (1 - calm_bull)
L_calm15 = (0.14 / vol).clip(1.0, 1.5).fillna(1.0)
L_calm175 = (0.14 / vol).clip(1.0, 1.75).fillna(1.0)
one = pd.Series(1.0, index=DATES)

V = {
    "no leverage (base)": r0,
    "fixed 1.2x": apply_lev(r0, one * 1.2),
    "fixed 1.4x": apply_lev(r0, one * 1.4),
    "fixed 1.4x + DD brake": with_brake(r0, one * 1.4),
    "calm-only up to 1.5x": apply_lev(r0, L_calm15),
    "calm-only up to 1.75x + DD brake": with_brake(r0, L_calm175),
    "Markov-gated 1.5x / 0.8x": apply_lev(r0, L_markov),
    "Markov-gated + DD brake": with_brake(r0, L_markov),
    "Markov x calm (cap 1.75) + DD brake": with_brake(r0, (L_markov * L_calm175).clip(0.8, 1.75)),
    "B-only lever (18% target, cap 2x)": base(0.18, 2.0),
    "B-only lever + Markov-gated + DD brake": with_brake(base(0.18, 2.0), L_markov),
}
rows = {}
for k, r in V.items():
    for lab, (a, b) in {"design 2000-12": ("2000-01-01", "2012-12-31"), "check 2013-now": ("2013-01-01", "2100"),
                        "ALL": ("2000-01-01", "2100")}.items():
        rows[(k, lab)] = perf(r, a, b)
    lv = None
T = pd.DataFrame(rows).T
print(T)
b_sh = T.loc[("no leverage (base)", "design 2000-12"), "Sharpe"]
ok = [k for k in V if T.loc[(k, "design 2000-12"), "MaxDD"] >= -25 and T.loc[(k, "design 2000-12"), "Sharpe"] >= b_sh]
best = max(ok, key=lambda k: T.loc[(k, "design 2000-12"), "CAGR"])
print(f"\nchosen on design (max return with design drop ≥ −25% and Sharpe ≥ base): {best}")
yr = lambda s: ((1 + s.loc["2000":]).groupby(s.loc["2000":].index.year).prod() - 1) * 100
print(pd.DataFrame({"chosen": yr(V[best]), "base": yr(r0), "fixed 1.4x": yr(V["fixed 1.4x"]), "SPY": yr(SPY_RET)}).round(1).T)
print(f"\nchosen: €10,000 → €{10000 * (1 + V[best].loc['2000':]).prod():,.0f}  |  base: €{10000 * (1 + r0.loc['2000':]).prod():,.0f}"
      f"  |  SPY: €{10000 * (1 + SPY_RET.loc['2000':]).prod():,.0f}")
