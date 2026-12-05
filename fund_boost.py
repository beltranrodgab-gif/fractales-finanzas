# %% [markdown]
# # Return boosters on top of the fund v2 final account
# Chosen on DESIGN 2000–2012 (best Sharpe among versions with return above the base), reported on CHECK 2013–now.
# 1. System B volatility target allowed above 1.0× in calm markets (cap 1.25 / 1.5), borrowing at T-bill + 1.5%.
# 2. Whole-account leverage 1.2× / 1.4× (borrowing at T-bill + 1.5%).
# 3. System B holds QQQ or 50/50 SPY+QQQ instead of SPY (QQQ starts 1999-03).
# Also: costs ×1.5 on the chosen version (stricter fills / slippage check).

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
A1, C1, B_gate, B_cost = G["A1"], G["C1"], G["B_gate"], G["B_cost"]
CFG = dict(markov=G["best_m"], tactical=G["tac"], **G["vts"][G["best_v"]])
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    qqq = yf.download("QQQ", start="1998-01-01", auto_adjust=True, progress=False)["Close"].squeeze()
Q_RET = qqq.reindex(DATES).pct_change().fillna(SPY_RET)          # SPY before QQQ existed
pd.set_option("display.width", 230)

def run(b="SPY", b_cap=1.0, lev=1.0, cost_mult=1.0):
    G["B_CAP"] = b_cap
    unit = {"SPY": SPY_RET, "QQQ": Q_RET, "50/50": 0.5 * SPY_RET + 0.5 * Q_RET}[b]
    cfg = dict(CFG)
    if b_cap > 1.0:
        cfg["vt"] = "B"
    r = acc(A1, unit, B_gate, C1[0], **cfg) - B_cost
    if cost_mult != 1.0:                       # extra A/C trade costs ≈ (mult-1) × 0.2% per round trip
        a_t = A1[2]; extra = pd.Series(0.0, index=DATES)
        for _, t in a_t.iterrows():
            extra.loc[t.path[0][-1]] += (cost_mult - 1) * 0.002 * 0.05
        r = r - extra - (cost_mult - 1) * B_cost
    return lev * r - (lev - 1) * (RF + 0.015 / 252)

V = {"base (final v2)": {}, "B cap 1.25": dict(b_cap=1.25), "B cap 1.5": dict(b_cap=1.5),
     "account 1.2x": dict(lev=1.2), "account 1.4x": dict(lev=1.4),
     "B = QQQ": dict(b="QQQ"), "B = 50/50 SPY+QQQ": dict(b="50/50"),
     "B cap 1.5 + 50/50": dict(b_cap=1.5, b="50/50"), "B cap 1.5 + account 1.2x": dict(b_cap=1.5, lev=1.2),
     "B cap 1.5 + 50/50 + 1.2x": dict(b_cap=1.5, b="50/50", lev=1.2)}
R = {k: run(**kw) for k, kw in V.items()}
rows = {}
for k, r in R.items():
    for lab, (a, b) in {"design 2000-12": ("2000-01-01", "2012-12-31"), "check 2013-now": ("2013-01-01", "2100"),
                        "2013-19 calm bull": ("2013-01-01", "2019-12-31"), "ALL": ("2000-01-01", "2100")}.items():
        rows[(k, lab)] = perf(r, a, b)
T = pd.DataFrame(rows).T
print(T)
base_d = T.loc[("base (final v2)", "design 2000-12"), "CAGR"]
cands = [k for k in V if T.loc[(k, "design 2000-12"), "CAGR"] > base_d]
best = max(cands, key=lambda k: T.loc[(k, "design 2000-12"), "Sharpe"]) if cands else "base (final v2)"
print(f"\nchosen on design (higher return, best Sharpe): {best}")
print("\ncosts x1.5 on chosen:", perf(run(**V[best], cost_mult=1.5)))
yr = lambda s: ((1 + s.loc["2000":]).groupby(s.loc["2000":].index.year).prod() - 1) * 100
print(pd.DataFrame({"chosen": yr(R[best]), "base": yr(R["base (final v2)"]), "SPY": yr(SPY_RET)}).round(1).T)
