# %% [markdown]
# # Making Markov-gated leverage work — fixes for the three failure causes
# Failure causes of the first version: (1) slow states (SPY vs 200-day) + weekly steps → forecast ≈ current
# state, so it was late; (2) de-levering to 0.8× in risk-off also shrank System A, which earns most in fear;
# (3) hard thresholds. Fixes tested (rules fixed before running; same selection rule as fund_leverage.py):
#  V1 old chain, continuous, B only (System A never touched)
#  V2 FAST chain: daily states from SPY vs 50-day avg + VIX vs its 20-day avg, rolling 5-year transition
#     matrix, 1-week forecast; continuous; B only
#  V3 FAST chain on the whole account but never below 1× (A is never cut)
#  V4 HMM forward filter (3 states on SPY 5-day return + 20-day vol, refit every year on past data only,
#     filtered — no smoothing, no lookahead); whole account 1× + 0.5 × P(calm)
#  V5 HMM, B only
#  V6 rebound boost: 1.3× whole account when the fast chain is in "stress" but VIX has turned down
#     (below its 10-day average) — leverage into recoveries instead of after them
#  then the best of V1–V6 + drawdown brake

# %%
import numpy as np, pandas as pd, io, contextlib, warnings
from scipy.stats import multivariate_normal
from hmmlearn.hmm import GaussianHMM
warnings.filterwarnings("ignore")
src = open("fund_leverage.py").read().split("V = {")[0]
G = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src, G)
for k in ["acc", "perf", "RF", "SPY_RET", "DATES", "A1", "C1", "B_gate", "B_cost", "P_UP", "CFG", "B5050",
          "base", "apply_lev", "with_brake", "r0"]:
    globals()[k] = G[k]
SPY, VIX_Y = G["G"]["SPY"], G["G"]["VIX_Y"]
pd.set_option("display.width", 230)

def b_only(m):
    """lever/de-lever System B only: B weight × m (A untouched)"""
    return acc(A1, B5050, B_gate * m.reindex(DATES).fillna(1.0), C1[0], **CFG) - B_cost

# --- fast chain ---------------------------------------------------------------
vix_t = VIX_Y.shift(-1)                                         # today's VIX close
good = (SPY > SPY.rolling(50).mean()) & (vix_t < 1.1 * vix_t.rolling(20).mean())
stress = (SPY < SPY.rolling(50).mean()) & (vix_t > 1.1 * vix_t.rolling(20).mean())
S = pd.Series(np.where(good, 0, np.where(stress, 2, 1)), index=DATES)
s = S.values; n = len(s)
onehot = np.zeros((n, 9)); onehot[1:, s[:-1] * 3 + s[1:]] = 0
for t in range(1, n):
    onehot[t, s[t - 1] * 3 + s[t]] = 1
cum = onehot.cumsum(0); W = 1260
P_good = np.full(n, np.nan); P_bad = np.full(n, np.nan)
for t in range(260, n):
    c = cum[t] - (cum[t - W] if t >= W else 0)
    M = (c.reshape(3, 3) + 1); M = M / M.sum(1, keepdims=True)
    f = np.linalg.matrix_power(M, 5)[s[t]]
    P_good[t], P_bad[t] = f[0], f[2]
P_good = pd.Series(P_good, index=DATES).shift(1).fillna(0.33)
P_bad = pd.Series(P_bad, index=DATES).shift(1).fillna(0.33)

# --- HMM forward filter, refit yearly on past data only -------------------------
lr = np.log(SPY).diff()
F = pd.DataFrame({"r5": lr.rolling(5).sum(), "v20": lr.rolling(20).std() * np.sqrt(252)}).dropna()
P_calm = pd.Series(np.nan, index=DATES)
for year in range(2000, DATES[-1].year + 1):
    train = F[F.index < f"{year}-01-01"]
    if len(train) < 500:
        continue
    mu, sd = train.mean(), train.std()
    Z = ((F[F.index <= f"{year}-12-31"] - mu) / sd).values
    m = GaussianHMM(3, covariance_type="full", n_iter=200, random_state=0).fit(((train - mu) / sd).values)
    order = np.argsort(m.means_[:, 1])                         # sort by volatility: calm first
    B = np.column_stack([multivariate_normal(m.means_[k], m.covars_[k], allow_singular=True).logpdf(Z) for k in order])
    A = m.transmat_[np.ix_(order, order)]
    alpha = m.startprob_[order]; out = np.zeros(len(Z))
    for t in range(len(Z)):
        a = (alpha @ A) * np.exp(B[t] - B[t].max())
        alpha = a / a.sum(); out[t] = alpha[0]
    idx = F.index[F.index <= f"{year}-12-31"]
    sel = idx >= f"{year}-01-01"
    P_calm.loc[idx[sel]] = out[sel]
P_calm = P_calm.shift(1).fillna(0.33)

# --- variants -------------------------------------------------------------------
vix_down = (VIX_Y < VIX_Y.rolling(10).mean())
rebound = ((S.shift(1) == 2) & vix_down).astype(float)
V = {
    "no leverage (base)": r0,
    "old Markov 1.5x/0.8x (failed version)": G["V"]["Markov-gated 1.5x / 0.8x"] if "V" in G else None,
    "V1 old chain, continuous, B only": b_only((0.5 + P_UP).clip(0.5, 1.5)),
    "V2 fast chain, B only": b_only((1 + P_good - P_bad).clip(0.5, 1.5)),
    "V3 fast chain, account, never <1x": apply_lev(r0, (1 + 0.5 * (P_good - P_bad)).clip(1.0, 1.5)),
    "V4 HMM filter, account, never <1x": apply_lev(r0, 1 + 0.5 * P_calm),
    "V5 HMM filter, B only": b_only((0.5 + P_calm).clip(0.5, 1.5)),
    "V6 rebound boost 1.3x": apply_lev(r0, 1 + 0.3 * rebound),
}
V = {k: v for k, v in V.items() if v is not None}

def table(V):
    rows = {}
    for k, r in V.items():
        for lab, (a, b) in {"design 2000-12": ("2000-01-01", "2012-12-31"), "check 2013-now": ("2013-01-01", "2100"),
                            "ALL": ("2000-01-01", "2100")}.items():
            rows[(k, lab)] = perf(r, a, b)
    return pd.DataFrame(rows).T

T = table(V); print(T)
b_sh = T.loc[("no leverage (base)", "design 2000-12"), "Sharpe"]
lev_names = [k for k in V if k.startswith("V")]
best = max(lev_names, key=lambda k: T.loc[(k, "design 2000-12"), "Sharpe"])
print(f"\nbest Markov fix on design Sharpe: {best}")
ok = [k for k in lev_names if T.loc[(k, "design 2000-12"), "MaxDD"] >= -25 and T.loc[(k, "design 2000-12"), "Sharpe"] >= b_sh
      and T.loc[(k, "design 2000-12"), "CAGR"] > T.loc[("no leverage (base)", "design 2000-12"), "CAGR"]]
print("passes frozen rule (design drop ≥ −25%, Sharpe ≥ base, more return):", ok or "none")

# best fix + drawdown brake, and best fix stacked with 1.4x + brake
Lmap = {"V3 fast chain, account, never <1x": (1 + 0.5 * (P_good - P_bad)).clip(1.0, 1.5),
        "V4 HMM filter, account, never <1x": 1 + 0.5 * P_calm, "V6 rebound boost 1.3x": 1 + 0.3 * rebound}
V2_ = {"no leverage (base)": r0, "fixed 1.4x + DD brake": with_brake(r0, pd.Series(1.4, index=DATES))}
for k, L in Lmap.items():
    V2_[k + " + DD brake"] = with_brake(r0, L)
    V2_[k.split(",")[0] + " ×1.4 + DD brake"] = with_brake(r0, (1.4 * L / L.mean()).clip(1.0, 2.0))
T2 = table(V2_); print("\n=== with drawdown brake ==="); print(T2)
print(f"\nversions in this file: {len(V) - 2 + len(V2_) - 2}")
