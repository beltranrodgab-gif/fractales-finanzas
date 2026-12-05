# %% [markdown]
# # Regime-adaptive fund: N-state HMM decides sizing, risk, leverage and allocation for every system
# Rules fixed before running (2026-12-05).
# * HMM on 4 market features: SPY 5-day return, SPY 20-day volatility, log VIX, SPY distance from its
#   200-day average. Refit every January on past data only; forward-filtered daily (no lookahead).
# * Sleeves: A (dip buyer), B (50/50 SPY+QQQ trend, ±2% band), C (crash short bounces),
#   H (short SPY hedge of A, per 100% hedge), T (50% long Treasuries + 50% gold).
# * Per state k (learned each January from PAST data, weighted by filtered state probabilities):
#   mean μ_k and covariance Σ_k of sleeve excess returns, both shrunk 50% toward the all-state values;
#   weights w_k = c × Σ_k⁻¹ μ_k (fractional Kelly), clipped: A 0.5–1.5, B 0–1.5, C 0–1.5, H 0–0.6, T 0–0.3;
#   total gross ≤ 2.0×. States with < 60 effective days of history use the default (A1 B1 C1 H0.3 T0).
# * Daily weights = tomorrow's state mix (filtered probs × transition matrix) · state weights.
# * Grid: states {2, 3, 6} × Kelly fraction c {0.25, 0.5}. Selection as before: design 2000–12 drop ≥ −25%,
#   Sharpe ≥ unlevered base, more return; highest return wins. Then + drawdown brake.

# %%
import numpy as np, pandas as pd, io, contextlib, warnings
from scipy.stats import multivariate_normal
from hmmlearn.hmm import GaussianHMM
warnings.filterwarnings("ignore")
src = open("fund_leverage.py").read().split("V = {")[0]
L = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src, L)
V2 = L["G"]
perf, RF, DATES, SPY_RET, r0, with_brake = L["perf"], L["RF"], L["DATES"], L["SPY_RET"], L["r0"], L["with_brake"]
A1, C1, B_gate, B_cost, B5050 = L["A1"], L["C1"], L["B_gate"], L["B_cost"], L["B5050"]
SPY, VIX_Y, BOND_RET, GOLD_RET = V2["SPY"], V2["VIX_Y"], V2["BOND_RET"], V2["GOLD_RET"]
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
BORROW = RF + 0.015 / 252
SLEEVES = ["A", "B", "C", "H", "T"]
LO = np.array([0.5, 0.0, 0.0, 0.0, 0.0]); HI = np.array([1.5, 1.5, 1.5, 0.6, 0.3]); DEFAULT = np.array([1, 1, 1, 0.3, 0])

a_pnl, a_occ = A1[0], A1[1]
a_lag = a_occ.shift(1).fillna(0)
X = pd.DataFrame({"A": a_pnl - a_occ * RF,
                  "B": B_gate * (1 - a_lag).clip(lower=0) * (B5050 - RF) - B_cost,
                  "C": C1[0],
                  "H": -a_occ * (SPY_RET - RF),
                  "T": 0.5 * BOND_RET + 0.5 * GOLD_RET - RF}).fillna(0)

vix_t = VIX_Y.shift(-1).ffill()
lr = np.log(SPY).diff()
FEAT = pd.DataFrame({"r5": lr.rolling(5).sum(), "v20": lr.rolling(20).std() * np.sqrt(252),
                     "lvix": np.log(vix_t), "d200": SPY / SPY.rolling(200).mean() - 1}).dropna()

def run_states(n, c):
    W = pd.DataFrame(np.nan, index=DATES, columns=SLEEVES); playbook = None
    for year in range(2000, DATES[-1].year + 1):
        train = FEAT[FEAT.index < f"{year}-01-01"]
        mu_f, sd_f = train.mean(), train.std()
        Z = (FEAT[FEAT.index <= f"{year}-12-31"] - mu_f) / sd_f
        hmm = GaussianHMM(n, covariance_type="full", n_iter=300, random_state=0).fit(((train - mu_f) / sd_f).values)
        order = np.argsort(hmm.means_[:, 1])                     # calm → wild by volatility
        Bl = np.column_stack([multivariate_normal(hmm.means_[k], hmm.covars_[k], allow_singular=True).logpdf(Z.values) for k in order])
        A = hmm.transmat_[np.ix_(order, order)]
        alpha = hmm.startprob_[order]; pr = np.zeros((len(Z), n))
        for t in range(len(Z)):
            a = (alpha @ A) * np.exp(Bl[t] - Bl[t].max()); alpha = a / a.sum(); pr[t] = alpha
        PR = pd.DataFrame(pr, index=Z.index)
        past = PR[(PR.index < f"{year}-01-01") & (PR.index >= "1999-07-01")]
        x = X.reindex(past.index).fillna(0).values; w = past.values
        mu_all = x.mean(0); cov_all = np.cov(x.T)
        Wk = np.tile(DEFAULT, (n, 1)).astype(float); stats = []
        for k in range(n):
            ws = w[:, k].sum()
            if ws >= 60:
                mu_k = (w[:, k, None] * x).sum(0) / ws
                d = x - mu_k; cov_k = (w[:, k, None] * d).T @ d / ws
                mu_s = 0.5 * mu_k + 0.5 * mu_all
                cov_s = 0.5 * cov_k + 0.5 * cov_all
                cov_s = 0.5 * cov_s + 0.5 * np.diag(np.diag(cov_s))
                Wk[k] = np.clip(c * np.linalg.solve(cov_s, mu_s), LO, HI)
            stats.append(ws)
        cur = PR[PR.index >= f"{year}-01-01"]
        mix = cur.values @ A @ Wk                                     # tomorrow's expected state mix → weights
        W.loc[cur.index] = mix
        if year == DATES[-1].year:
            occ = past.values.mean(0)
            spy_k = [(w[:, k] * SPY_RET.reindex(past.index).values).sum() / max(w[:, k].sum(), 1e-9) * 252 * 100 for k in range(n)]
            vix_k = [(w[:, k] * vix_t.reindex(past.index).values).sum() / max(w[:, k].sum(), 1e-9) for k in range(n)]
            playbook = pd.DataFrame(Wk.round(2), columns=[f"w_{s}" for s in SLEEVES])
            playbook.insert(0, "share_of_days_%", (occ * 100).round(1))
            playbook.insert(1, "SPY_return_%/yr", np.round(spy_k, 1)); playbook.insert(2, "avg_VIX", np.round(vix_k, 1))
            playbook.index = [f"state {k} ({'calmest' if k == 0 else 'wildest' if k == n - 1 else 'mid'})" for k in range(n)]
    W = W.shift(1).fillna(pd.Series(DEFAULT, index=SLEEVES))
    gross = W.A * a_occ + W.B * B_gate * (1 - W.A * a_lag).clip(lower=0) + W["T"] + 0.5 * W.H * a_occ
    scale = (2.0 / gross).clip(upper=1.0)
    W = W.mul(scale, axis=0); gross = gross * scale
    ret = (W.A * a_pnl + W.B * B_gate * (1 - W.A * a_lag).clip(lower=0) * B5050 - W.B * B_cost + W.C * C1[0]
           - W.H * a_occ * SPY_RET + W["T"] * (0.5 * BOND_RET + 0.5 * GOLD_RET)
           + (1 - gross).clip(lower=0) * RF - (gross - 1).clip(lower=0) * BORROW)
    return ret, W, gross, playbook

res = {"no leverage (base)": (r0, None, None, None)}
for n in (2, 3, 6):
    for c in (0.25, 0.5):
        res[f"{n} states, Kelly {c}"] = run_states(n, c)

rows = {}
for k, (r, W, gross, pb) in res.items():
    for lab, (a, b) in {"design 2000-12": ("2000-01-01", "2012-12-31"), "check 2013-now": ("2013-01-01", "2100"),
                        "ALL": ("2000-01-01", "2100")}.items():
        rows[(k, lab)] = perf(r, a, b)
    if gross is not None:
        rows[(k, "ALL")]["avg_gross"] = round(gross.loc["2000":].mean(), 2)
T = pd.DataFrame(rows).T
print(T.fillna(""))
bd = T.loc[("no leverage (base)", "design 2000-12")]
cands = [k for k in res if k != "no leverage (base)"]
ok = [k for k in cands if T.loc[(k, "design 2000-12"), "MaxDD"] >= -25 and T.loc[(k, "design 2000-12"), "Sharpe"] >= bd.Sharpe
      and T.loc[(k, "design 2000-12"), "CAGR"] > bd.CAGR]
best = max(ok, key=lambda k: T.loc[(k, "design 2000-12"), "CAGR"]) if ok else max(cands, key=lambda k: T.loc[(k, "design 2000-12"), "Sharpe"])
print(f"\npass the frozen rule: {ok or 'none'}  →  shown in detail: {best}")

r, W, gross, pb = res[best]
print(f"\nPlaybook learned for {best} (estimated with data up to Dec {DATES[-1].year - 1}):"); print(pb)
nb = f"6 states, Kelly {best.split('Kelly ')[1]}"
if nb != best:
    print(f"\nPlaybook learned for {nb}:"); print(res[nb][3])
print("\nAverage weights by year (chosen):"); print(W.loc["2000":].groupby(W.loc["2000":].index.year).mean().round(2).T)
print("\n", pd.DataFrame({"chosen": perf(r), "chosen + DD brake": perf(with_brake(r, pd.Series(1.0, index=DATES))),
                          "2-state simple (previous pick, 1.0-1.5x)": {"CAGR": 14.7, "Sharpe": 0.77, "MaxDD": -33.8}}).T)
print(f"versions in this file: {len(cands) + 1}")
