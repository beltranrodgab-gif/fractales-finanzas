# %% [markdown]
# # Adaptive (state-conditional Kelly) leverage and number of HMM states
# Rules fixed before running. HMM on SPY 5-day return + 20-day volatility, refit every January on past data only,
# forward-filtered (no lookahead), states sorted calm → wild. Number of states: 2, 3, 4, 5.
# Leverage rules (never below 1×, so System A is never cut; borrowing at T-bill + 1.5%):
#   simple:   L = 1 + 0.5 × P(calmest state)                                  (cap 1.5)
#   kelly25:  per state k, learn the account's mean μ_k and variance σ²_k of excess returns from PAST data
#             (weighted by filtered probabilities); tomorrow's mix p·A gives μ and σ²; L = clip(0.25 × μ/σ², 1, 2)
#   kelly50:  same with half Kelly
# Selection: as fund_leverage.py (design 2000–12: drop ≥ −25%, Sharpe ≥ base, more return; highest return wins).

# %%
import numpy as np, pandas as pd, io, contextlib, warnings
from scipy.stats import multivariate_normal
from hmmlearn.hmm import GaussianHMM
warnings.filterwarnings("ignore")
src = open("fund_markov2.py").read().split("# --- HMM forward filter")[0]
G = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src, G)
perf, RF, DATES, SPY, r0, apply_lev, with_brake = (G[k] for k in ["perf", "RF", "DATES", "SPY", "r0", "apply_lev", "with_brake"])
pd.set_option("display.width", 230)

lr = np.log(SPY).diff()
F = pd.DataFrame({"r5": lr.rolling(5).sum(), "v20": lr.rolling(20).std() * np.sqrt(252)}).dropna()
EX = (r0 - RF).reindex(F.index)                                   # unlevered account excess return

def hmm_levers(n_states):
    P = pd.DataFrame(np.nan, index=DATES, columns=range(n_states))   # filtered probs (known at close)
    mu_next = pd.Series(np.nan, index=DATES); var_next = pd.Series(np.nan, index=DATES)
    for year in range(2000, DATES[-1].year + 1):
        train = F[F.index < f"{year}-01-01"]
        if len(train) < 500:
            continue
        mu, sd = train.mean(), train.std()
        Zall = ((F[F.index <= f"{year}-12-31"] - mu) / sd)
        m = GaussianHMM(n_states, covariance_type="full", n_iter=300, random_state=0).fit(((train - mu) / sd).values)
        order = np.argsort(m.means_[:, 1])
        Bl = np.column_stack([multivariate_normal(m.means_[k], m.covars_[k], allow_singular=True).logpdf(Zall.values) for k in order])
        A = m.transmat_[np.ix_(order, order)]
        alpha = m.startprob_[order]; probs = np.zeros((len(Zall), n_states))
        for t in range(len(Zall)):
            a = (alpha @ A) * np.exp(Bl[t] - Bl[t].max()); alpha = a / a.sum(); probs[t] = alpha
        pr = pd.DataFrame(probs, index=Zall.index)
        # state-conditional stats of the account from PAST data only (before this year)
        past = pr[pr.index < f"{year}-01-01"]; ex = EX.reindex(past.index).fillna(0).values
        w = past.values; ws = w.sum(0) + 1e-9
        mu_k = (w * ex[:, None]).sum(0) / ws
        var_k = (w * (ex[:, None] - mu_k) ** 2).sum(0) / ws
        cur = pr[pr.index >= f"{year}-01-01"]
        nxt = cur.values @ A                                          # tomorrow's state mix
        P.loc[cur.index] = cur.values
        mu_next.loc[cur.index] = nxt @ mu_k
        var_next.loc[cur.index] = (nxt * (var_k + mu_k ** 2)).sum(1) - (nxt @ mu_k) ** 2
    P = P.shift(1); mu_next = mu_next.shift(1); var_next = var_next.shift(1)
    kelly = (mu_next / var_next).fillna(0)
    return {"simple": (1 + 0.5 * P[0].fillna(0)).clip(1.0, 1.5),
            "kelly25": (0.25 * kelly).clip(1.0, 2.0), "kelly50": (0.5 * kelly).clip(1.0, 2.0)}

V, LEV = {"no leverage (base)": r0}, {}
for n in (2, 3, 4, 5):
    for rule, L in hmm_levers(n).items():
        name = f"{n} states, {rule}"
        V[name] = apply_lev(r0, L); LEV[name] = L

rows = {}
for k, r in V.items():
    for lab, (a, b) in {"design 2000-12": ("2000-01-01", "2012-12-31"), "check 2013-now": ("2013-01-01", "2100"),
                        "ALL": ("2000-01-01", "2100")}.items():
        rows[(k, lab)] = perf(r, a, b)
    if k in LEV:
        rows[(k, "ALL")]["avg_lev"] = round(LEV[k].loc["2000":].mean(), 2)
T = pd.DataFrame(rows).T
print(T.fillna(""))
base_d = T.loc[("no leverage (base)", "design 2000-12")]
ok = [k for k in LEV if T.loc[(k, "design 2000-12"), "MaxDD"] >= -25 and T.loc[(k, "design 2000-12"), "Sharpe"] >= base_d.Sharpe
      and T.loc[(k, "design 2000-12"), "CAGR"] > base_d.CAGR]
best = max(ok, key=lambda k: T.loc[(k, "design 2000-12"), "CAGR"]) if ok else None
print(f"\npass the frozen rule: {ok or 'none'}\nchosen: {best}")

print("\nDoes the number of states matter? (ALL 2000-now, return % / Sharpe)")
print(pd.DataFrame({rule: {n: f"{T.loc[(f'{n} states, {rule}', 'ALL'), 'CAGR']} / {T.loc[(f'{n} states, {rule}', 'ALL'), 'Sharpe']}"
                           for n in (2, 3, 4, 5)} for rule in ("simple", "kelly25", "kelly50")}))
if best:
    Vb = {"chosen": V[best], "chosen + DD brake": with_brake(r0, LEV[best])}
    print("\n", pd.DataFrame({k: perf(v) for k, v in Vb.items()}).T)
    print(f"leverage used by chosen: min {LEV[best].loc['2000':].min():.2f}, avg {LEV[best].loc['2000':].mean():.2f}, "
          f"max {LEV[best].loc['2000':].max():.2f}; days above 1.5x: {(LEV[best].loc['2000':] > 1.5).mean():.0%}")
print(f"versions in this file: {len(LEV) + (1 if best else 0)}")
