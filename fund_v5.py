# %% [markdown]
# # Fund v5 — event awareness + fractal layer inside the engine
# Rules fixed before running (2026-12-05). Base: the version chosen by `fund_v4_search.py`
# (6 states + macro features, Kelly 0.25, A with sector cap, 12-month trend, gross cap 1.5, crash cap 1.75).
#
# New inputs (see `awareness_data.py`, `fractal_layer.py`, `awareness_engine.py`): VIX, VIX term structure,
# VVIX, SKEW, credit spread, yield curve, NFCI, St. Louis stress index, jobless claims, policy uncertainty,
# geopolitical risk, Fed meeting calendar; Mandelbrot MSM volatility, P(top-volatility regime),
# market tail index, multifractal width; per-stock tail index and Hurst (short / long windows).
#
# Pre-registered versions (all with the base account settings):
#  F0  base (v4 chosen)
#  F1  + stress-aware Kelly: weights per HMM state × stress level (calm / high / extreme), the stress
#        level forecast by its own Markov chain
#  F2  + fractal Kelly: Kelly fraction cut where a system's left tail is fat (c·clip(α/3, 0.5, 1))
#  F3  + soft awareness tilts (±20% max per system, only readings that passed the design tests)
#  F4  + protection mode (extreme AND likely: crash cap 1.0, full hedge, half of B)
#  F5  + A fractal filter per signal (only if the trade-level test passes on design)
#  F6  + protection mode with System C starting early (half size) + C fractal target filter (if it passes)
#  F7  + stress & MSM in the HMM features
#  F8  F0 + every add-on whose design Sharpe beat F0;  F9  everything
# Selection: the v4 risk rule (design drop ≥ −25%, vol ≤ 25%, 1987-style day ≥ −35%) and design
# Sharpe ≥ F0; highest design return wins. Check 2013–now reported only.

# %%
import numpy as np, pandas as pd, io, contextlib, time
from math import sqrt
from statistics import NormalDist
import awareness_data as AD, fractal_layer as FL, awareness_engine as AE
T0 = time.time()
V4 = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v4_search.py").read().split("rows = []")[0], V4)
g = V4["g"]
DATES, RF, SPY_RET, perf, with_brake = V4["DATES"], V4["RF"], V4["SPY_RET"], V4["perf"], V4["with_brake"]
A_VER, M_VER, XC, HPS, make_X = V4["A_VER"], V4["M_VER"], V4["XC"], V4["HPS"], V4["make_X"]
BOUNDS, hmm_probs = g["BOUNDS"], g["hmm_probs"]
TOM_ON, ai_occ, ai_lag, CASH_SPREAD = V4["TOM_ON"], V4["ai_occ"], V4["ai_lag"], V4["CASH_SPREAD"]
E = g["E"]; V2 = g["V2"]
SPY = E["SPY"]; CRASH = E["CRASH"]
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
BASE = dict(n=6, feat="macro", c=0.25, a="sector cap", m="12m", gcap=1.5, bcap=1.75)
print(f"v4 engine loaded ({time.time() - T0:.0f}s)")

# %% Awareness inputs
RAW = AD.build(DATES)
spy_lr = np.log(SPY).diff().dropna()
FR = FL.market_layer(spy_lr).reindex(DATES)
Z, COMP, LEVELS, P_EXT, PROT, AGREE = AE.build(RAW, FR, SPY)
print(f"awareness built ({time.time() - T0:.0f}s); protection mode on {PROT.loc['2000':].mean():.1%} of days")
on = PROT.loc["2000":]; starts = on[(on == 1) & (on.shift(1) == 0)].index
print("protection episodes start:", [d.date().isoformat() for d in starts])

# %% Pattern or coincidence: every reading × every system (design 2000–12, confirmed 2013–now)
X0, a_occ0, a_lag0, b_exp0 = XC[(BASE["a"], BASE["m"])]
TARGETS = {s: X0[s] for s in ["A", "B", "C", "M", "TOM", "AI"]}
TARGETS["SPY"] = SPY_RET - RF
VER = AE.verdicts(Z.loc["2000":], TARGETS)
print("\n=== Pattern or coincidence? (effect = next-20-day return on the 10% most stressed days minus the rest) ===")
show = VER.copy()
show["design_effect"] = (show.design_effect * 100).round(2); show["check_effect"] = (show.check_effect * 100).round(2)
print(show[["target", "reading", "group", "design_effect", "design_p", "check_effect", "n_high", "verdict"]]
      .sort_values(["target", "design_p"]).to_string(index=False))
print("\nsummary:", VER.verdict.value_counts().to_dict())

# %% Per-signal fractal readings for System A and C trades (stock tail index, short and long Hurst)
CLOSE = V2["CLOSE"]; RETM = CLOSE.pct_change().values; LOGP = np.log(CLOSE).values
def per_signal(sig):
    r = DATES.get_indexer(sig.signal, method="ffill"); c = CLOSE.columns.get_indexer(sig.ticker)
    sig = sig.copy()
    sig["tail"] = FL.tail_at(RETM, r, c)
    sig["h_short"] = FL.vr_hurst_at(LOGP, r, c, 60, 5)
    sig["h_long"] = FL.vr_hurst_at(LOGP, r, c, 250, 20)
    return sig
SA = per_signal(g["SA"]); SC = per_signal(V2["SC"])
print(f"per-signal fractal readings done ({time.time() - T0:.0f}s)")

def trade_test(sig, feat, n=1000, seed=0):
    d = sig[sig.filled & (sig.signal < "2013-01-01") & sig[feat].notna()]
    if len(d) < 300:
        return dict(feature=feat, n=len(d), p=np.nan)
    v, ret, yr = d[feat].values, d.ret.values, d.signal.dt.year.values
    lo_t, hi_t = np.quantile(v, [0.1, 0.9])
    def worst(vv):
        return min(ret[vv <= lo_t].mean(), ret[vv >= hi_t].mean()) - ret.mean()
    obs = worst(v); rng = np.random.default_rng(seed); null = []
    for _ in range(n):
        vv = v.copy()
        for y in np.unique(yr):
            m = yr == y; vv[m] = rng.permutation(vv[m])
        null.append(worst(vv))
    p = (np.array(null) <= obs).mean()
    side = "low" if ret[v <= lo_t].mean() < ret[v >= hi_t].mean() else "high"
    chk = sig[sig.filled & (sig.signal >= "2013-01-01") & sig[feat].notna()]
    cut = lo_t if side == "low" else hi_t
    drop = (chk[feat] <= cut) if side == "low" else (chk[feat] >= cut)
    return dict(feature=feat, n=len(d), worst_decile=side, cut=cut, design_effect_pct=obs * 100, p=p,
                check_dropped_avg_pct=chk.ret[drop].mean() * 100, check_kept_avg_pct=chk.ret[~drop].mean() * 100)

TT = pd.DataFrame([{"system": "A", **trade_test(SA, f)} for f in ("tail", "h_short", "h_long")] +
                  [{"system": "C", **trade_test(SC, f)} for f in ("tail", "h_short", "h_long")])
TT["fdr_pass"] = AE.bh_fdr(TT.p.values)
print("\n=== Per-trade fractal tests (drop the worse 10% of signals?) ==="); print(TT.round(3).to_string(index=False))

def apply_filter(sig, sysname):
    keep = pd.Series(True, index=sig.index)
    for r in TT[(TT.system == sysname) & TT.fdr_pass].itertuples():
        v = sig[r.feature]
        keep &= ~((v <= r.cut) if r.worst_decile == "low" else (v >= r.cut)).fillna(False)
    return sig[keep], int((~keep).sum())

SA_f, nA = apply_filter(SA, "A"); SC_f, nC = apply_filter(SC, "C")
A_VER["fractal A"] = g["capped_sleeve"](SA_f)
print(f"A fractal filter removes {nA} signals; C fractal filter removes {nC}")

# %% System C early start (protection mode, half size) — built from the C signal list
c_early_gate = (PROT.shift(0) > 0) & ~CRASH
C_EARLY = g["sleeve"](SC_f if nC else SC, 10, 0.02, gate=c_early_gate, descending=True)
C_TARGET = g["sleeve"](SC_f, 10, 0.04, gate=CRASH, descending=True) if nC else g["C1"]

# %% Stress- and fractal-aware Kelly
LV3 = LEVELS.reindex(DATES).map(lambda x: np.nan if pd.isna(x) else (0 if x <= 1 else int(x) - 1))  # calm/high/extreme

KELLY_STORE = {}     # per-state weights, for export: (sleeves, c, stress, tail_adj, year) → state × sleeve table
def kelly5(X, hp, c, stress=False, tail_adj=False):
    sl = list(X.columns); n = hp[2000][0].shape[1]
    LO = np.array([BOUNDS[s][0] for s in sl]); HI = np.array([BOUNDS[s][1] for s in sl])
    DEF = np.array([BOUNDS[s][2] for s in sl])
    W = pd.DataFrame(np.nan, index=DATES, columns=sl)
    for year, (PR, A) in hp.items():
        past = PR[(PR.index < f"{year}-01-01") & (PR.index >= "1999-07-01")]
        x = X.reindex(past.index).fillna(0).values; w = past.values
        lv = LV3.reindex(past.index).values
        mu_all = x.mean(0); cov_all = np.cov(x.T)
        def solve(wt, mu_ref, cov_ref):
            ws = wt.sum()
            mu_k = (wt[:, None] * x).sum(0) / ws; d = x - mu_k; cov_k = (wt[:, None] * d).T @ d / ws
            mu_s = 0.5 * mu_k + 0.5 * mu_ref; cov_s = 0.5 * cov_k + 0.5 * cov_ref
            cov_s = 0.5 * cov_s + 0.5 * np.diag(np.diag(cov_s)) + np.eye(len(sl)) * 1e-12   # guard: all-zero sleeve
            f = np.ones(len(sl))
            if tail_adj:
                hi_w = wt > np.quantile(wt, 0.5)
                f = np.array([np.clip(FL.hill_tail(x[hi_w, j], 0.10) / 3, 0.5, 1.0)
                              if np.isfinite(FL.hill_tail(x[hi_w, j], 0.10)) else 1.0 for j in range(len(sl))])
            return np.clip(c * f * np.linalg.solve(cov_s, mu_s), LO, HI), mu_k, cov_k
        Wk = np.tile(DEF, (n, 1)).astype(float); Wkb = np.tile(DEF, (n, 3, 1)).astype(float)
        for k in range(n):
            if w[:, k].sum() >= 60:
                Wk[k], mu_k, cov_k = solve(w[:, k], mu_all, cov_all)
                Wkb[k] = Wk[k]
                if stress:
                    for b in range(3):
                        wt = w[:, k] * (lv == b)
                        if wt.sum() >= 60:
                            Wkb[k, b] = solve(wt, 0.5 * mu_k + 0.5 * mu_all, 0.5 * cov_k + 0.5 * cov_all)[0]
        KELLY_STORE[(tuple(sl), c, stress, tail_adj, year)] = pd.DataFrame(Wk, columns=sl)
        cur = PR[PR.index >= f"{year}-01-01"]
        sp = cur.values @ A                                            # tomorrow's state probabilities
        if not stress:
            W.loc[cur.index] = sp @ Wk
        else:
            lvp = LV3.reindex(past.index).dropna().astype(int).values
            C = np.ones((3, 3)); np.add.at(C, (lvp[:-1], lvp[1:]), 1); P3 = C / C.sum(1, keepdims=True)
            lc = LV3.reindex(cur.index).fillna(0).astype(int).values
            q = P3[lc]                                                  # tomorrow's stress-level probabilities
            W.loc[cur.index] = np.einsum("tk,tb,kbs->ts", sp, q, Wkb)
    return W.shift(1).fillna(pd.Series(DEF, index=sl))

# %% Account with awareness (tilts, protection) — same caps/financing as v4, yesterday's occupancy
def run5(a_key="sector cap", hp=None, stress=False, tail_adj=False, tilts=False, protect=False, c_early=False,
         c_key="base", return_parts=False):
    X, a_occ, a_lag, b_exp = make_X(a_key, BASE["m"])
    X = X.copy()
    if c_key == "target":
        X["C"] = C_TARGET[0]
    if c_early:
        X["C"] = X["C"] + C_EARLY[0]
    W = kelly5(X, hp or HPS[(BASE["n"], BASE["feat"])], BASE["c"], stress, tail_adj)
    if tilts:
        for s in ["A", "B", "C", "M", "TOM", "AI"]:
            sc, used = AE.system_score(Z, VER, s)
            W[s] = W[s] * AE.tilt(sc).reindex(DATES).fillna(1.0).shift(1).fillna(1.0)
    bcap = pd.Series(BASE["bcap"], index=DATES)
    if protect:
        pr = PROT.reindex(DATES).fillna(0).shift(1).fillna(0) > 0          # decided at yesterday's close
        W.loc[pr, "H"] = BOUNDS["H"][1]; W.loc[pr, "B"] = W.loc[pr, "B"] * 0.5
        bcap[pr] = 1.0
    m_eq = M_VER[BASE["m"]][1]
    gross = W.A * a_lag + W.B * b_exp + 0.5 * W.H * a_lag + W["T"] + W.TOM * TOM_ON + W.AI * ai_lag
    beta = (1.2 * W.A * a_lag + 1.1 * W.B * b_exp - W.H * a_lag + W.TOM * TOM_ON + 0.8 * W.AI * ai_lag
            + W.M * m_eq).clip(lower=0)
    scale = (BASE["gcap"] / gross.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    scale = np.minimum(scale, (bcap / beta.replace(0, np.nan)).clip(upper=1.0).fillna(1.0))
    W2 = W.mul(scale, axis=0)
    cash_used = W2.A * a_occ + W2.AI * ai_occ
    ret = RF + (W2 * X).sum(axis=1) - (cash_used - 1).clip(lower=0) * CASH_SPREAD
    worst = -0.20 * (beta * scale).loc["2000":].max()
    return (ret, W2, worst, X) if return_parts else (ret, worst)

# HMM with stress + MSM features
FM = g["FEAT_MACRO"]
FEAT_S = FM.join(pd.DataFrame({"msm": np.log(FR.msm_vol), "stress": COMP}).reindex(FM.index))
FEAT_S["msm"] = FEAT_S.msm.fillna(np.log(FM.v20))          # before MSM exists (1999): realized volatility
FEAT_S["stress"] = FEAT_S.stress.fillna(0.0)                # before stress z exists: neutral
HP_S = hmm_probs(6, FEAT_S)
print(f"HMM with stress features done ({time.time() - T0:.0f}s)")

VERS = {"F0 base (v4 chosen)": dict(),
        "F1 + stress-aware Kelly": dict(stress=True),
        "F2 + fractal (tail) Kelly": dict(tail_adj=True),
        "F3 + soft awareness tilts": dict(tilts=True),
        "F4 + protection mode": dict(protect=True),
        "F5 + A fractal filter": dict(a_key="fractal A") if nA else None,
        "F6 + protection + C early start + C fractal targets": dict(protect=True, c_early=True,
                                                                    c_key="target" if nC else "base"),
        "F7 + stress & MSM in the HMM": dict(hp=HP_S)}
VERS = {k: v for k, v in VERS.items() if v is not None}
RES = {k: run5(**v) for k, v in VERS.items()}

def tab(res):
    rows = {}
    for k, (r, wd) in res.items():
        for lab, (a, b) in {"design 2000-12": ("2000-01-01", "2012-12-31"), "check 2013-now": ("2013-01-01", "2100"),
                            "ALL": ("2000-01-01", "2100")}.items():
            rows[(k, lab)] = {**perf(r, a, b), "worst_1987_day": round(wd * 100, 1)}
    return pd.DataFrame(rows).T

T1 = tab(RES); print("\n=== Each awareness piece on its own ==="); print(T1)
f0s = T1.loc[("F0 base (v4 chosen)", "design 2000-12"), "Sharpe"]
picked = [k for k in VERS if not k.startswith("F0") and T1.loc[(k, "design 2000-12"), "Sharpe"] > f0s]
print(f"\nbeat F0 on design Sharpe: {picked or 'none'}")

def merge(keys):
    cfg = {}
    for k in keys:
        for kk, vv in VERS[k].items():
            cfg[kk] = vv if kk not in ("protect", "c_early", "stress", "tail_adj", "tilts") else (cfg.get(kk, False) or vv)
    return cfg
COMB = {}
if picked:
    COMB["F8 picked add-ons"] = run5(**merge(picked))
COMB["F9 everything"] = run5(**merge([k for k in VERS if not k.startswith("F0")]))
T2 = tab(COMB); print("\n=== Combinations ==="); print(T2)

# %% Frozen selection
ALLT = pd.concat([T1, T2]); allres = {**RES, **COMB}
ok = [k for k in allres if not k.startswith("F0")
      and ALLT.loc[(k, "design 2000-12"), "MaxDD"] >= -25 and ALLT.loc[(k, "design 2000-12"), "vol"] <= 25
      and ALLT.loc[(k, "design 2000-12"), "worst_1987_day"] >= -35 - 1e-6
      and ALLT.loc[(k, "design 2000-12"), "Sharpe"] >= f0s]
best = max(ok, key=lambda k: ALLT.loc[(k, "design 2000-12"), "CAGR"]) if ok else "F0 base (v4 chosen)"
print(f"\npass the frozen rule: {ok or 'none'}\n→ CHOSEN: {best}")
cfg = VERS.get(best) if best in VERS else merge(picked if best.startswith("F8") else [k for k in VERS if not k.startswith("F0")])
r, W, wd, Xb = run5(**cfg, return_parts=True)
r0 = RES["F0 base (v4 chosen)"][0]
yr = pd.DataFrame({"chosen": r, "F0 base": r0, "SPY": SPY_RET}).loc["2000":]
print("\nYearly returns %:"); print(((1 + yr).groupby(yr.index.year).prod() - 1).mul(100).round(1).T)
blocks = [("2000", "2004"), ("2005", "2009"), ("2010", "2014"), ("2015", "2019"), ("2020", "2100")]
print(pd.DataFrame({f"{a}-{b[:4] if b != '2100' else 'now'}": perf(r, f"{a}-01-01", f"{b}-12-31") for a, b in blocks}).T)

# %% Crisis check: how the awareness behaved in known shocks
EVENTS = {"9/11 (2001-09)": ("2001-09-01", "2001-10-31"), "Lehman (2008-09/10)": ("2008-09-01", "2008-11-30"),
          "Flash crash (2010-05)": ("2010-05-01", "2010-06-30"), "US downgrade (2011-08)": ("2011-07-15", "2011-09-30"),
          "China deval (2015-08)": ("2015-08-01", "2015-09-30"), "Volmageddon (2018-02)": ("2018-01-25", "2018-03-15"),
          "Q4 2018": ("2018-10-01", "2018-12-31"), "COVID (2020-02/03)": ("2020-02-15", "2020-04-15"),
          "2022 bear": ("2022-01-01", "2022-10-31"), "Banks (2023-03)": ("2023-03-01", "2023-04-15")}
rows = []
for name, (a, b) in EVENTS.items():
    m = (DATES >= a) & (DATES <= b)
    rows.append(dict(event=name, max_stress_z=round(COMP[m].max(), 2), max_P_extreme=round(P_EXT[m].max(), 2),
                     protection_days=int(PROT[m].sum()), first_protect=(PROT[m][PROT[m] > 0].index.min().date()
                                                                       if PROT[m].sum() else "-"),
                     chosen_pct=round(((1 + r[m]).prod() - 1) * 100, 1), F0_pct=round(((1 + r0[m]).prod() - 1) * 100, 1),
                     SPY_pct=round(((1 + SPY_RET[m]).prod() - 1) * 100, 1)))
print("\n=== Known shocks ==="); print(pd.DataFrame(rows).to_string(index=False))

# %% Distribution of each system per HMM state × stress level (fractal view)
PRb = pd.concat([HPS[(6, "macro")][y][0][lambda d: d.index.year == y] for y in HPS[(6, "macro")]])
DT = AE.distribution_table(Xb.loc["2000":], PRb, LEVELS)
piv = DT.pivot_table(index=["state", "stress"], columns="system", values="mean_pct_yr").round(1)
print("\n=== Average return %/yr of each system by market state × stress level ==="); print(piv.to_string())
pivt = DT.pivot_table(index=["state", "stress"], columns="system", values="tail_alpha").round(2)
print("\n=== Left-tail index α (lower = fatter crash tail) ==="); print(pivt.to_string())

# %% Deflated Sharpe (trial count: 5,431 before + this file's tests)
N_TRIALS = 5431 + len(VERS) + len(COMB) + len(VER) + len(TT)
ex = (r - RF).loc["2000":]
sr = ex.mean() / ex.std(); Tn = len(ex); sk = ex.skew(); ku = ex.kurt() + 3
sr_var = (1 - sk * sr + (ku - 1) / 4 * sr ** 2) / (Tn - 1)
gm = 0.5772156649; nd = NormalDist()
sr0 = sqrt(sr_var) * ((1 - gm) * nd.inv_cdf(1 - 1 / N_TRIALS) + gm * nd.inv_cdf(1 - 1 / (N_TRIALS * np.e)))
print(f"\nDeflated Sharpe: annual Sharpe {sr * np.sqrt(252):.2f}, luck hurdle after {N_TRIALS} trials "
      f"{sr0 * np.sqrt(252):.2f} → probability the edge is real {nd.cdf((sr - sr0) / sqrt(sr_var)):.1%}")

# %% Today's awareness report
t = DATES[-1]
print(f"\n=== Awareness today ({t.date()}) ===")
print(f"composite stress z {COMP.iloc[-1]:+.2f} · level {['low', 'normal', 'high', 'extreme'][int(LEVELS.iloc[-1])]}"
      f" · P(extreme within 20 days) {P_EXT.iloc[-1]:.0%} · groups agreeing {int(AGREE.iloc[-1])}/5"
      f" · protection {'ON' if PROT.iloc[-1] else 'off'}")
print("readings (z):", Z.iloc[-1].round(2).to_dict())
for s in ["A", "B", "C", "M", "TOM", "AI"]:
    sc, used = AE.system_score(Z, VER, s)
    print(f"  {s:3s} tilt {AE.tilt(sc).iloc[-1]:.2f}  (readings used: {used or 'none passed'})")
print(f"next Fed decision in {int(RAW.days_to_fomc.iloc[-1])} trading days")
print(f"today's weights: {W.iloc[-1].round(2).to_dict()}")
print(f"\ntotal run time {time.time() - T0:.0f}s")
