"""Awareness engine — turns event/stress data + fractal readings into AWARENESS for every system.

Principles (fixed before testing, 2026-12-05):
1. Awareness, not verdict. Normal stress readings can only TILT each system's weight by at most ±20%.
2. Protection only when the danger is EXTREME and LIKELY: composite stress z > 2, P(extreme) > 50%
   and at least 3 of 5 independent source groups agree. Then: crash cap 1.0, full hedge, half of B,
   System C may start early (half size). Leaves protection only after P(extreme) < 30% for 5 days.
3. Pattern or coincidence? A reading is only used for a system if, on the DESIGN years (2000–12):
   (a) shuffle test — circularly shifting the reading by random offsets ≥ 1 year (keeps its own
       rhythm, destroys any real link) gives an effect as large in < 5% of 1,000 shifts;
   (b) it survives the Benjamini-Hochberg false-discovery correction across ALL readings × systems
       tested (q = 10%);
   (c) at least 150 high-stress days behind it.
   The check years (2013–now) only CONFIRM (same sign) — never used to build the backtest version.
4. Markov chain on stress: 4 stress levels (low / normal / high / extreme by past-only quantiles
   50 / 85 / 97%); transition matrix re-estimated each January on past data; 20-day-ahead probability
   of REACHING "extreme" (first passage) is half of P(extreme). The other half: a walk-forward logistic model of
   "SPY falls > 10% from today within 20 days" on the composite stress (refit each January).
5. Impact scaling: tilt_s = 1 + 0.2·tanh(direction_s · a_s / 2), a_s = average z of the readings that
   passed for system s, direction from the design-period effect. Bounded, smooth, no on/off jumps.
6. Distribution awareness (fractal pairing): each system's return distribution per HMM state and stress
   level (mean, vol, skew, tail index α). Kelly sizing can be cut where α is low (fat left tail):
   c_eff = c · clip(α / 3, 0.5, 1).
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

# readings and their stress direction (+1: higher = more stress), grouped by independent source
READINGS = {
    "vix": (+1, "volatility"), "vix_term": (+1, "volatility"), "vvix": (+1, "volatility"),
    "msm_vol": (+1, "fractal"), "msm_p_hi": (+1, "fractal"), "tail_mkt": (-1, "fractal"), "mf_width": (+1, "fractal"),
    "credit": (+1, "credit"), "credit_chg": (+1, "credit"), "nfci": (+1, "credit"), "stlfsi": (+1, "credit"),
    "curve": (-1, "macro"), "claims_chg": (+1, "macro"), "skew": (+1, "volatility"),
    "epu": (+1, "news"), "gpr": (+1, "news"),
}
GROUPS = ["volatility", "fractal", "credit", "macro", "news"]

def zscore_past(x, min_obs=500):
    """z-score using only the past (expanding mean / std up to yesterday)."""
    m = x.expanding(min_obs).mean().shift(1); s = x.expanding(min_obs).std().shift(1)
    return (x - m) / s

def stress_z(raw):
    """Sign-aligned past-only z-scores (higher = more stress) for every reading present."""
    Z = pd.DataFrame(index=raw.index)
    for k, (sgn, _) in READINGS.items():
        if k in raw:
            Z[k] = sgn * zscore_past(raw[k].astype(float))
    return Z.clip(-5, 5)

def forward_sum(r, h=20):
    """Sum of the NEXT h daily returns (t+1 … t+h)."""
    return r[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)

def shuffle_test(z, fwd, mask, n=1000, top=0.10, seed=0):
    """Effect = mean fwd on top-decile stress days − mean on the rest (design mask only).
    p = share of circular shifts (≥ 252 days) with |effect| ≥ |observed|."""
    d = pd.DataFrame({"z": z, "f": fwd})[mask].dropna()
    if len(d) < 500:
        return np.nan, np.nan, 0
    zz, ff = d.z.values, d.f.values
    thr = np.quantile(zz, 1 - top)
    def eff(zv):
        hi = zv >= thr
        return ff[hi].mean() - ff[~hi].mean()
    obs = eff(zz); rng = np.random.default_rng(seed)
    shifts = rng.integers(252, len(zz) - 252, n)
    null = np.array([eff(np.roll(zz, s)) for s in shifts])
    return obs, (np.abs(null) >= abs(obs)).mean(), int((zz >= thr).sum())

def bh_fdr(p, q=0.10):
    p = np.asarray(p, float); ok = np.isfinite(p); out = np.zeros(len(p), bool)
    ps = np.sort(p[ok]); m = len(ps)
    if m == 0:
        return out
    below = ps <= q * np.arange(1, m + 1) / m
    cut = ps[below].max() if below.any() else -1
    out[ok] = p[ok] <= cut
    return out

def verdicts(Z, targets, design=("2000-01-01", "2012-12-31"), check=("2013-01-01", "2100-01-01"), n=1000):
    """Pattern-or-coincidence table for every reading × target (target = daily return series)."""
    dm = (Z.index >= design[0]) & (Z.index <= design[1]); cm = (Z.index >= check[0]) & (Z.index <= check[1])
    rows = []
    for t_name, r in targets.items():
        fwd = forward_sum(r.reindex(Z.index).fillna(0))
        for k in Z.columns:
            e, p, nhi = shuffle_test(Z[k], fwd, dm, n=n)
            ec, pc, _ = shuffle_test(Z[k], fwd, cm, n=200)
            rows.append(dict(reading=k, target=t_name, group=READINGS[k][1], design_effect=e, design_p=p,
                             n_high=nhi, check_effect=ec, check_p=pc))
    V = pd.DataFrame(rows)
    V["fdr_pass"] = bh_fdr(V.design_p.values)
    V["verdict"] = np.where(V.fdr_pass & (V.n_high >= 150),
                            np.where(np.sign(V.design_effect) == np.sign(V.check_effect), "PATTERN (confirmed)",
                                     "pattern (design only, not confirmed)"), "coincidence")
    return V

def system_score(Z, V, target):
    """Average z of readings that passed on design for this target, signed by the design effect
    (positive score = good for the system). Uses ONLY the design verdicts → no check-period info."""
    ok = V[(V.target == target) & V.fdr_pass & (V.n_high >= 150)]
    if ok.empty:
        return pd.Series(0.0, index=Z.index), []
    parts = [np.sign(row.design_effect) * Z[row.reading] for row in ok.itertuples()]
    return pd.concat(parts, axis=1).mean(axis=1).fillna(0), list(ok.reading)

def tilt(score, max_tilt=0.20):
    return 1 + max_tilt * np.tanh(score / 2)

def stress_levels(comp, start=500):
    """0 low / 1 normal / 2 high / 3 extreme from PAST-ONLY quantiles of the composite."""
    q50 = comp.expanding(start).quantile(0.50).shift(1); q85 = comp.expanding(start).quantile(0.85).shift(1)
    q97 = comp.expanding(start).quantile(0.97).shift(1)
    lv = pd.Series(np.select([comp < q50, comp < q85, comp < q97], [0, 1, 2], 3), index=comp.index)
    return lv.where(q97.notna())

def markov_extreme(levels, horizon=20):
    """P(stress REACHES the extreme level within the next `horizon` days) — first-passage probability
    (extreme made absorbing). Transition matrix re-fit each January on past data.
    (Fix 2026-12-05: the first version used the end-state probability, which converges to the long-run
    average ≈3% and so could never signal.)"""
    out = pd.Series(np.nan, index=levels.index); lv = levels.dropna().astype(int)
    for y in range(lv.index[0].year + 1, lv.index[-1].year + 1):
        past = lv[lv.index < f"{y}-01-01"]
        if len(past) < 250:
            continue
        C = np.ones((4, 4))
        np.add.at(C, (past.values[:-1], past.values[1:]), 1)
        P = C / C.sum(1, keepdims=True)
        P[3] = [0, 0, 0, 1]                      # make "extreme" absorbing → P(reach it within horizon)
        Ph = np.linalg.matrix_power(P, horizon)
        cur = lv[(lv.index >= f"{y}-01-01") & (lv.index <= f"{y}-12-31")]
        out[cur.index] = Ph[cur.values, 3]
    return out

def logistic_extreme(comp, spy, horizon=20, drop=0.10):
    """Walk-forward P(SPY falls more than 10% below today's close within 20 days | composite stress)."""
    fut_min = spy[::-1].rolling(horizon, min_periods=horizon).min()[::-1].shift(-1)
    y_ = (fut_min / spy - 1 < -drop).astype(float).where(fut_min.notna())
    X = pd.DataFrame({"c": comp, "c2": comp.clip(lower=0) ** 2})
    out = pd.Series(np.nan, index=comp.index)
    for yr in range(2000, comp.index[-1].year + 1):
        tr = (X.index < pd.Timestamp(f"{yr}-01-01") - pd.offsets.BDay(horizon)) & X.notna().all(1) & y_.notna()
        if tr.sum() < 500 or y_[tr].sum() < 10:
            continue
        m = LogisticRegression(C=1.0).fit(X[tr].values, y_[tr].values)
        cur = (X.index >= f"{yr}-01-01") & (X.index <= f"{yr}-12-31") & X.notna().all(1)
        out[cur] = m.predict_proba(X[cur].values)[:, 1]
    return out

def protection(comp, Z, p_ext, z_on=2.0, p_on=0.5, p_off=0.3, groups_needed=3, off_days=5):
    """Protection mode: extreme (z>2) AND likely (P>50%) AND ≥3 of 5 source groups above z 1.5.
    Exit when P < 30% for 5 days in a row (hysteresis, avoids flip-flopping)."""
    g = pd.DataFrame({grp: Z[[k for k in Z if READINGS[k][1] == grp]].mean(axis=1) for grp in GROUPS
                      if any(READINGS[k][1] == grp for k in Z)})
    agree = (g > 1.5).sum(axis=1)
    on_sig = (comp > z_on) & (p_ext > p_on) & (agree >= groups_needed)
    st, calm, out = False, 0, []
    for on, p in zip(on_sig.values, p_ext.fillna(0).values):
        if on:
            st, calm = True, 0
        elif st:
            calm = calm + 1 if p < p_off else 0
            if calm >= off_days:
                st = False
        out.append(st)
    return pd.Series(out, index=comp.index, dtype=float), agree

def build(raw, fractal, spy):
    """Everything the systems read each day. Returns (Z, composite, levels, P_extreme, protect, agree)."""
    allr = raw.join(fractal, how="left")
    Z = stress_z(allr)
    grp = pd.DataFrame({grp: Z[[k for k in Z if READINGS[k][1] == grp]].mean(axis=1) for grp in GROUPS})
    comp = grp.mean(axis=1)                                   # each independent source group counts once
    levels = stress_levels(comp)
    p_mk = markov_extreme(levels)
    p_lg = logistic_extreme(comp, spy)
    p_ext = pd.concat([p_mk, p_lg], axis=1).mean(axis=1)
    prot, agree = protection(comp, Z, p_ext)
    return Z, comp, levels, p_ext, prot, agree

def distribution_table(X, state_probs, levels):
    """Each system's daily return distribution per most-likely HMM state × stress level (fractal view)."""
    from fractal_layer import hill_tail
    st = state_probs.idxmax(axis=1).reindex(X.index)
    lv = levels.reindex(X.index)
    rows = []
    for s in sorted(st.dropna().unique()):
        for l in range(4):
            m = (st == s) & (lv == l)
            if m.sum() < 60:
                continue
            for col in X:
                x = X.loc[m, col].values
                rows.append(dict(state=int(s), stress=["low", "normal", "high", "extreme"][l], system=col,
                                 days=int(m.sum()), mean_pct_yr=x.mean() * 252 * 100, vol_pct=x.std() * np.sqrt(252) * 100,
                                 skew=pd.Series(x).skew(), tail_alpha=hill_tail(x, 0.10)))
    return pd.DataFrame(rows)
