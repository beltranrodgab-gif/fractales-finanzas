"""Phase 3b of regimes discovery (TRIALS row 107, amendment K): sub-patterns inside each confirmed condition,
split again and again while the pieces stay REAL. No fixed number: the six tests decide.

  python -m regimes.discovery.nested US

Parent: from the unit's phase-3 results (out/regimes_p3_<unit>_conditions.csv), the FULL-input (method, K) whose
states ALL pass T1–T6 with the largest K; ties → highest mean number of methods finding its states, then D3, D2, D1,
D4. If none passes with FULL inputs, the same with NOMATRIX; if none at all, there is no confirmed parent and nothing
is split (reported).
Split of one parent state p (FULL inputs, methods D1–D4 exactly as in discover.py, D1 on level features + matrix
components):
  rows = days whose hindsight parent is p (2000–2019). K = 2, 3, … up to 20; the search stops after 2 K in a row
  where no method passes. Every (method, K) is a counted trial.
  T1 ≥ 3 of 4 methods share the sub-pattern (mutual ≥ 50% of days, same K, same parent)
  T2 matched in ≥ 70% of 10 perturbations (parent rows of 2000–09 only, of 2010–19 only, 8 block bootstraps of 250 rows)
  T3 ≥ 8 episodes and T4 average ≥ 10 trading days, counted on the calendar (runs ≥ 5 days, gaps < 5 days merged)
  T5 its next-20-day outcomes differ from its nearest sibling's (live readings, block bootstrap, 95%)
  T6 recognisable live: on ≥ 70% of its days (2005–2019) the LIVE parent is p AND the LIVE sub-reading is it.
     Live sub-reading: refit each January on parent rows of earlier years, read past-only on the days whose live
     parent is p.
  Level count = largest K at which ≥ 3 methods pass; its children = the states of the passing (method, K) chosen by the
  parent rule. Every confirmed child is split again with the same rules (no depth limit) until a split confirms
  nothing. States that fail are reported as CANDIDATES with their profile, never used for strategies.
Outputs: out/regimes_p3b_<unit>_tree.csv (confirmed tree), _trials.csv (every split trial), _candidates.csv.
"""
import os, sys, math
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from joblib import Parallel, delayed
from regimes.discovery.discover import (Prep, Model, episodes, mutual_match, block_boot_idx, load_unit,
                                        corr_matrices, METHODS, START, END, log, EARLY_END, HALVES, LIVE_YEARS, TAG)
from sklearn.decomposition import PCA

KMAX = 20
PREF = {"D3": 0, "D2": 1, "D1": 2, "D4": 3}


def d1_input(unit, F):
    """Level features + 10 PCA components of the log-Euclidean matrix vectors (fitted on 2000–2004), as discover.py."""
    P = pd.read_pickle("data_cache/regimes/panel_v2.pkl"); U = pd.read_pickle("data_cache/regimes/usable_v2.pkl").reindex_like(P)
    if unit == "US":
        cols = [c for c in P.columns if c.startswith("industry:")] + ["asset:spy", "asset:iwm", "asset:vustx",
                "asset:vfitx", "asset:vfisx", "asset:vwesx", "asset:vwehx", "asset:gld", "asset:efa", "asset:eem"]
    else:
        cols = [c for c in P.columns if c.startswith(f"world:{unit}:sector:")] + [f"world:{unit}:index"]
    cols = [c for c in cols if U[c].loc[START:END].mean() >= 0.95]
    M = corr_matrices(P, U, cols).loc[START:END]
    base = F.drop(columns=[c for c in F.columns if c.startswith("m")])
    pm = PCA(n_components=10, random_state=0).fit(M.loc[:EARLY_END])
    Mv = pd.DataFrame(pm.transform(M), index=M.index)
    Mv = Mv / Mv.loc[:EARLY_END].std() * base.loc[:EARLY_END].std().mean()
    return base.join(Mv, how="inner")


def episodes_cal(mask_full):
    """Episodes on the full calendar for a boolean array over all days."""
    return episodes(mask_full.astype(int), 1)


def fit_read(method, K, X, rows, starts):
    p = Prep(X, rows); Z = p(X); m = Model(method, K, starts).fit(Z[rows]); return p, Z, m


def split_trial(method, K, XD, years, rows, live_parent, outcomes, seed=0):
    """rows: boolean (hindsight parent == p). live_parent: boolean (live parent == p), False where no live reading."""
    out = dict(method=method, K=K); X = XD[method]
    try:
        p, Z, m = fit_read(method, K, X, rows, 10)
        H = np.full(len(X), -1); H[rows] = m.hindsight(Z[rows])
    except Exception as e:
        out["error"] = str(e)[:80]; return out, None, None, None
    used = [k for k in np.unique(H[rows])]
    # perturbations
    pert = []
    for lo, hi in HALVES:
        r2 = rows & (years >= lo) & (years <= hi)
        try:
            p2 = Prep(X, r2); Z2 = p2(X); m2 = Model(method, K, 3).fit(Z2[r2]); pert.append(m2.hindsight(Z2[rows]))
        except Exception:
            pert.append(None)
    rng = np.random.default_rng(seed); idx = np.flatnonzero(rows)
    for _ in range(8):
        ix = idx[block_boot_idx(len(idx), min(250, max(20, len(idx) // 4)), rng)]
        try:
            bm = np.zeros(len(X), bool); bm[ix] = True
            p2 = Prep(X[ix], np.ones(len(ix), bool)); Z2 = p2(X); m2 = Model(method, K, 3).fit(Z2[ix])
            pert.append(m2.hindsight(Z2[rows]))
        except Exception:
            pert.append(None)
    Hr = H[rows]; stab = {k: 0 for k in used}
    for P_ in pert:
        if P_ is None:
            continue
        mm = mutual_match(Hr, P_)
        for k in used:
            stab[k] += mm.get(k, False)
    # live sub-readings
    live = np.full(len(X), -1)
    for Y in LIVE_YEARS:
        fit = rows & (years < Y); day = live_parent & (years == Y)
        if fit.sum() < 250 or not day.any():
            continue
        try:
            p2 = Prep(X, fit); Z2 = p2(X); m2 = Model(method, K, 3).fit(Z2[fit])
            seq = live_parent & (years <= Y)          # past-only sequence of days read as this parent
            L = m2.live(Z2[seq]); Ly = L[(years[seq] == Y)]
            C = np.zeros((K, K))
            for a, b in zip(m2.hindsight(Z2[fit]), H[fit]):
                if b >= 0:
                    C[a, b] += 1
            rr, cc = linear_sum_assignment(-C); mp = dict(zip(rr, cc))
            live[day] = [mp.get(x, -1) for x in Ly]
        except Exception:
            continue
    have_live = (years >= LIVE_YEARS[0])
    cent = {k: Z[rows][Hr == k].mean(0) for k in used}
    res = []
    for k in used:
        ep = episodes_cal(H == k)
        sib = [j for j in used if j != k]
        nb = min(sib, key=lambda j: np.linalg.norm(cent[k] - cent[j])) if sib else None
        dk = (H == k) & have_live
        agree = float((live[dk] == k).mean()) if dk.any() else np.nan
        dist = False; diffs = {}
        if nb is not None:
            A, B = live == k, live == nb
            for oc in outcomes.columns:
                y = outcomes[oc].to_numpy(); ok = ~np.isnan(y)
                if (A & ok).sum() < 40 or (B & ok).sum() < 40:
                    continue
                d0 = y[A & ok].mean() - y[B & ok].mean(); bs = []; rng2 = np.random.default_rng(1)
                for _ in range(500):
                    ix = block_boot_idx(len(y), 20, rng2); a_, b_ = A[ix] & ok[ix], B[ix] & ok[ix]
                    if a_.sum() and b_.sum():
                        bs.append(y[ix][a_].mean() - y[ix][b_].mean())
                lo, hi = np.percentile(bs, [2.5, 97.5]); diffs[oc] = round(float(d0), 4)
                dist |= bool(lo > 0 or hi < 0)
        res.append(dict(method=method, K=K, cond=int(k), days=int((H == k).sum()), episodes=len(ep),
                        avg_len=round(float(np.mean([b - a for a, b in ep])), 1) if ep else 0.0,
                        stable_share=round(stab[k] / 10, 2), distinct=dist,
                        live_agree=round(agree, 3) if agree == agree else None, **{f"diff_{o}": v for o, v in diffs.items()}))
    return out, res, H, live


def score_level(res, labels, rows):
    c = pd.DataFrame(res); found = []
    for _, r in c.iterrows():
        mine = labels[(r.method, r.K)][rows]; A = mine == r.cond; n = 1
        for m2 in METHODS:
            if m2 == r.method or (m2, r.K) not in labels:
                continue
            O = labels[(m2, r.K)][rows]
            n += any((A & (O == j)).sum() >= 0.5 * max(A.sum(), 1) and (A & (O == j)).sum() >= 0.5 * (O == j).sum()
                     for j in np.unique(O))
        found.append(n)
    c["methods_finding"] = found
    c["T1"] = c.methods_finding >= 3; c["T2"] = c.stable_share >= 0.7; c["T3"] = c.episodes >= 8
    c["T4"] = c.avg_len >= 10; c["T5"] = c.distinct.astype(bool); c["T6"] = c.live_agree.fillna(0) >= 0.7
    c["passes"] = c[["T1", "T2", "T3", "T4", "T5", "T6"]].all(1)
    return c


def choose(c):
    """(method, K) whose states all pass, largest K; ties → most methods finding, then method preference."""
    ok = [(m, K) for (m, K), g in c.groupby(["method", "K"]) if len(g) == K and g.passes.all()]
    if not ok:
        return None
    Kmax = max(K for _, K in ok)
    cand = [(m, K) for m, K in ok if K == Kmax]
    return sorted(cand, key=lambda mk: (-c[(c.method == mk[0]) & (c.K == mk[1])].methods_finding.mean(), PREF[mk[0]]))[0]


def split(path, XD, years, rows, live_parent, outcomes, all_trials, all_conds, tree, jobs=4):
    log(f"split {path}: {rows.sum()} days")
    labels, lives, res_all, misses, K = {}, {}, [], 0, 1
    while K < KMAX and misses < 2:
        K += 1
        if rows.sum() < K * 8 * 10:                 # cannot hold K patterns of ≥ 8 episodes × ≥ 10 days
            break
        out = Parallel(n_jobs=jobs)(delayed(split_trial)(m, K, XD, years, rows, live_parent, outcomes) for m in METHODS)
        for m, (o, res, H, lv) in zip(METHODS, out):
            o["path"] = path; all_trials.append(o)
            if res:
                labels[(m, K)] = H; lives[(m, K)] = lv; res_all += [dict(r, path=path) for r in res]
        c = score_level(res_all, labels, rows)
        passK = [m for m in METHODS if len(c[(c.method == m) & (c.K == K)]) == K and c[(c.method == m) & (c.K == K)].passes.all()]
        log(f"  {path} K={K}: methods passing all tests: {passK or 'none'}")
        misses = 0 if passK else misses + 1
    if not res_all:
        return
    c = score_level(res_all, labels, rows); all_conds.append(c)
    cons = [K for K in sorted(c.K.unique()) if sum(len(c[(c.method == m) & (c.K == K)]) == K and
                                                c[(c.method == m) & (c.K == K)].passes.all() for m in METHODS) >= 3]
    if not cons:
        log(f"  {path}: no confirmed split → leaf"); return
    sub = c[c.K == max(cons)]; m, K = choose(sub)
    H, LV = labels[(m, K)], lives[(m, K)]
    log(f"  {path}: CONFIRMED {K} sub-patterns ({m})")
    for k in range(K):
        child = f"{path}.{k}"; crow = c[(c.method == m) & (c.K == K) & (c.cond == k)].iloc[0].to_dict()
        tree.append(dict(path=child, method=m, K=K, **{x: crow[x] for x in ("days", "episodes", "avg_len", "stable_share",
                                                                           "methods_finding", "live_agree")}))
        # the child's live parent: the LIVE sub-reading of this split is k (on days whose live parent was this path)
        split(child, XD, years, H == k, live_parent & (LV == k), outcomes, all_trials, all_conds, tree, jobs)


def main():
    unit = sys.argv[1] if len(sys.argv) > 1 else "US"; tag = unit.replace(" ", "_") + TAG
    C = pd.read_csv(f"out/regimes_p3_{tag}_conditions.csv")
    labels = pd.read_pickle(f"data_cache/regimes/p3_labels_{tag}.pkl")
    parent = None
    for iset in ("FULL", "NOMATRIX"):
        ch = choose(C[C.inputs == iset])
        if ch:
            parent = (ch[0], iset, ch[1]); break
    os.makedirs("out", exist_ok=True)
    if parent is None:
        log("no confirmed parent level: nothing to split"); return
    log(f"parent level: {parent}")
    F = load_unit(unit, "data_cache/regimes/fingerprint.pkl")
    D1 = d1_input(unit, F)                              # same D1 input as discover.py (level + matrix components)
    ix = F.index.intersection(D1.index).intersection(labels[parent].dropna().index)
    F, D1 = F.loc[ix], D1.loc[ix]; H0 = labels[parent].loc[ix].astype(int).to_numpy()
    XD = {m: (D1 if m == "D1" else F).to_numpy() for m in METHODS}
    X = XD[parent[0]]; years = F.index.year.to_numpy()
    # parent live readings, recomputed exactly as in discover.trial (refit each January, Hungarian mapping)
    method, iset, K0 = parent
    live0 = np.full(len(X), -1)
    for Y in LIVE_YEARS:
        fit = years < Y; day = years == Y
        p, Z, m = fit_read(method, K0, X, fit, 3)
        L = m.live(Z[years <= Y])[-day.sum():]
        Cm = np.zeros((K0, K0))
        for a, b in zip(m.hindsight(Z[fit]), H0[fit]):
            Cm[a, b] += 1
        rr, cc = linear_sum_assignment(-Cm); mp = dict(zip(rr, cc)); live0[day] = [mp.get(x, -1) for x in L]
    P = pd.read_pickle("data_cache/regimes/panel_v2.pkl")
    px = (P["asset:spy"].combine_first(P["asset:vfinx"]) if unit == "US" else P[f"world:{unit}:index"]).loc[:END]
    px = px.where(px > 0).ffill(limit=5); r1 = np.log(px).diff()
    nxt = pd.DataFrame(index=px.index)
    nxt["ret20"] = np.log(px.shift(-20) / px)
    nxt["vol20"] = r1[::-1].rolling(20).std()[::-1].shift(-1) * math.sqrt(252)
    nxt["dd20"] = px[::-1].rolling(20).min()[::-1].shift(-1) / px - 1
    nxt.loc[nxt.index > pd.Timestamp(END) - pd.tseries.offsets.BDay(21)] = np.nan
    nxt = nxt.reindex(F.index)
    trials, conds, tree = [], [], []
    for k in range(K0):
        crow = C[(C.method == method) & (C.inputs == iset) & (C.K == K0) & (C.cond == k)].iloc[0].to_dict()
        tree.append(dict(path=str(k), method=method, K=K0, **{x: crow[x] for x in ("days", "episodes", "avg_len",
                                                                                 "stable_share", "methods_finding", "live_agree")}))
        split(str(k), XD, years, H0 == k, live0 == k, nxt, trials, conds, tree)
    pd.DataFrame(tree).to_csv(f"out/regimes_p3b_{tag}_tree.csv", index=False)
    pd.DataFrame(trials).to_csv(f"out/regimes_p3b_{tag}_trials.csv", index=False)
    allc = pd.concat(conds) if conds else pd.DataFrame()
    allc.to_csv(f"out/regimes_p3b_{tag}_candidates.csv", index=False)
    log(f"done: {len(trials)} split trials; confirmed tree:"); print(pd.DataFrame(tree).to_string(index=False))


if __name__ == "__main__":
    main()
