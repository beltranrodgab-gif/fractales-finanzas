"""Phase 3 of regimes discovery (TRIALS row 107, amendment J): how many market conditions really exist?

  python -m regimes.discovery.discover US        # one catalogue; data ≤ 2019-12-31 only (2020 → now stays locked)

Four independent methods × K = 2…10 × 3 input sets (FULL, NOMATRIX, WAVELET) = 108 trials per catalogue.
  D1 matrix geometry: log-Euclidean (Riemannian) k-means on the cleaned 60-day correlation matrices + level block
  D2 jump model: k-means with a penalty λ = 5·D for every switch, solved by dynamic programming (persistent states)
  D3 Gaussian hidden Markov model: full covariance, best of 10 random starts (3 for refits/resamples)
  D4 change points (PELT, l2 cost, penalty 3·D·log T, minimum segment 10 days) → segments grouped by k-means
Inputs: the unit's fingerprint 2000–2019, features with ≥ 95% coverage, gaps ≤ 5 days carried, robust z-scores
(median / IQR from the fitting data only, clipped ±5), PCA fitted on the fitting data (90% of variance, ≤ 10
components, whitened). WAVELET = each z-scored feature causally denoised (trailing 64 days, db4 level 3, soft
universal threshold, last value kept).
Readings: HINDSIGHT = the full 2000–2019 fit (Viterbi / dynamic programming / nearest centroid / segments);
LIVE = refit every January Y = 2005…2019 on 2000…Y−1 only, then each day of Y read with past data only (forward
filter / forward dynamic programming / nearest centroid / nearest group of the trailing 20-day mean); live states
are mapped to hindsight states by maximum overlap on the refit's own fitting years.
Reality tests for every condition (TRIALS row 107; details fixed in amendment J):
  T1 found by ≥ 3 of 4 methods at the same K (mutual overlap: shared days ≥ 50% of each)
  T2 stable: matched (mutual overlap ≥ 50%) in ≥ 70% of 10 perturbations = fits on 2000–09 and 2010–19 alone +
     8 block-bootstrap resamples (250-day blocks) — each perturbed model reads the whole 2000–2019 period
  T3 ≥ 8 episodes (an episode = run of ≥ 5 days; interruptions < 5 days do not split it)
  T4 average episode ≥ 10 trading days
  T5 distinct: vs its nearest condition (closest centroid), at least one of the next-20-day outcomes (SPY-type index
     return, realised volatility, worst drawdown, 20-day average correlation 20 days later) differs out of sample
     (live readings 2005–2019, 20-day block bootstrap, 500 draws, 95% interval excludes 0)
  T6 live reading agrees with the hindsight reading on ≥ 70% of the condition's days (2005–2019); days late and false
     alarms reported
COUNT per method and input set = largest K at which every condition passes T1–T6; the catalogue's count = the
largest K at which ≥ 3 methods (FULL inputs) pass. Outputs: out/regimes_p3_<unit>_*.csv/.md; labels to data_cache.
"""
import os, sys, math, time, itertools, warnings
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
VERSION = os.environ.get("P3_VERSION", "v1")
# v2 (amendment L): history from 1993, live from 1998, live readings confirmed after 3 days in a row,
# jump-model and change-point penalties from fixed statistical rules instead of ad-hoc multiples
V2 = VERSION == "v2"
START, END = ("1993-01-01" if V2 else "2000-01-01"), "2019-12-31"
EARLY_END = "1997-12-31" if V2 else "2004-12-31"          # matrix PCA fitted before the first live year
HALVES = ((1993, 2006), (2007, 2019)) if V2 else ((2000, 2009), (2010, 2019))
CONFIRM = 3 if V2 else 1
TAG = "_v2" if V2 else ""
KS = range(2, 11) if not os.environ.get("P3_QUICK") else range(2, 4)
METHODS = ("D1", "D2", "D3", "D4")
SETS_ENV = os.environ.get("P3_SETS")
SETS = tuple(os.environ["P3_SETS"].split(",")) if os.environ.get("P3_SETS") else ("FULL", "NOMATRIX", "WAVELET")
LIVE_YEARS = range(1998, 2020) if V2 else range(2005, 2020)
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


# ------------------------------------------------------------------ inputs
def wavelet_causal(z, win=64):
    import pywt
    out = np.full_like(z, np.nan)
    for j in range(z.shape[1]):
        x = z[:, j]
        for t in range(win - 1, len(x)):
            w = x[t - win + 1:t + 1]
            c = pywt.wavedec(w, "db4", level=3, mode="periodization")
            sig = np.median(np.abs(c[-1])) / 0.6745
            thr = sig * math.sqrt(2 * math.log(win))
            c = [c[0]] + [pywt.threshold(d, thr, "soft") for d in c[1:]]
            out[t, j] = pywt.waverec(c, "db4", mode="periodization")[-1]
    return out


class Prep:
    """Robust z-score + PCA fitted on the fitting rows only."""
    def __init__(self, X, fit_mask):
        F = X[fit_mask]
        self.med = np.nanmedian(F, 0); iqr = np.nanpercentile(F, 75, 0) - np.nanpercentile(F, 25, 0)
        self.sc = np.where(iqr > 0, iqr / 1.349, 1.0)
        Z = self.z(F)
        self.pca = PCA(n_components=min(10, Z.shape[1]), whiten=True, random_state=0).fit(Z)
        cum = np.cumsum(self.pca.explained_variance_ratio_)
        self.d = int(min(10, np.searchsorted(cum, 0.90) + 1))

    def z(self, X):
        return np.clip((X - self.med) / self.sc, -5, 5)

    def __call__(self, X, already_z=False):
        Z = X if already_z else self.z(X)
        return self.pca.transform(Z)[:, :self.d]


def load_unit(unit, fp_path, matrices_path=None):
    F = pd.read_pickle(fp_path)[unit].loc[:END]
    F = F.loc[START:]
    cov = F.notna().mean()
    F = F[cov.index[cov >= 0.95]].ffill(limit=5).dropna()
    return F.astype(float)


def corr_matrices(panel, usable, cols, W=60):
    """Cleaned 60-day correlation matrices (same recipe as fingerprint.matrix_stats) → log-Euclidean vectors."""
    P = panel[cols].where(usable[cols].fillna(False).astype(bool)).loc[:END]
    L = np.log(P.where(P > 0).dropna(how="all")).diff()
    X = L.to_numpy(float); wts = 0.5 ** (np.arange(W)[::-1] / (W / 2)); wts /= wts.sum()
    t_eff = 1 / (wts ** 2).sum(); iu = np.triu_indices(len(cols), 1); out = {}
    for i in range(W, len(X)):
        Y = X[i - W + 1:i + 1]
        if np.isnan(Y).any():
            continue
        Z = Y - wts @ Y; cov = (Z * wts[:, None]).T @ Z; sd = np.sqrt(np.diag(cov))
        if (sd <= 0).any():
            continue
        C = cov / np.outer(sd, sd); ev, V = eigh(C); ev, V = ev[::-1], V[:, ::-1]
        edge = (1 + math.sqrt(len(cols) / t_eff)) ** 2; noise = ev <= edge
        if noise.any():
            ev = ev.copy(); ev[noise] = ev[noise].mean()
        Cc = (V * ev) @ V.T; d = np.sqrt(np.diag(Cc)); Cc = Cc / np.outer(d, d)
        w, U = eigh(Cc); Lg = (U * np.log(np.clip(w, 1e-6, None))) @ U.T
        out[L.index[i]] = Lg[iu]
    return pd.DataFrame.from_dict(out, orient="index")


# ------------------------------------------------------------------ methods
def jump_fit(X, K, lam, seed, iters=30):
    km = KMeans(K, n_init=1, random_state=seed).fit(X); mu = km.cluster_centers_
    s = None
    for _ in range(iters):
        s_new = jump_dp(X, mu, lam)
        if s is not None and (s_new == s).all():
            break
        s = s_new
        mu = np.array([X[s == k].mean(0) if (s == k).any() else X[np.random.default_rng(seed + k).integers(len(X))]
                       for k in range(K)])
    cost = ((X - mu[s]) ** 2).sum() + lam * (np.diff(s) != 0).sum()
    return mu, cost


def jump_dp(X, mu, lam, forward_only=False):
    D = ((X[:, None, :] - mu[None]) ** 2).sum(2); T, K = D.shape
    V = D[0].copy(); back = np.zeros((T, K), int); fwd = np.zeros(T, int); fwd[0] = V.argmin()
    for t in range(1, T):
        stay = V; jump = V.min() + lam
        back[t] = np.where(stay <= jump, np.arange(K), V.argmin())
        V = np.minimum(stay, jump) + D[t]; fwd[t] = V.argmin()
    if forward_only:
        return fwd
    s = np.zeros(T, int); s[-1] = V.argmin()
    for t in range(T - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    return s


class Model:
    def __init__(self, method, K, starts):
        self.m, self.K, self.starts = method, K, starts

    def fit(self, X):
        K, m = self.K, self.m
        if m == "D1":
            self.km = KMeans(K, n_init=self.starts, random_state=0).fit(X); self.mu = self.km.cluster_centers_
        elif m == "D2":
            self.lam = 2 * math.log(63) if V2 else 5.0 * X.shape[1]   # v2: Markov chain whose states last a quarter
            best = min((jump_fit(X, K, self.lam, s) for s in range(self.starts)), key=lambda r: r[1])
            self.mu = best[0]
        elif m == "D3":
            from hmmlearn.hmm import GaussianHMM
            best, bl = None, -np.inf
            for s in range(self.starts):
                try:
                    h = GaussianHMM(K, covariance_type="full", n_iter=100, random_state=s, min_covar=1e-3).fit(X)
                    ll = h.score(X)
                    if ll > bl:
                        best, bl = h, ll
                except Exception:
                    continue
            self.h = best; self.mu = best.means_
        elif m == "D4":
            import ruptures as rpt
            pen = (X.shape[1] + 1) * math.log(len(X)) if V2 else 3 * X.shape[1] * math.log(len(X))   # v2: BIC
            bk = rpt.Pelt(model="l2", min_size=10, jump=5).fit(X).predict(pen=pen)
            seg = np.zeros(len(X), int); a = 0
            for i, b in enumerate(bk):
                seg[a:b] = i; a = b
            M = np.array([X[seg == i].mean(0) for i in range(seg.max() + 1)]); w = np.bincount(seg)
            if len(M) < K:
                raise ValueError("fewer segments than K")
            self.km = KMeans(K, n_init=10, random_state=0).fit(M, sample_weight=w); self.mu = self.km.cluster_centers_
            self.seg_labels = self.km.labels_[seg]
        return self

    def hindsight(self, X):
        if self.m == "D1":
            return self.km.predict(X)
        if self.m == "D2":
            return jump_dp(X, self.mu, self.lam)
        if self.m == "D3":
            return self.h.predict(X)
        if self.m == "D4":
            import ruptures as rpt
            pen = (X.shape[1] + 1) * math.log(len(X)) if V2 else 3 * X.shape[1] * math.log(len(X))
            bk = rpt.Pelt(model="l2", min_size=10, jump=5).fit(X).predict(pen=pen); out = np.zeros(len(X), int); a = 0
            for b in bk:
                out[a:b] = self.km.predict(X[a:b].mean(0, keepdims=True))[0]; a = b
            return out

    def live(self, X):
        """Past-only reading of every row of X; v2: a new state counts only after CONFIRM days in a row."""
        return confirm(self._live(X), CONFIRM)

    def _live(self, X):
        if self.m == "D1":
            return self.km.predict(X)
        if self.m == "D2":
            return jump_dp(X, self.mu, self.lam, forward_only=True)
        if self.m == "D3":
            lp = self.h._compute_log_likelihood(X); la = np.log(self.h.transmat_ + 1e-300)
            a = np.log(self.h.startprob_ + 1e-300) + lp[0]; out = np.zeros(len(X), int); out[0] = a.argmax()
            for t in range(1, len(X)):
                a = np.logaddexp.reduce(a[:, None] + la, axis=0) + lp[t]; a -= a.max(); out[t] = a.argmax()
            return out
        if self.m == "D4":
            M = pd.DataFrame(X).rolling(20, min_periods=1).mean().to_numpy()
            return self.km.predict(M)


def confirm(L, n):
    """Switch the reading only after the raw past-only reading has shown the new state n days in a row."""
    L = np.asarray(L)
    if n <= 1 or not len(L):
        return L
    out = L.copy(); cur = L[0]; run = 1
    for t in range(1, len(L)):
        run = run + 1 if L[t] == L[t - 1] else 1
        if L[t] != cur and run >= n:
            cur = L[t]
        out[t] = cur
    return out


# ------------------------------------------------------------------ helpers for the tests
def episodes(lab, k, min_run=5):
    on = (lab == k).astype(int); runs = []; t = 0; n = len(on)
    while t < n:
        if on[t]:
            a = t
            while t < n and on[t]:
                t += 1
            runs.append([a, t])
        else:
            t += 1
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < 5:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [r for r in merged if r[1] - r[0] >= min_run]


def mutual_match(a, b):
    """For each label of a: True if some label of b shares ≥ 50% of each one's days."""
    out = {}
    for k in np.unique(a):
        A = a == k; ok = False
        for j in np.unique(b):
            B = b == j; s = (A & B).sum()
            if s >= 0.5 * A.sum() and s >= 0.5 * B.sum():
                ok = True; break
        out[k] = ok
    return out


def align(ref, lab, K):
    """Map labels of lab onto ref labels by maximum overlap (Hungarian)."""
    C = np.zeros((K, K))
    for i, j in zip(lab, ref):
        C[i, j] += 1
    r, c = linear_sum_assignment(-C); m = dict(zip(r, c))
    return np.array([m.get(x, -1) for x in lab])


def block_boot_idx(n, block, rng):
    starts = rng.integers(0, n - block, size=math.ceil(n / block))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


# ------------------------------------------------------------------ one trial = method × input set × K
def trial(method, iset, K, X, dates, outcomes, refits, seed=0):
    full_starts = 10 if method in ("D2", "D3") else 10
    r = dict(method=method, inputs=iset, K=K)
    try:
        prep = Prep(X, np.ones(len(X), bool)); Xz = prep(X)
        mdl = Model(method, K, full_starts).fit(Xz); H = mdl.hindsight(Xz)
    except Exception as e:
        r["error"] = str(e)[:80]; return r, None, None
    used = np.unique(H)
    # T2 perturbations
    yrs = dates.year; pert = []
    for lo, hi in HALVES:
        m = (yrs >= lo) & (yrs <= hi)
        try:
            p = Prep(X, m); Z = p(X)
            pert.append(Model(method, K, 3).fit(Z[m]).hindsight(Z))
        except Exception:
            pert.append(None)
    rng = np.random.default_rng(seed)
    for b in range(8):
        ix = block_boot_idx(len(X), 250, rng)
        try:
            p = Prep(X[ix], np.ones(len(ix), bool)); Z = p(X)
            Zb = Z[ix]
            pert.append(Model(method, K, 3).fit(Zb).hindsight(Z))
        except Exception:
            pert.append(None)
    stab = {k: 0 for k in used}
    for P_ in pert:
        if P_ is None:
            continue
        mm = mutual_match(H, P_)
        for k in used:
            stab[k] += mm.get(k, False)
    # T6 live readings (refit each January)
    live = np.full(len(X), -1)
    for Y in LIVE_YEARS:
        fit = yrs < Y; day = yrs == Y
        if fit.sum() < 750 or not day.any():
            continue
        try:
            p = Prep(X, fit); Z = p(X)
            mY = Model(method, K, 3).fit(Z[fit])
            L = mY.live(Z[(yrs <= Y)])[-day.sum():]
            mapping_ref = H[fit]; mapping_lab = mY.hindsight(Z[fit])
            C = np.zeros((K, K))
            for i, j in zip(mapping_lab, mapping_ref):
                C[i, j] += 1
            rr, cc = linear_sum_assignment(-C); mp = dict(zip(rr, cc))
            live[day] = [mp.get(x, -1) for x in L]
        except Exception:
            continue
    lv = live >= 0
    rows = []
    cent = {k: Xz[H == k].mean(0) for k in used}
    for k in used:
        ep = episodes(H, k)
        others = [j for j in used if j != k]
        nb = min(others, key=lambda j: np.linalg.norm(cent[k] - cent[j])) if others else None
        days_k = (H == k) & lv
        agree = float((live[days_k] == k).mean()) if days_k.any() else np.nan
        fa = int(((live == k) & (H != k) & lv).sum())
        late = [next((t - a for t in range(a, b) if live[t] == k), b - a) for a, b in ep if lv[a]]
        # T5 distinct: outcomes on live readings, block bootstrap of mean difference
        dist = False; diffs = {}
        if nb is not None:
            A = (live == k); B = (live == nb)
            for oc in outcomes.columns:
                y = outcomes[oc].to_numpy()
                ok = ~np.isnan(y)
                if (A & ok).sum() < 40 or (B & ok).sum() < 40:
                    continue
                d0 = np.nanmean(y[A & ok]) - np.nanmean(y[B & ok]); bs = []
                rng2 = np.random.default_rng(1)
                for _ in range(500):
                    ix = block_boot_idx(len(y), 20, rng2); a_, b_ = A[ix] & ok[ix], B[ix] & ok[ix]
                    if a_.sum() and b_.sum():
                        bs.append(y[ix][a_].mean() - y[ix][b_].mean())
                lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
                diffs[oc] = round(float(d0), 4)
                if lo > 0 or hi < 0:
                    dist = True
        rows.append(dict(method=method, inputs=iset, K=K, cond=int(k), days=int((H == k).sum()),
                         episodes=len(ep), avg_len=round(float(np.mean([b - a for a, b in ep])), 1) if ep else 0.0,
                         stable_share=round(stab[k] / 10, 2), nearest=int(nb) if nb is not None else None,
                         distinct=dist, live_agree=round(agree, 3) if agree == agree else None,
                         median_days_late=float(np.median(late)) if late else None, false_alarm_days=fa,
                         **{f"diff_{o}": v for o, v in diffs.items()}))
    r["used_states"] = len(used)
    return r, rows, H


def run(unit, fp="data_cache/regimes/fingerprint.pkl", panel="data_cache/regimes/panel_v2.pkl",
        usable="data_cache/regimes/usable_v2.pkl", jobs=4):
    F = load_unit(unit, fp)
    P = pd.read_pickle(panel); U = pd.read_pickle(usable).reindex_like(P)
    idx_col = "asset:spy" if unit == "US" else f"world:{unit}:index"
    px = P[idx_col].loc[:END]
    if unit == "US":
        px = P["asset:spy"].combine_first(P["asset:vfinx"]).loc[:END]
    px = px.where(px > 0).ffill(limit=5)
    r1 = np.log(px).diff()
    nxt = pd.DataFrame(index=px.index)
    nxt["ret20"] = np.log(px.shift(-20) / px)
    nxt["vol20"] = r1[::-1].rolling(20).std()[::-1].shift(-1) * math.sqrt(252)
    fwd_min = px[::-1].rolling(20).min()[::-1].shift(-1)
    nxt["dd20"] = fwd_min / px - 1
    nxt["corr20"] = F["m20_avg_corr"].shift(-20) if "m20_avg_corr" in F else np.nan
    # outcomes beyond 2019-12-31 are not used (they would peek into the locked period)
    nxt.loc[nxt.index > pd.Timestamp(END) - pd.tseries.offsets.BDay(21)] = np.nan
    mcols = [c for c in F.columns if c.startswith("m")]
    lvl = F.drop(columns=mcols)
    sets = {}
    sets["FULL"] = F; sets["NOMATRIX"] = lvl
    # wavelet on the raw features (linear + scale-equivariant threshold), so z-scores stay fitted on past data only
    sets["WAVELET"] = pd.DataFrame(wavelet_causal(F.to_numpy()), index=F.index, columns=F.columns).dropna()
    # D1 uses the matrices themselves: log-Euclidean vectors (PCA to the same 90% / ≤ 10 rule) + level block
    if unit == "US":
        cols = [c for c in P.columns if c.startswith("industry:")] + ["asset:spy", "asset:iwm", "asset:vustx",
                "asset:vfitx", "asset:vfisx", "asset:vwesx", "asset:vwehx", "asset:gld", "asset:efa", "asset:eem"]
    else:
        cols = [c for c in P.columns if c.startswith(f"world:{unit}:sector:")] + [f"world:{unit}:index"]
    cols = [c for c in cols if U[c].loc[START:END].mean() >= 0.95]
    M = corr_matrices(P, U, cols).loc[START:END]
    log(f"{unit}: {F.shape[1]} features ({len(mcols)} matrix), {len(F)} days; D1 matrices on {len(cols)} series, {len(M)} days")
    tasks = []
    for iset in SETS:
        X = sets[iset]
        for method in METHODS:
            if method == "D1":
                base = X if iset != "NOMATRIX" else lvl
                base = base.drop(columns=[c for c in base.columns if c.startswith("m")])
                if iset != "NOMATRIX":
                    early = M.loc[:EARLY_END]          # fitted before the first live year: no leak
                    pm = PCA(n_components=10, random_state=0).fit(early)
                    Mv = pd.DataFrame(pm.transform(M), index=M.index)
                    Mv = Mv / Mv.loc[:EARLY_END].std() * base.loc[:EARLY_END].std().mean()
                    base = base.join(Mv, how="inner")
                Xm = base
            else:
                Xm = X
            for K in KS:
                tasks.append((method, iset, K, Xm))
    log(f"{len(tasks)} trials")
    res = Parallel(n_jobs=jobs, verbose=0)(delayed(trial)(m, s, K, Xm.to_numpy(), Xm.index,
                                                            nxt.reindex(Xm.index), None) for m, s, K, Xm in tasks)
    summ = pd.DataFrame([r for r, _, _ in res]); conds = pd.DataFrame([x for _, rows, _ in res if rows for x in rows])
    labels = {(m, s, K): pd.Series(H, index=Xm.index) for (m, s, K, Xm), (_, _, H) in zip(tasks, res) if H is not None}
    return summ, conds, labels


def score(conds, labels):
    rows = []
    for _, row in conds.iterrows():
        mine = labels[(row.method, row.inputs, row.K)]; A_all = mine.to_numpy() == row.cond; found = 1
        for m2 in METHODS:
            if m2 == row.method or (m2, row.inputs, row.K) not in labels:
                continue
            other = labels[(m2, row.inputs, row.K)]; ix = mine.index.intersection(other.index)
            A = mine.loc[ix].to_numpy() == row.cond; O = other.loc[ix].to_numpy()
            found += any((A & (O == j)).sum() >= 0.5 * max(A.sum(), 1) and (A & (O == j)).sum() >= 0.5 * (O == j).sum()
                         for j in np.unique(O))
        rows.append(found)
    c = conds.copy(); c["methods_finding"] = rows
    c["T1"] = c.methods_finding >= 3; c["T2"] = c.stable_share >= 0.7; c["T3"] = c.episodes >= 8
    c["T4"] = c.avg_len >= 10; c["T5"] = c.distinct.astype(bool); c["T6"] = c.live_agree.fillna(0) >= 0.7
    c["passes"] = c[["T1", "T2", "T3", "T4", "T5", "T6"]].all(1)
    return c


def counts(c, summ):
    rows = []
    for (m, s), g in c.groupby(["method", "inputs"]):
        okK = [K for K in KS if len(g[g.K == K]) == K and g[g.K == K].passes.all()]
        rows.append(dict(method=m, inputs=s, count=max(okK) if okK else 1,
                         K_all_pass=",".join(map(str, okK)) or "none"))
    cnt = pd.DataFrame(rows)
    full = c[c.inputs == "FULL"]
    cons = [K for K in KS if sum(len(full[(full.method == m) & (full.K == K)]) == K and
                                full[(full.method == m) & (full.K == K)].passes.all() for m in METHODS) >= 3]
    return cnt, (max(cons) if cons else 1)


def main():
    unit = sys.argv[1] if len(sys.argv) > 1 else "US"
    summ, conds, labels = run(unit)
    c = score(conds, labels); cnt, cons = counts(c, summ)
    os.makedirs("out", exist_ok=True); pre = f"out/regimes_p3_{unit.replace(' ', '_')}{TAG}"
    summ.to_csv(f"{pre}_trials.csv", index=False); c.to_csv(f"{pre}_conditions.csv", index=False)
    cnt.to_csv(f"{pre}_counts.csv", index=False)
    pd.to_pickle(labels, f"data_cache/regimes/p3_labels_{unit.replace(' ', '_')}{TAG}.pkl")
    tests = c.groupby(["method", "inputs"])[["T1", "T2", "T3", "T4", "T5", "T6"]].mean().round(2)
    with open(f"{pre}.md", "w") as f:
        f.write(f"# Phase 3 — {unit}: how many market conditions? (data 2000–2019; 2020 → now locked)\n\n")
        f.write(f"**Catalogue count (largest K where ≥ 3 methods pass every test, FULL inputs): {cons}**\n\n")
        f.write("## Count per method and input set\n\n" + cnt.to_markdown(index=False) + "\n\n")
        f.write("## Share of conditions passing each test\n\n" + tests.to_markdown() + "\n")
    log(f"done: catalogue count {cons}"); print(cnt.to_string(index=False)); print(tests.to_string())


if __name__ == "__main__":
    main()
