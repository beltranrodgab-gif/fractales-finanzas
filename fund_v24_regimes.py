"""TRIALS.md row 65 — how many market regimes are there, and does Fourier filtering find them better?
MEASUREMENT (shadow): the frozen engine is READ, never changed. Rules were written in TRIALS.md before this file.

Baum-Welch (hmmlearn GaussianHMM.fit = EM) with 10 random starts per fit, K = 2…10 states, three input families:
  R raw engine inputs · F causal Fourier low-pass of each input (spectral.fourier_lowpass, mirrored) · S raw + 5 spectral
  features of SPY returns. Refit each January on earlier days only; states read with the FORWARD filter only.
K per family chosen walk-forward by out-of-sample one-step predictive likelihood. Every version and the frozen engine are
judged on the SAME outcomes (next-20-day SPY volatility; ≥ 10% drop within 20 days) with identical walk-forward models.
Run: PYTHONPATH=. python fund_v24_regimes.py      (writes out/v24_*.csv; ~1–2 h on 4 cores)
"""
import io, os, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import multivariate_normal
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import Parallel, delayed
from spectral import fourier_lowpass, rolling_features, NAMES as SPEC

KS = list(range(2, 11)); SEEDS = range(10); MIN_TRAIN = 500; H = 20
PER = {"2003-2012": ("2003", "2012"), "2013-2026": ("2013", "2026")}
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

# ---------------------------------------------------------------- one Baum-Welch fit (10 starts) + forward filter
def n_params(K, d):
    return (K - 1) + K * (K - 1) + K * d + K * d * (d + 1) // 2

def forward(Z, means, covars, A, start):
    """Forward filter in log space. Returns P(state_t | x_1..t) and the one-step predictive log-likelihood per row."""
    K = len(means)
    LB = np.column_stack([multivariate_normal(means[k], covars[k], allow_singular=True).logpdf(Z) for k in range(K)])
    la = np.log(np.maximum(start, 1e-300)); lA = np.log(np.maximum(A, 1e-300))
    P = np.zeros((len(Z), K)); pll = np.zeros(len(Z))
    for t in range(len(Z)):
        prior = la if t == 0 else logsumexp(la[:, None] + lA, axis=0)
        j = prior + LB[t]; pll[t] = logsumexp(j); la = j - pll[t]; P[t] = np.exp(la)
    return P, pll

def fit_one(fam, X, K, year, vol_col):
    """Fit on rows before `year`, filter all rows up to the end of `year`. None if < MIN_TRAIN training rows."""
    import logging; logging.getLogger("hmmlearn").setLevel(logging.ERROR)    # "not converging" chatter (EM's tiny last steps)
    from hmmlearn.hmm import GaussianHMM
    tr = X.index < f"{year}-01-01"; upto = X.index <= f"{year}-12-31"
    if tr.sum() < MIN_TRAIN or not (X.index.year == year).any():
        return None
    mu, sd = X[tr].mean(), X[tr].std()
    Ztr = ((X[tr] - mu) / sd).values; Z = ((X[upto] - mu) / sd).values
    best, lls = None, []
    for s in SEEDS:
        try:
            m = GaussianHMM(K, covariance_type="full", n_iter=500, tol=1e-4, min_covar=1e-3, random_state=s).fit(Ztr)
            ll = m.score(Ztr)
        except Exception:
            ll = -np.inf; m = None
        lls.append(ll)
        if m is not None and (best is None or ll > best[1]):
            best = (m, ll)
    m, ll = best
    order = np.argsort(m.means_[:, vol_col])                                  # calm → wild, as the engine
    means, covars = m.means_[order], m.covars_[order]
    A = m.transmat_[np.ix_(order, order)]; start = m.startprob_[order]
    P, pll = forward(Z, means, covars, A, start)
    idx = X.index[upto]; yr = idx.year == year
    lls = np.array(lls)
    return dict(fam=fam, K=K, year=year, idx=idx, P=P.astype(np.float32), A=A, means=means, covars=covars,
                train_ll=ll, starts_at_best=int((lls >= ll - 1.0).sum()), ll_spread=float(ll - np.nanmin(lls[np.isfinite(lls)])),
                bic=-2 * ll + n_params(K, Z.shape[1]) * np.log(len(Ztr)), pred_ll=float(pll[yr].mean()), n_test=int(yr.sum()))

# ---------------------------------------------------------------- the common-outcome bench (identical for every version)
def common_targets(close):
    lr = np.log(close).diff()
    logfvol = np.log(lr[::-1].rolling(H).std()[::-1].shift(-1) * np.sqrt(252))
    c = close.values; dd = np.full(len(c), np.nan)
    for i in range(len(c) - H):
        dd[i] = float(c[i + 1:i + H + 1].min() / c[i] - 1 <= -0.10)
    return pd.DataFrame({"logfvol": logfvol, "dd10": dd}, index=close.index)

def bench(get, TG, years):
    """get(y) → (DataFrame of filtered probs for rows ≤ end of y, A) or None. Walk-forward: features = π_t·A^20 from
    the model in force in year y; refit each January on rows whose 20-day outcome was complete > 31 days before it."""
    out = pd.DataFrame(np.nan, index=TG.index, columns=["vol_pred", "vol_base", "dd_pred", "dd_base"])
    for y in years:
        r = get(y)
        if r is None:
            continue
        P, A = r
        F = pd.DataFrame(P.values @ np.linalg.matrix_power(A, H), index=P.index).reindex(TG.index)
        t0 = pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=31)
        te = (TG.index.year == y) & F.notna().all(1).values
        for tgt, kind, pc, bc in [("logfvol", "ridge", "vol_pred", "vol_base"), ("dd10", "logit", "dd_pred", "dd_base")]:
            tr = (TG.index < t0) & TG[tgt].notna().values & F.notna().all(1).values
            if tr.sum() < 250 or te.sum() == 0 or (kind == "logit" and TG[tgt][tr].nunique() < 2):
                continue
            if kind == "ridge":
                m = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(F[tr], TG[tgt][tr]); out.loc[te, pc] = m.predict(F[te])
            else:
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(F[tr], TG[tgt][tr])
                out.loc[te, pc] = m.predict_proba(F[te])[:, 1]
            out.loc[te, bc] = TG[tgt][tr].mean()
    return out

def losses(pred, TG, rows):
    y1 = TG.logfvol.values[rows]; y2 = TG.dd10.values[rows]
    p2 = np.clip(pred.dd_pred.values[rows], 1e-4, 1 - 1e-4)
    return dict(se=(y1 - pred.vol_pred.values[rows]) ** 2, se_base=(y1 - pred.vol_base.values[rows]) ** 2,
                ll=-(y2 * np.log(p2) + (1 - y2) * np.log(1 - p2)))

def compare(pred, ref, TG, a, b, n_boot=2000, seed=65):
    """R² (vol) and log-loss (10% drop) of a version vs the reference on identical rows, + monthly block bootstrap."""
    rows = ((TG.index >= f"{a}-01-01") & (TG.index <= f"{b}-12-31") & TG.notna().all(1).values
            & pred.notna().all(1).values & ref.notna().all(1).values)
    if rows.sum() < 100:
        return None
    L, R0 = losses(pred, TG, rows), losses(ref, TG, rows)
    month = TG.index[rows].to_period("M").astype(str).values; um, inv = np.unique(month, return_inverse=True)
    agg = lambda x: np.bincount(inv, x, len(um))
    s_v, s_r, s_b, l_v, l_r, cnt = agg(L["se"]), agg(R0["se"]), agg(L["se_base"]), agg(L["ll"]), agg(R0["ll"]), np.bincount(inv, None, len(um))
    rng = np.random.default_rng(seed); ix = rng.integers(0, len(um), (n_boot, len(um)))
    d_r2 = (s_r[ix].sum(1) - s_v[ix].sum(1)) / s_b[ix].sum(1)
    d_ll = (l_r[ix].sum(1) - l_v[ix].sum(1)) / cnt[ix].sum(1)
    return dict(rows=int(rows.sum()), R2=1 - s_v.sum() / s_b.sum(), R2_ref=1 - s_r.sum() / s_b.sum(),
                logloss=l_v.sum() / cnt.sum(), logloss_ref=l_r.sum() / cnt.sum(),
                d_R2=(s_r.sum() - s_v.sum()) / s_b.sum(), d_R2_ci_low=np.quantile(d_r2, 0.025),
                d_ll=(l_r.sum() - l_v.sum()) / cnt.sum(), d_ll_ci_low=np.quantile(d_ll, 0.025))

# ---------------------------------------------------------------- regime reliability + profiles
def hellinger(m1, c1, m2, c2):
    c = (c1 + c2) / 2
    _, ld = np.linalg.slogdet(c); _, l1 = np.linalg.slogdet(c1); _, l2 = np.linalg.slogdet(c2)
    dm = m1 - m2
    bc = np.exp(0.25 * l1 + 0.25 * l2 - 0.5 * ld - 0.125 * dm @ np.linalg.solve(c, dm))
    return np.sqrt(max(0.0, 1 - bc))

def reliability(P, idx, year, means, covars):
    s = P.argmax(1); yr = idx.year == year; tr = idx < f"{year}-01-01"
    sy = s[yr]; flips = (np.diff(sy) != 0).mean() if len(sy) > 1 else np.nan
    runs = np.diff(np.r_[0, np.where(np.diff(sy) != 0)[0] + 1, len(sy)])
    K = len(means)
    dup = sum(hellinger(means[i], covars[i], means[j], covars[j]) < 0.3 for i in range(K) for j in range(i + 1, K))
    occ = np.bincount(s[tr], minlength=K) / max(tr.sum(), 1)
    return dict(flip_rate=flips, mean_duration=runs.mean() if len(runs) else np.nan, near_duplicates=int(dup),
                empty_states=int((occ < 0.01).sum()))

def profiles(label, P, idx, A, close, FEAT):
    from fractal_layer import hill_tail
    s = pd.Series(P.argmax(1), index=idx); lr = np.log(close).diff().reindex(idx)
    f20 = (np.log(close).shift(-H) - np.log(close)).reindex(idx); fv = (np.log(close).diff()[::-1].rolling(H).std()[::-1].shift(-1) * np.sqrt(252)).reindex(idx)
    rows = []
    for k in range(P.shape[1]):
        m = (s == k).values
        if m.sum() < 5:
            rows.append(dict(version=label, state=k, share_of_days=m.mean())); continue
        runs = []; start = None
        for d, on in zip(idx, m):
            if on and start is None:
                start = d
            if not on and start is not None:
                runs.append((start, prev)); start = None
            prev = d
        if start is not None:
            runs.append((start, idx[-1]))
        top = sorted(runs, key=lambda r: (r[1] - r[0]).days, reverse=True)[:3]
        x = lr[m].dropna()
        rows.append(dict(version=label, state=k, share_of_days=m.mean(), mean_duration_days=m.sum() / max(len(runs), 1),
                         stay_prob=A[k, k], spy_ret_ann=x.mean() * 252, spy_vol_ann=x.std() * np.sqrt(252), skew=x.skew(),
                         tail_alpha=hill_tail(x.values, 0.10) if len(x) > 100 else np.nan,
                         next20_ret_ann=f20[m].mean() * 252 / H, next20_vol=fv[m].mean(),
                         vix=np.exp(FEAT.lvix.reindex(idx)[m]).mean(), credit=FEAT.credit.reindex(idx)[m].mean(),
                         curve=FEAT.curve.reindex(idx)[m].mean(),
                         longest_episodes="; ".join(f"{a.date()}→{b.date()}" for a, b in top)))
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- the trial
def run(FEAT, close, engine, engine_store, n_jobs=-1, first=2003):
    """FEAT: engine inputs (r5, v20, lvix, d200, curve, credit); close: SPY closes; engine: {year: (probs df, A)};
    engine_store: {year: dict(means, covars)} of the engine's own fits (for its reliability numbers)."""
    vol_col = list(FEAT.columns).index("v20")
    lr = np.log(close).diff().reindex(FEAT.index)
    FAM = {"R raw": FEAT,
           "F Fourier-filtered": FEAT.apply(lambda c: pd.Series(fourier_lowpass(c.values), index=FEAT.index)).dropna(),
           "S raw + spectral": FEAT.join(pd.DataFrame(rolling_features(lr.values), index=FEAT.index, columns=SPEC)).dropna()}
    years = list(range(2000, FEAT.index[-1].year + 1))
    jobs = [(f, K, y) for f in FAM for K in KS for y in years]
    log(f"{len(jobs)} Baum-Welch fits × {len(SEEDS)} starts")
    res = Parallel(n_jobs=n_jobs, batch_size=1)(delayed(fit_one)(f, FAM[f], K, y, vol_col) for f, K, y in jobs)
    FITS = {(r["fam"], r["K"], r["year"]): r for r in res if r is not None}
    log(f"{len(FITS)} fits done")
    FT = pd.DataFrame([{k: v for k, v in r.items() if k not in ("idx", "P", "A", "means", "covars")} for r in FITS.values()])
    FT["unreliable_fit"] = FT.starts_at_best < 2
    FT.to_csv("out/v24_fits.csv", index=False)
    print("\nBaum-Welch fit reliability (share of fits whose best answer was reached by ≥ 2 of 10 starts):")
    print(FT.groupby(["fam", "K"]).apply(lambda d: 1 - d.unreliable_fit.mean()).unstack().round(2).to_string())

    # K = 'all the states', walk-forward per family
    CHO = []
    for f in FAM:
        sc = FT[FT.fam == f].pivot(index="year", columns="K", values="pred_ll")
        for y in range(first, years[-1] + 1):
            past = sc[sc.index < y].dropna(axis=0, how="any")
            K = int(past.mean().idxmax()) if len(past) >= 3 else 6
            CHO.append(dict(fam=f, year=y, K=K, bic_best_K=int(FT[(FT.fam == f) & (FT.year == y)].set_index("K").bic.idxmin())
                            if ((FT.fam == f) & (FT.year == y)).any() else np.nan))
    CHO = pd.DataFrame(CHO); CHO.to_csv("out/v24_K_choice.csv", index=False)
    print("\nNumber of regimes chosen each year (walk-forward by out-of-sample likelihood; BIC's choice shown for reference):")
    print(CHO.pivot(index="year", columns="fam", values="K").join(CHO.pivot(index="year", columns="fam", values="bic_best_K").add_suffix(" (BIC)")).to_string())
    kof = {(r.fam, r.year): r.K for r in CHO.itertuples()}

    TG = common_targets(close.reindex(FEAT.index))
    yrs = list(range(first, years[-1] + 1))
    getP = lambda f, K: (lambda y: (pd.DataFrame(FITS[(f, K, y)]["P"], index=FITS[(f, K, y)]["idx"]), FITS[(f, K, y)]["A"])
                         if (f, K, y) in FITS else None)
    ref = bench(lambda y: (engine[y][0], engine[y][1]) if y in engine else None, TG, yrs)
    VERS = {f"{f} | chosen K": bench(lambda y, f=f: getP(f, kof[(f, y)])(y), TG, yrs) for f in FAM}
    for f in FAM:
        for K in KS:
            VERS[f"{f} | K={K}"] = bench(getP(f, K), TG, yrs)
    log("common-outcome bench done")
    rows = []
    for name, pred in VERS.items():
        for per, (a, b) in PER.items():
            c = compare(pred, ref, TG, a, b)
            if c is not None:
                rows.append(dict(version=name, period=per, **c))
    CT = pd.DataFrame(rows); CT.to_csv("out/v24_common_targets.csv", index=False)
    print("\n=== Same outcomes for every version vs the frozen engine's HMM (out of sample) ===")
    print("d_R2 > 0: better next-20-day volatility forecast · d_ll > 0: better 10%-drop forecast · ci_low = 95% lower bound")
    print(CT.round(4).to_string(index=False))

    # reliability of each regime set, per year
    rel = []
    for y in yrs:
        if y in engine and y in engine_store:
            e = engine[y][0]
            rel.append(dict(version="engine (frozen 6-state)", year=y,
                            **reliability(e.values, e.index, y, engine_store[y]["means"], engine_store[y]["covars"])))
        for f in FAM:
            r = FITS.get((f, kof[(f, y)], y))
            if r is not None:
                rel.append(dict(version=f"{f} | chosen K", year=y, **reliability(r["P"], r["idx"], y, r["means"], r["covars"])))
    REL = pd.DataFrame(rel); REL.to_csv("out/v24_reliability.csv", index=False)
    RP = REL.assign(period=np.where(REL.year <= 2012, "2003-2012", "2013-2026")).groupby(["version", "period"])[
        ["flip_rate", "mean_duration", "near_duplicates", "empty_states"]].mean()
    print("\n=== Regime reliability (averages per year) ==="); print(RP.round(3).to_string())

    # verdicts
    vrows = []
    for f in FAM:
        v = f"{f} | chosen K"
        for per in PER:
            c = CT[(CT.version == v) & (CT.period == per)]
            rp = RP.loc[(v, per)] if (v, per) in RP.index else None; re = RP.loc[("engine (frozen 6-state)", per)] if ("engine (frozen 6-state)", per) in RP.index else None
            ok_c = len(c) == 1 and bool((c.d_R2 > 0).iloc[0] and (c.d_R2_ci_low > 0).iloc[0] and (c.d_ll > 0).iloc[0] and (c.d_ll_ci_low > 0).iloc[0])
            ok_r = rp is not None and re is not None and rp.flip_rate <= re.flip_rate and rp.near_duplicates <= re.near_duplicates
            vrows.append(dict(family=f, period=per, beats_engine_on_both_outcomes=ok_c, regimes_as_stable=ok_r, passes=ok_c and ok_r))
    VD = pd.DataFrame(vrows); VD.to_csv("out/v24_verdicts.csv", index=False)
    print("\n=== Verdict: finds regimes better than the engine (must pass in BOTH periods) ===")
    print(VD.to_string(index=False)); print(VD.groupby("family").passes.all().rename("PASS").to_string())

    # profiles of every state: latest fit of each family's chosen K, and the engine
    ly = yrs[-1]; PR = []
    if ly in engine:
        PR.append(profiles("engine (frozen 6-state)", engine[ly][0].values, engine[ly][0].index, engine[ly][1], close, FEAT))
    for f in FAM:
        r = FITS.get((f, kof[(f, ly)], ly))
        if r is not None:
            PR.append(profiles(f"{f} | K={r['K']}", r["P"], r["idx"], r["A"], close, FEAT))
            print(f"\ntransition matrix, {f}, K={r['K']} ({ly} fit; row = today, calm → wild):")
            print(pd.DataFrame(r["A"]).round(3).to_string())
    PRO = pd.concat(PR, ignore_index=True); PRO.to_csv("out/v24_profiles.csv", index=False)
    print("\n=== Profile of every state (latest fit; SPY on the state's days and over the next 20 days) ===")
    print(PRO.round(3).to_string(index=False))
    log("done")
    return dict(FITS=FITS, CHO=CHO, CT=CT, REL=REL, VD=VD, PRO=PRO)

if __name__ == "__main__":
    os.makedirs("out", exist_ok=True); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 400)
    NS = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
    g = NS["g"]; ENGINE = NS["HPS"][(6, "macro")]; FEAT = g["FEAT_MACRO"]
    assert list(FEAT.columns) == ["r5", "v20", "lvix", "d200", "curve", "credit"], list(FEAT.columns)
    STORE = {y: v for (n, cols, y), v in g["HMM_STORE"].items() if n == 6 and list(cols) == list(FEAT.columns)}
    close = g["E"]["SPY"].reindex(FEAT.index)
    log(f"engine loaded: inputs {FEAT.index[0].date()} → {FEAT.index[-1].date()}, engine fits {min(ENGINE)}–{max(ENGINE)}")
    run(FEAT, close, ENGINE, STORE)
