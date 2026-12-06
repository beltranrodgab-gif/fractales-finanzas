"""Technique 6 — PCA: eigenvalues and eigenvectors of the stock correlation matrix (TRIALS.md row 59).

Each January, on the previous `window` days:
* eigen-decompose the correlation matrix; keep the factors whose eigenvalue is above the Marchenko–Pastur bound
  (1 + √(N/T))² — the largest eigenvalue pure noise would give — at most `max_factors`;
* eigen-portfolio k = weights v_k,i ÷ σ_i; its daily return F_k = Σ_i w_k,i · r_i;
* each stock's betas to those factor returns (least squares on the same window).
For that year's days: residual = r − β·F (the stock's own move, with market / sector / style moves removed).
Everything for a year uses only data before its January (the residual on day t uses day t's returns of all stocks,
which are known at that close).
"""
import numpy as np, pandas as pd

def eigen(corr):
    """Eigenvalues (descending) and eigenvectors (columns) of a symmetric correlation matrix."""
    vals, vecs = np.linalg.eigh(corr)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]

def mp_bound(N, T):
    """Marchenko–Pastur upper edge for a correlation matrix of N independent series over T days."""
    return (1 + np.sqrt(N / T)) ** 2

def fit_year(Rw, min_obs=150, max_factors=15):
    """Rw: (W × N) returns of the window. Returns dict(valid, weights (n_valid × k), betas (k × N), eigvals, k)."""
    ok = np.isfinite(Rw)
    sd_all = np.nanstd(np.where(ok, Rw, np.nan), 0)
    valid = (ok.sum(0) >= min_obs) & np.isfinite(sd_all) & (sd_all > 1e-8)   # a price that never moved has no σ
    idx = np.where(valid)[0]
    X = np.where(ok[:, idx], Rw[:, idx], np.nan)
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    Zs = np.where(np.isfinite(X), (X - mu) / sd, 0.0)
    C = (Zs.T @ Zs) / np.maximum(np.isfinite(X).astype(float).T @ np.isfinite(X).astype(float), 1.0)
    np.fill_diagonal(C, 1.0)
    vals, vecs = eigen(C)
    k = int(min(max_factors, max(1, (vals > mp_bound(len(idx), Rw.shape[0])).sum())))
    W = vecs[:, :k] / sd[:, None]                                       # eigen-portfolio weights per stock
    Xf = np.where(np.isfinite(X), X, 0.0)
    F = Xf @ W                                                          # (W × k) factor returns in the window
    Rf = np.where(ok, Rw, 0.0)
    G = F.T @ F + 1e-12 * np.eye(F.shape[1])
    B = np.linalg.solve(G, F.T @ Rf)                                    # (k × N) least-squares betas for every stock
    B[:, ~valid] = np.nan                                               # stocks without history: cannot be hedged
    return dict(idx=idx, W=W, B=B, eigvals=vals, k=k, explained=vals[:k].sum() / vals.sum())

def residuals(R, years, window=250, min_obs=150, max_factors=15):
    """(T × N) residual returns for every year (nan for the first year / unhedgeable stocks), plus a per-year table."""
    T, N = R.shape
    E = np.full((T, N), np.nan); info = {}
    for y in np.unique(years):
        rows = np.where(years == y)[0]; s = rows[0]
        if s < window:
            continue
        m = fit_year(R[s - window:s], min_obs, max_factors)
        X = np.where(np.isfinite(R[rows][:, m["idx"]]), R[rows][:, m["idx"]], 0.0)
        F = X @ m["W"]                                                  # this year's factor returns, day by day
        E[rows] = R[rows] - F @ np.nan_to_num(m["B"], nan=0.0)
        bad = np.isnan(m["B"]).any(0)
        E[np.ix_(rows, np.where(bad)[0])] = np.nan
        info[y] = dict(factors=m["k"], top_eigenvalue=m["eigvals"][0], top_share=m["eigvals"][0] / m["eigvals"].sum(),
                       explained=m["explained"], stocks=len(m["idx"]))
    E[~np.isfinite(R)] = np.nan
    return E, pd.DataFrame(info).T

def residual_features(E, s_window=60):
    """Standardized residual moves, s-score and idiosyncratic share — all known at day t."""
    Ed = pd.DataFrame(E)
    rv = Ed.rolling(20, min_periods=15).std()
    cum = Ed.fillna(0).cumsum().where(Ed.notna())
    sc = (cum - cum.rolling(s_window, min_periods=40).mean()) / cum.rolling(s_window, min_periods=40).std()
    return {"res1z": (Ed / rv).values, "res5z": (Ed.rolling(5).sum() / (rv * np.sqrt(5))).values,
            "res20z": (Ed.rolling(20).sum() / (rv * np.sqrt(20))).values, "s_score": sc.values}

def idio_share(E, R, window=60):
    return (pd.DataFrame(E).rolling(window, min_periods=40).var() / pd.DataFrame(R).rolling(window, min_periods=40).var()).values

def market_mode_filter(mkt_corr, q=0.8, min_days=250):
    """True on days when the market mode dominates: average correlation (≈ λ1 ÷ N; mean squared correlation with
    the market) above its past-only q-quantile."""
    rho = pd.Series(np.nanmean(np.asarray(mkt_corr) ** 2, axis=1))
    thr = rho.expanding(min_days).quantile(q).shift(1)
    return (rho > thr).fillna(False).values, rho.values
