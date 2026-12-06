"""Technique 4 — correlation / covariance across all stocks.

* yearly correlation matrix on the `window` days before each January (pairwise-complete approximation),
  used to cap correlated positions;
* clusters of stocks that move together (average-linkage on distance √(2(1 − ρ))), used to cap positions per cluster;
* rolling correlation of each stock with the equal-weight market, used as a model feature.
"""
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

def corr_matrix(Rw, min_obs=150):
    """Rw: (W × N) returns. Returns (N × N) correlation (nan rows/cols for stocks with < min_obs days)."""
    ok = np.isfinite(Rw)
    valid = ok.sum(0) >= min_obs
    X = np.where(ok, Rw, np.nan)
    X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0)
    X = np.where(np.isfinite(X), X, 0.0)
    n = np.maximum(ok.astype(float).T @ ok.astype(float), 1.0)
    C = (X.T @ X) / n
    C[~valid, :] = np.nan; C[:, ~valid] = np.nan
    np.fill_diagonal(C, np.where(valid, 1.0, np.nan))
    return np.clip(C, -1, 1)

def clusters(C, n_clusters=30):
    """Cluster label per stock (−1 = no data)."""
    N = C.shape[0]; lab = np.full(N, -1)
    valid = np.isfinite(np.diag(C))
    idx = np.where(valid)[0]
    if len(idx) < 2:
        return lab
    sub = np.nan_to_num(C[np.ix_(idx, idx)], nan=0.0)
    D = np.sqrt(np.clip(2 * (1 - sub), 0, None)); np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    lab[idx] = fcluster(Z, t=min(n_clusters, len(idx)), criterion="maxclust") - 1
    return lab

def market_corr(R: pd.DataFrame, window=60):
    """Rolling correlation of each stock with the equal-weight average of all stocks (known at t)."""
    X = R.values; m = np.nanmean(X, axis=1)[:, None] * np.ones_like(X)
    ok = np.isfinite(X) & np.isfinite(m)
    X0, M0 = np.where(ok, X, 0.0), np.where(ok, m, 0.0)
    roll = lambda a: pd.DataFrame(a).rolling(window, min_periods=1).sum().values
    n = roll(ok.astype(float)); sx, sm = roll(X0), roll(M0)
    sxx, smm, sxm = roll(X0 * X0), roll(M0 * M0), roll(X0 * M0)
    cov = sxm / n - sx / n * sm / n
    vx, vm = sxx / n - (sx / n) ** 2, smm / n - (sm / n) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        c = cov / np.sqrt(vx * vm)
    c[n < window // 2] = np.nan
    return pd.DataFrame(np.clip(c, -1, 1), index=R.index, columns=R.columns)
