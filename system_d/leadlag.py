"""Technique 2 — lead-lag: which stock moves first.

Each January, for every stock i the cross-correlation corr(z_i[t], z_j[t − k]) is measured on the previous
`lookback` days against every candidate leader j (the `n_leaders` most-traded stocks over that window) at
lags k = 1…5. The best (j, k) by |corr| is kept if |corr| ≥ min_abs_corr. Feature on day t (known at the close):
corr · z_j[t + 1 − k], i.e. the leader's already-visible move that historically showed up in i one step later.
z = return ÷ its past 60-day volatility.
"""
import numpy as np

def fit_leaders(Z, DVw, n_leaders=100, lags=(1, 2, 3, 4, 5), min_abs_corr=0.05, min_obs=200):
    """Z: (W × N) standardized returns of the training window (nan = missing); DVw: (W × N) dollar volume.
    Returns leader index (−1 = none), lag and correlation for every stock."""
    W, N = Z.shape
    valid = np.isfinite(Z).sum(0) >= min_obs
    dv = np.where(valid, np.nanmean(np.where(np.isfinite(DVw), DVw, np.nan), axis=0), -np.inf)
    dv = np.where(np.isfinite(dv), dv, -np.inf)
    L = np.argsort(-dv)[:n_leaders]; L = L[np.isfinite(dv[L]) & valid[L]]
    Zf = np.where(np.isfinite(Z), Z, 0.0)
    best = np.zeros(N); lead = np.full(N, -1); lag = np.zeros(N, int)
    for k in lags:
        A = Zf[k:]; B = Zf[:-k][:, L]                               # follower now vs leader k days earlier
        num = A.T @ B
        den = np.sqrt((A ** 2).sum(0))[:, None] * np.sqrt((B ** 2).sum(0))[None, :]
        c = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        c[L, np.arange(len(L))] = 0.0                                # a stock cannot lead itself
        j = np.abs(c).argmax(1); v = c[np.arange(N), j]
        better = np.abs(v) > np.abs(best)
        best[better] = v[better]; lead[better] = L[j[better]]; lag[better] = k
    keep = valid & (np.abs(best) >= min_abs_corr)
    lead[~keep] = -1; best[~keep] = 0.0
    return lead, lag, best

def leadlag_feature(Z, rows, lead, lag, corr):
    """Feature for the given day indices `rows` (all stocks): corr_i · Z[t + 1 − lag_i, lead_i]."""
    T, N = Z.shape
    out = np.full((len(rows), N), np.nan, np.float32)
    has = lead >= 0
    for r_i, t in enumerate(rows):
        src = t + 1 - lag                                            # lag ≥ 1 → src ≤ t (already known)
        ok = has & (src >= 0)
        v = np.zeros(N); v[ok] = Z[src[ok], lead[ok]]
        v = np.where(np.isfinite(v), v, 0.0)
        out[r_i] = np.where(has, corr * v, 0.0)
    return out
