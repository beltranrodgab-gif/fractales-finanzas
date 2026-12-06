"""Technique 5 — repeating fractal patterns.

A pattern = the last `length` days of a stock: its z-scored log-price path (shape) + 3 spread features
(volatility now vs its 60-day level, expansion = 2nd-half vs 1st-half volatility, excess kurtosis).
Each January a k-means codebook is fitted on PAST patterns whose forward outcomes were complete; each
cluster's average forward return (minus the overall average) becomes the feature for every pattern assigned to it.
"""
import numpy as np
from sklearn.cluster import MiniBatchKMeans

def pattern_vectors(logp, R, rows_t, rows_i, length=20):
    """logp, R: (T × N) arrays; rows_t, rows_i: day and stock indices. Returns (n × (length + 1 + 3)) float32,
    rows with missing data are nan."""
    n = len(rows_t); L = length
    off = np.arange(-L, 1)
    P = logp[rows_t[:, None] + off[None, :], rows_i[:, None]]                       # (n × L+1)
    shape = (P - P.mean(1, keepdims=True)) / P.std(1, keepdims=True)
    W = R[rows_t[:, None] + np.arange(-L + 1, 1)[None, :], rows_i[:, None]]         # last L returns
    W60 = R[rows_t[:, None] + np.arange(-59, 1)[None, :], rows_i[:, None]]
    s = W.std(1); s60 = W60.std(1)
    h = L // 2
    expn = np.log(W[:, h:].std(1) / W[:, :h].std(1))
    z = (W - W.mean(1, keepdims=True)) / s[:, None]
    kurt = np.clip((z ** 4).mean(1) - 3, -2, 10)
    X = np.column_stack([shape, np.log(s / s60), expn, kurt / 3]).astype(np.float32)
    X[~np.isfinite(X).all(1)] = np.nan
    return X

class PatternBook:
    """k-means codebook + each cluster's past forward return per horizon."""
    def __init__(self, n_clusters=64, min_rows=200, seed=0):
        self.k, self.min_rows, self.seed = n_clusters, min_rows, seed

    def fit(self, X, fwd: dict):
        ok = np.isfinite(X).all(1)
        self.km = MiniBatchKMeans(self.k, random_state=self.seed, batch_size=4096, n_init=3).fit(X[ok])
        lab = self.km.predict(X[ok])
        self.edge = {}
        for h, y in fwd.items():
            y = y[ok]; g = np.isfinite(y); base = y[g].mean()
            e = np.zeros(self.k)
            for c in range(self.k):
                m = g & (lab == c)
                e[c] = y[m].mean() - base if m.sum() >= self.min_rows else 0.0
            self.edge[h] = e
        return self

    def feature(self, X, h):
        out = np.full(len(X), np.nan, np.float32)
        ok = np.isfinite(X).all(1)
        if ok.any():
            out[ok] = self.edge[h][self.km.predict(X[ok])]
        return out
