"""Fourier (spectral) features for TRIALS.md row 64 — strictly causal.

At day t: the past `window` (256) daily log returns ending at t, demeaned, Hann window, real FFT, frequencies
k = 1…window/2 (period window/k days). Nothing after t is used: no full-sample transform, no centred filter.
Any missing value inside the window → the features are NaN for that day.

Five features (fixed before testing):
  spec_entropy   normalized spectral entropy of returns (1 = white noise, lower = structured)
  low_share      share of return power at periods >= 21 days (slow swings / trends)
  peak_ratio     largest power ÷ median power of returns (strength of the strongest cycle)
  abs_slope      slope of log power vs log frequency of |returns| (volatility memory; more negative = longer memory)
  abs_low_share  share of |return| power at periods >= 21 days (slow volatility waves)
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

NAMES = ["spec_entropy", "low_share", "peak_ratio", "abs_slope", "abs_low_share"]

def _power(W):
    """W: (n × window) windows → (n × window/2) power at k = 1…window/2 (demeaned, Hann)."""
    L = W.shape[1]
    X = (W - W.mean(1, keepdims=True)) * np.hanning(L)
    return np.abs(np.fft.rfft(X, axis=1)[:, 1:L // 2 + 1]) ** 2

def window_features(W, min_period=21):
    """Features of each row of W (n × window), where row = the returns ending at one day. Returns (n × 5)."""
    n, L = W.shape
    k = np.arange(1, L // 2 + 1); low = (L / k) >= min_period
    P = _power(W); tot = P.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = P / tot[:, None]
        ent = -(np.where(p > 0, p * np.log(p), 0.0)).sum(1) / np.log(len(k))
        low_share = P[:, low].sum(1) / tot
        peak = P.max(1) / np.median(P, 1)
        A = _power(np.abs(W)); atot = A.sum(1)
        abs_low = A[:, low].sum(1) / atot
        x = np.log(k); xc = x - x.mean()
        abs_slope = (np.log(np.maximum(A, 1e-300)) * xc).sum(1) / (xc ** 2).sum()
    F = np.column_stack([ent, low_share, peak, abs_slope, abs_low])
    F[~(tot > 0)] = np.nan
    return F

def rolling_features(r, window=256, rows=None):
    """r: (T,) daily log returns. Returns (T × 5) features, row t from r[t-window+1 … t] only (NaN before that,
    or if any of those returns is missing). `rows`: optional subset of t to compute (others NaN)."""
    r = np.asarray(r, float); T = len(r)
    out = np.full((T, len(NAMES)), np.nan)
    if T < window:
        return out
    V = sliding_window_view(r, window)                      # V[j] = r[j : j+window] → ends at t = j + window − 1
    t_all = np.arange(window - 1, T)
    t = t_all if rows is None else np.intersect1d(t_all, np.asarray(rows))
    if len(t) == 0:
        return out
    W = V[t - (window - 1)]
    ok = np.isfinite(W).all(1)
    if ok.any():
        out[t[ok]] = window_features(W[ok])
    return out

def with_changes(F, lag=20):
    """Append each feature's change over `lag` days (past-only): (T × 5) → (T × 10)."""
    D = np.full_like(F, np.nan); D[lag:] = F[lag:] - F[:-lag]
    return np.column_stack([F, D])

ALL_NAMES = NAMES + [f"{n}_chg20" for n in NAMES]
