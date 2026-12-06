"""Technique 3 — 3-state Markov chain per stock (down / flat / up).

State on day t: up if r_t > band·σ_t, down if r_t < −band·σ_t, else flat (σ_t = rolling volatility up to t).
Each January the transition matrix of every stock is counted on its previous `lookback` days (Laplace +1),
and the h-step forecast P^h[state_t] gives the feature P(up after h) − P(down after h).
"""
import numpy as np

DOWN, FLAT, UP = 0, 1, 2

def discretize(R, vol, band=0.5):
    """R, vol: (T × N) arrays. Returns int8 states, −1 where unknown."""
    R = np.asarray(R, float); vol = np.asarray(vol, float)
    s = np.full(R.shape, -1, np.int8)
    ok = np.isfinite(R) & np.isfinite(vol) & (vol > 0)
    s[ok] = FLAT
    s[ok & (R > band * vol)] = UP
    s[ok & (R < -band * vol)] = DOWN
    return s

def transition_matrices(S):
    """S: (T × N) states. Returns (N × 3 × 3) row-normalised transition matrices with Laplace +1 smoothing."""
    a, b = S[:-1], S[1:]
    ok = (a >= 0) & (b >= 0)
    code = np.where(ok, a.astype(np.int16) * 3 + b, -1)
    counts = np.stack([(code == k).sum(0) for k in range(9)], axis=1).reshape(-1, 3, 3).astype(float) + 1.0
    return counts / counts.sum(2, keepdims=True)

def markov_feature(S, years, lookback=500, horizons=(1,)):
    """Walk-forward feature per horizon: {h: (T × N) float32 of P^h(up) − P^h(down)} from the current state.
    `years` = array of the calendar year of every row of S. Matrices fitted on the `lookback` days before each January."""
    T, N = S.shape
    out = {h: np.full((T, N), np.nan, np.float32) for h in horizons}
    for y in np.unique(years):
        rows = np.where(years == y)[0]
        start = rows[0]
        if start < 50:
            continue
        P = transition_matrices(S[max(0, start - lookback):start])
        for h in horizons:
            Ph = np.linalg.matrix_power(P, h)                       # stacked (N × 3 × 3)
            edge = Ph[:, :, UP] - Ph[:, :, DOWN]                     # (N × 3) by current state
            st = S[rows]
            val = np.take_along_axis(edge.T, np.clip(st, 0, 2).astype(int), axis=0)
            out[h][rows] = np.where(st >= 0, val, np.nan)
    return out
