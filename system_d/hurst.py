"""Technique 1 — rolling Hurst exponent: trending / mean-reverting / random.

Variance-ratio estimate (same formula as System A's filter): H = ½·log(Var(r_lag) / (lag·Var(r_1))) / log(lag) + ½,
over the last `window` days. Uses data up to and including day t only.
"""
import numpy as np, pandas as pd

TRENDING, RANDOM, REVERTING = 1, 0, -1

def rolling_hurst(logp: pd.DataFrame, window=100, lag=10) -> pd.DataFrame:
    v_lag = logp.diff(lag).rolling(window, min_periods=window).var()
    v_1 = logp.diff().rolling(window, min_periods=window).var()
    return (0.5 * np.log(v_lag / (lag * v_1)) / np.log(lag) + 0.5).clip(0, 1)

def classify(H, band=0.05):
    """+1 trending (H > 0.5 + band), −1 mean-reverting (H < 0.5 − band), 0 random (in between or unknown)."""
    H = np.asarray(H, float)
    out = np.zeros(H.shape, np.int8)
    out[H > 0.5 + band] = TRENDING
    out[H < 0.5 - band] = REVERTING
    return out
