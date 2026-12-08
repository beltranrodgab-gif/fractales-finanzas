"""Data loading, universe filter and the shuffled-data controls.

Prices come from the same cache System A's research uses (data_cache/fund2_*.pkl: closes and dollar
volume of every US common stock in today's Nasdaq Trader list; survivorship-biased like A's data).
"""
import glob, tomllib
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent

def load_config(path=None):
    with open(path or HERE / "config.toml", "rb") as f:
        return tomllib.load(f)

def load_prices(cache="data_cache", start="1998-01-01"):
    """Closes and 20-day average dollar volume (as cached) as (dates × tickers) float64 DataFrames on SPY's trading days."""
    closes, dvols = {}, {}
    for f in sorted(glob.glob(f"{cache}/fund2_*.pkl")):
        _, cl, dv = pd.read_pickle(f); closes.update(cl); dvols.update(dv)
    _, spy, _ = pd.read_pickle(sorted(glob.glob(f"{cache}/market_*.pkl"))[-1])
    dates = spy.index[spy.index >= start]
    C = pd.DataFrame(closes).reindex(dates).astype("float64")
    DV = pd.DataFrame(dvols).reindex(dates)[C.columns].astype("float64")
    C = C.where(C > 0)
    return C, DV

def load_tiingo(cache="data_cache/tiingo", start="1998-01-01"):
    """TRIALS.md row 67: survivorship-aware Tiingo cache (tools/tiingo_cache.py), on SPY's trading days.
    Returns (adjusted closes, 20-day $volume from UNADJUSTED close × volume, UNADJUSTED closes, SPY adjusted close)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tiingo_cache", HERE.parent / "tools" / "tiingo_cache.py")
    tc = importlib.util.module_from_spec(spec); spec.loader.exec_module(tc)
    A, P, DV, spy = tc.load(cache)
    dates = spy.index[spy.index >= start]
    C = A.reindex(dates).astype("float64"); C = C.where(C > 0)
    return C, DV.reindex(dates)[C.columns].astype("float64"), P.reindex(dates)[C.columns].astype("float64"), spy.reindex(dates).astype("float64")

def universe(C, DV, cfg, P=None):
    """Point-in-time tradable mask: price, 20-day average dollar volume, enough history (all known at day t).
    P: prices for the $ filter (row 67: unadjusted closes); default C (split-adjusted — lets reverse-split stocks in)."""
    d = cfg["data"]
    hist = C.notna().cumsum()
    return ((C if P is None else P) > d["min_price"]) & (DV > d["min_dollar_volume"]) & (hist > d["min_history"])

def _rebuild(C, transform, seed):
    """Apply `transform(returns, rng)` to each stock's valid log-return run and rebuild its price path."""
    rng = np.random.default_rng(seed)
    out = C.copy()
    lc = np.log(C.values)
    for j in range(C.shape[1]):
        col = lc[:, j]; ok = np.where(np.isfinite(col))[0]
        if len(ok) < 3:
            continue
        a, b = ok[0], ok[-1] + 1
        seg = col[a:b]
        r = np.diff(seg)
        good = np.isfinite(r)
        rr = r.copy(); rr[good] = transform(r[good], rng)
        path = np.r_[seg[0], seg[0] + np.nancumsum(np.where(np.isfinite(rr), rr, 0.0))]
        path[~np.isfinite(seg)] = np.nan
        out.iloc[a:b, j] = np.exp(path)
    return out

def shuffle_time(C, seed=7):
    """Control 1: each stock's daily returns randomly re-ordered (kills every time pattern, keeps the distribution)."""
    return _rebuild(C, lambda r, rng: rng.permutation(r), seed)

def shift_circular(C, seed=7):
    """Control 2: each stock's returns rotated by its own random offset (keeps each stock's own patterns,
    destroys timing BETWEEN stocks: lead-lag, common market moves)."""
    return _rebuild(C, lambda r, rng: np.roll(r, rng.integers(1, max(len(r), 2))), seed)
