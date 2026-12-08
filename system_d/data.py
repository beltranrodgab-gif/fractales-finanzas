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

def load_prices(cache="data_cache", start="1998-01-01", ever_tradable=None):
    """Closes and 20-day average dollar volume (as cached) as (dates × tickers) float64 DataFrames on SPY's trading days.
    ever_tradable=(min_price, min_dollar_volume): keep only stocks that pass both on at least one day since `start`
    (stocks that never do can never be traded; used for the large Tiingo set to save memory)."""
    closes, dvols = {}, {}
    for f in sorted(glob.glob(f"{cache}/fund2_*.pkl")):
        _, cl, dv = pd.read_pickle(f)
        if ever_tradable is not None:
            mp, md, mx = (tuple(ever_tradable) + (np.inf,))[:3]
            keep = [t for t in cl if ((cl[t][start:] > mp) & (dv[t].reindex(cl[t].index)[start:] > md)
                                      & (dv[t].reindex(cl[t].index)[start:] < mx)).any()]
            cl = {t: cl[t] for t in keep}; dv = {t: dv[t] for t in keep}
        closes.update(cl); dvols.update(dv)
    _, spy, _ = pd.read_pickle(sorted(glob.glob(f"{cache}/market_*.pkl"))[-1])
    dates = spy.index[spy.index >= start]
    C = pd.DataFrame(closes).reindex(dates).astype("float64")
    DV = pd.DataFrame(dvols).reindex(dates)[C.columns].astype("float64")
    C = C.where(C > 0)
    return C, DV

def universe(C, DV, cfg):
    """Point-in-time tradable mask: price, 20-day average dollar volume, enough history (all known at day t)."""
    d = cfg["data"]
    hist = C.notna().cumsum()
    return (C > d["min_price"]) & (DV > d["min_dollar_volume"]) & (hist > d["min_history"])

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
