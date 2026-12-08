"""D-neutral + awareness (TRIALS.md row 62): make survivorship drift unable to pay.

* market hedge: market = equal-weight average daily log return of the universe's stocks, built from the same
  price set (so each shuffled control gets its own market); each January every stock's beta to it is fitted
  on the past `window` days (>= `min_obs` days with data, clipped to `clip`). Hedged return = r - beta * m.
* relative target: a stock's hedged h-day return minus that day's MEDIAN among the candidates (training only).
* awareness context: market-wide stress readings (lagged), and their products with a stock's own features,
  so the model can learn that a pattern pays more (or less) in fear. The protection switch blocks new trades.
"""
import warnings
import numpy as np, pandas as pd

AW_INTERACT = ["ret1z", "ret5z", "ret20z", "dist20z", "trend_sig", "revert_sig", "leadlag", "mkt_corr", "logvol"]
AW_FEATS = ["aw_comp", "aw_vixz"] + [f"aw_x_{k}" for k in AW_INTERACT]

def market_return(Rv, uni):
    """(T,) equal-weight average daily log return of the stocks in the universe that day (0 if none)."""
    x = np.where(uni & np.isfinite(Rv), Rv, np.nan)
    n = np.isfinite(x).sum(1)
    s = np.nansum(x, 1)
    return np.where(n > 0, s / np.maximum(n, 1), 0.0)

def yearly_betas(Rv, M, years, window=250, min_obs=150, clip=(0.0, 2.5)):
    """(T × N) beta of each stock to M, refit each January on the past `window` days only (NaN = no beta)."""
    T, N = Rv.shape
    B = np.full((T, N), np.nan)
    for y in np.unique(years):
        rows = np.where(years == y)[0]; s = rows[0]
        if s < min_obs:
            continue
        r = Rv[max(0, s - window):s]; m = M[max(0, s - window):s][:, None]
        ok = np.isfinite(r) & np.isfinite(m)
        n = ok.sum(0)
        mm = np.where(ok, m, np.nan); rr = np.where(ok, r, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dm = mm - np.nanmean(mm, 0); dr = rr - np.nanmean(rr, 0)
            b = np.nansum(dm * dr, 0) / np.nansum(dm * dm, 0)
        b = np.where((n >= min_obs) & np.isfinite(b), np.clip(b, *clip), np.nan)
        B[rows] = b
    return B

def hedged(Rv, M, B):
    """Hedged daily returns (NaN where the stock has no beta) and their cumulative log path (for trade P&L)."""
    E = Rv - B * M[:, None]
    LE = np.where(np.isfinite(E), E, 0.0).cumsum(0)
    return E, LE

def relative(fwd, day):
    """Each row's outcome minus the median outcome of all rows with the same signal day."""
    med = pd.Series(fwd).groupby(day).transform("median").values
    return fwd - med

def awareness_features(feats, comp, vixz):
    """Add the awareness columns to a dict of (T × N) feature arrays. comp, vixz: (T,) arrays, already lagged."""
    c = np.nan_to_num(comp, nan=0.0)[:, None]                     # missing early history → neutral reading
    shape = next(iter(feats.values())).shape
    feats["aw_comp"] = np.broadcast_to(c, shape).astype(np.float32)
    feats["aw_vixz"] = np.broadcast_to(np.nan_to_num(vixz, nan=0.0)[:, None], shape).astype(np.float32)
    for k in AW_INTERACT:
        feats[f"aw_x_{k}"] = (c * feats[k]).astype(np.float32)
    return feats

def awareness_columns(col, comp, vixz, rt):
    """awareness_features evaluated only at candidate rows rt. col(k): feature k at the candidates."""
    c = np.nan_to_num(comp, nan=0.0)[rt]
    out = {"aw_comp": c.astype(np.float32), "aw_vixz": np.nan_to_num(vixz, nan=0.0)[rt].astype(np.float32)}
    for k in AW_INTERACT:
        out[f"aw_x_{k}"] = (c * col(k)).astype(np.float32)
    return out

def load_awareness(dates, spy_close):
    """Composite stress z, VIX past-only z and the protection switch on `dates`, each lagged one extra day
    (the awareness inputs already include their publication delays). Needs network (Yahoo, FRED, EPU, GPR)."""
    import awareness_data as AD, awareness_engine as AE, fractal_layer as FL
    spy = spy_close.reindex(dates).ffill()
    lr = np.log(spy).diff()
    RAW = AD.build(dates)
    FR = FL.market_layer(lr.dropna()).reindex(dates)
    _, comp, _, _, prot, _ = AE.build(RAW, FR, spy)
    vixz = AE.zscore_past(RAW["vix"].astype(float)).clip(-5, 5)
    out = pd.DataFrame({"comp": comp, "vixz": vixz, "protect": prot}, index=dates).shift(1)
    out["protect"] = out["protect"].fillna(0).astype(bool)
    return out
