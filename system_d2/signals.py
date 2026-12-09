"""System D v2 signals (TRIALS.md row 84). Pure functions on arrays; every value at month-end m uses data up to m only.

Published recipes, nothing tuned:
  RESMOM  Blitz, Huij & Martens (2011): 36-month regression on the market, residual 12-1 return ÷ its own std
  STR     Jegadeesh (1990), Lehmann (1990): minus the latest month's return
  LOWVOL  Blitz & van Vliet (2007): minus the std of the past 156 weekly returns (≥ 104)
"""
import numpy as np, pandas as pd


def month_end_index(dates):
    """Positions of the last trading day of each calendar month in `dates` (a DatetimeIndex)."""
    s = pd.Series(np.arange(len(dates)), index=dates)
    return s.groupby([dates.year, dates.month]).max().values


def period_returns(C, idx, fill=5):
    """Simple returns between consecutive rows `idx` of the price frame C (closes forward-filled up to `fill` days,
    so a missing last day of the month uses the latest close of that week). NaN where either end is unknown."""
    P = C.ffill(limit=fill).iloc[idx]
    return P.pct_change(fill_method=None)


def week_end_index(dates):
    """Positions of the last trading day of each Friday-ending week."""
    s = pd.Series(np.arange(len(dates)), index=dates)
    return s.groupby(dates.to_period("W-FRI")).max().values


def resmom(rm, mkt, m, window=36, skip=1, form=11):
    """Residual momentum at month position m. rm: (months × N) stock returns, mkt: (months,) market returns.
    Regression on months m-35..m (all 36 required); score = sum(e[m-11..m-1]) / std(e[m-11..m-1])."""
    if m - window + 1 < 0:
        return np.full(rm.shape[1], np.nan)
    Y = rm[m - window + 1:m + 1]; x = mkt[m - window + 1:m + 1]
    ok = np.isfinite(Y).all(0) & np.isfinite(x).all()
    out = np.full(rm.shape[1], np.nan)
    if not ok.any():
        return out
    Y = Y[:, ok]; xm = x - x.mean()
    b = (xm[:, None] * (Y - Y.mean(0))).sum(0) / (xm ** 2).sum()
    a = Y.mean(0) - b * x.mean()
    E = Y - a - np.outer(x, b)
    seg = E[window - 1 - skip - form + 1:window - skip]                  # months m-11 .. m-1
    sd = seg.std(0, ddof=1)
    out[ok] = np.where(sd > 0, seg.sum(0) / np.where(sd > 0, sd, 1), np.nan)
    return out


def lowvol(rw, w, n=156, min_n=104):
    """Minus the std of the past n weekly returns ending at week position w (needs min_n valid)."""
    seg = rw[max(0, w - n + 1):w + 1]
    cnt = np.isfinite(seg).sum(0)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(seg, axis=0, ddof=1)
    return np.where(cnt >= min_n, -sd, np.nan)


def sector_pct(x, groups):
    """Percentile rank (0-1, average ties) of x within each group; NaN stays NaN. groups: array of labels."""
    s = pd.Series(x)
    return s.groupby(np.asarray(groups)).rank(pct=True).values


def composite(signals, groups):
    """Row 84: mean of the within-sector percentile ranks of the signals (all required), re-ranked within sector."""
    R = np.vstack([sector_pct(s, groups) for s in signals])
    c = np.where(np.isfinite(R).all(0), R.mean(0), np.nan)
    return sector_pct(c, groups)


def betas(r, rs, min_n=150, shrink=0.6):
    """Each column's beta to rs over the rows given (NaN rows skipped per stock), shrunk shrink·β + (1-shrink)·1
    (Frazzini & Pedersen 2014). r: (days × N), rs: (days,)."""
    ok = np.isfinite(r) & np.isfinite(rs)[:, None]
    n = ok.sum(0)
    X = np.where(ok, rs[:, None], 0.0); Y = np.where(ok, r, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = X.sum(0) / n, Y.sum(0) / n
        cov = (np.where(ok, (X - mx) * (Y - my), 0)).sum(0)
        var = (np.where(ok, (X - mx) ** 2, 0)).sum(0)
        b = cov / var
    b = shrink * b + (1 - shrink)
    return np.where((n >= min_n) & np.isfinite(b), b, np.nan)
