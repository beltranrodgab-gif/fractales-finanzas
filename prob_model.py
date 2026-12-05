"""Probability of profit for System A bargains — shared by the shadow tests and the daily program.

Clues (all known at the signal day's close, same definitions as the backtest):
  rsi     RSI(2)                         hurst   variance-ratio Hurst (100 days, lag 10)
  ou      snap-back score                frac    snap-back ÷ fractal spreading speed
  kappa   spring strength                vol_d   20-day std of daily returns
  ret5 / ret21 / ret252  returns         ldv     log(20-day average $volume + 1)
  vix     yesterday's VIX                age     days in a row with yesterday's VIX > 20
  spy_d200  SPY ÷ its 200-day average − 1
Pressure clues (only used if the pressure test passes): see pressure_features().
"""
import numpy as np, pandas as pd

FEATS = ["rsi", "ou", "frac", "hurst", "kappa", "vol_d", "ret5", "ret21", "ret252", "ldv", "vix", "age", "spy_d200"]
PRESSURE = ["vol_spike", "drop_vol", "updown_vol", "impact", "close_loc", "close_loc5"]
H_DAYS, W_OU, M_AVG = 5, 250, 20

def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def snapback(logp_tail, hurst):
    """Snap-back (Ornstein-Uhlenbeck) scores from the last W_OU + M_AVG + 2 log prices (as fund_v7_shadow.py)."""
    p = np.asarray(logp_tail, float)
    if len(p) < W_OU + M_AVG + 2 or np.isnan(p).any():
        return np.nan, np.nan, np.nan
    p = p[-(W_OU + M_AVG + 2):]
    avg = np.convolve(p, np.ones(M_AVG) / M_AVG, mode="valid")
    d = p[M_AVG - 1:] - avg
    x, y = d[:-1], np.diff(d)
    b = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1); k = -b
    if not (0 < k < 2):
        return np.nan, np.nan, np.nan
    sig = np.std(y - b * x, ddof=1)
    bounce = -d[-1] * (1 - np.exp(-k * H_DAYS))
    ou = bounce / (sig * np.sqrt((1 - np.exp(-2 * k * H_DAYS)) / (2 * k)))
    frac = bounce / (sig * H_DAYS ** hurst) if np.isfinite(hurst) else np.nan
    return ou, frac, k

def stock_clues(df):
    """Per-stock clues at the last row of an OHLCV frame (Close, Volume needed; High/Low for pressure)."""
    c, v = df.Close.astype(float), df.Volume.astype(float)
    lp = np.log(c); lr = lp.diff()
    hurst = float((0.5 * np.log(lp.diff(10).rolling(100).var() / (10 * lr.rolling(100).var())) / np.log(10) + 0.5).clip(0, 1).iloc[-1])
    ou, frac, k = snapback(lp.values, hurst)
    out = dict(rsi=float(rsi(c).iloc[-1]), ou=ou, frac=frac, hurst=hurst, kappa=k,
               vol_d=float(c.pct_change().rolling(20).std().iloc[-1]),
               ret5=float(c.iloc[-1] / c.iloc[-6] - 1), ret21=float(c.iloc[-1] / c.iloc[-22] - 1),
               ret252=float(c.iloc[-1] / c.iloc[-253] - 1) if len(c) > 253 else np.nan,
               ldv=float(np.log((c * v).rolling(20).mean().iloc[-1] + 1)))
    if {"High", "Low"} <= set(df.columns):
        out.update(pressure_features(df))
    return out

def pressure_features(df):
    """Buying/selling pressure at the last row: volume vs normal, and how far price moved per unit of volume."""
    c, h, l, v = (df[k].astype(float) for k in ["Close", "High", "Low", "Volume"])
    v50 = v.rolling(50).mean()
    r = c.pct_change()
    up = v.where(r > 0, 0).rolling(20).sum(); dn = v.where(r < 0, 0).rolling(20).sum()
    rng = (h - l).replace(0, np.nan)
    loc = ((c - l) / rng).clip(0, 1)
    dvol5 = (c * v).rolling(5).sum(); dvol50 = (c * v).rolling(50).mean() * 5
    return dict(vol_spike=float(v.iloc[-1] / v50.iloc[-1]), drop_vol=float(v.iloc[-5:].mean() / v50.iloc[-1]),
                updown_vol=float(up.iloc[-1] / dn.iloc[-1]) if dn.iloc[-1] > 0 else np.nan,
                impact=float(abs(c.iloc[-1] / c.iloc[-6] - 1) / (dvol5.iloc[-1] / dvol50.iloc[-1])),
                close_loc=float(loc.iloc[-1]), close_loc5=float(loc.iloc[-5:].mean()))

def market_clues(vix, spy, day):
    """vix, age and spy_d200 for a signal on `day` (vix = daily VIX closes, spy = SPY closes)."""
    vix_y = vix.shift(1).reindex(spy.index, method="ffill")
    hi = (vix_y > 20).astype(int)
    age = hi.groupby((hi == 0).cumsum()).cumsum()
    return dict(vix=float(vix_y.loc[day]), age=float(age.loc[day]),
                spy_d200=float(spy.loc[day] / spy.rolling(200).mean().loc[day] - 1))

def predict(model, X):
    """P(profit) from a saved model bundle: dict(model, feats, med, lo, hi)."""
    Z = X[model["feats"]].astype(float).fillna(model["med"]).clip(model["lo"], model["hi"], axis=1)
    return model["model"].predict_proba(Z)[:, 1]

def size(p, base=0.05):
    """Position size by probability: 2.5% at ≤ 57.5%, 5% at 65%, 7.5% at ≥ 72.5% (times the engine's A weight)."""
    return base * np.clip((np.asarray(p) - 0.50) / 0.15, 0.5, 1.5)
