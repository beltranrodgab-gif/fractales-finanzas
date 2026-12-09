"""Point-in-time observation store for the Fundamental Intelligence Layer.

Every observation is one row:
  cik, ticker, metric, value, period_end, published (date the market could first know it), retrieved,
  source, reliability (0-1, how trustworthy the source/field is), confidence (0-1, how sure the mapping/parsing is)

`as_of(store, cik, day)` returns only rows with published < day (strictly before: a filing accepted during day d is
usable from d+1's close at the earliest, so signals at d's close never see it). Nothing else in the layer reads the
store directly, so look-ahead is impossible by construction.
"""
import numpy as np, pandas as pd

COLUMNS = ["cik", "ticker", "metric", "value", "period_end", "published", "retrieved", "source", "reliability", "confidence"]


def empty():
    return pd.DataFrame({c: pd.Series(dtype="float64" if c in ("value", "reliability", "confidence") else "object") for c in COLUMNS})


def validate(df):
    """Raise if the store breaks the schema (missing columns, publication before period end for statement facts)."""
    miss = [c for c in COLUMNS if c not in df]
    if miss:
        raise ValueError(f"store missing columns {miss}")
    pub, pe = pd.to_datetime(df.published), pd.to_datetime(df.period_end, errors="coerce")
    bad = pe.notna() & (pub < pe)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} observations published before their period end")
    return True


def as_of(store, cik, day):
    """All observations for one company known strictly before `day`."""
    s = store[store.cik == cik]
    return s[pd.to_datetime(s.published) < pd.Timestamp(day)]


def latest(obs, metric, max_age_days=None, day=None):
    """Most recently published value of a metric (latest period_end among them); NaN if none or too old."""
    o = obs[obs.metric == metric]
    if not len(o):
        return np.nan
    o = o.sort_values(["period_end", "published"])
    if max_age_days is not None and day is not None:
        pe = pd.to_datetime(o.period_end.iloc[-1])
        if pd.notna(pe) and (pd.Timestamp(day) - pe).days > max_age_days:
            return np.nan
    return float(o.value.iloc[-1])
