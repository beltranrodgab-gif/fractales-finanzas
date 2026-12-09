"""Statistics and pass/fail checks for TRIALS.md rows 84-85."""
import numpy as np, pandas as pd

PERIODS = [("2004-2012", "2004-01-01", "2012-12-31"), ("2013-now", "2013-01-01", "2100-01-01")]


def monthly(r):
    return (1 + r).groupby([r.index.year, r.index.month]).prod() - 1


def boot_ci(x, n=10_000, seed=0, q=(0.025, 0.975)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return tuple(np.quantile(m, q))


def stats(r, a, b, fund=None):
    r = r[(r.index >= a) & (r.index <= b)]
    if len(r) < 20:
        return {}
    eq = (1 + r).cumprod()
    mo = monthly(r)
    lo, hi = boot_ci(mo.values)
    out = dict(days=len(r), ann_ret=float(eq.iloc[-1] ** (252 / len(r)) - 1), vol=float(r.std() * np.sqrt(252)),
               sharpe=float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
               max_dd=float((eq / eq.cummax() - 1).min()), mo_mean=float(mo.mean()), mo_ci_low=lo, mo_ci_high=hi)
    if fund is not None:
        j = pd.concat([r, fund], axis=1, join="inner").dropna()
        out["corr_fund"] = float(j.iloc[:, 0].corr(j.iloc[:, 1]))
    return out


def verdict84(real, placebo_sharpes, shuffles):
    """real: stats dict 2013-now; placebo_sharpes: list; shuffles: list of stats dicts 2013-now."""
    p95 = float(np.quantile(placebo_sharpes, 0.95))
    checks = {
        "sharpe >= 0.7": real["sharpe"] >= 0.7,
        "monthly CI low > 0": real["mo_ci_low"] > 0,
        "max DD >= -25%": real["max_dd"] >= -0.25,
        "corr with fund < 0.3": real["corr_fund"] < 0.3,
        f"sharpe > placebo p95 ({p95:.2f})": real["sharpe"] > p95,
        "time-shuffles show no edge": all((s["sharpe"] < 0.3) and (s["mo_ci_low"] <= 0) for s in shuffles),
    }
    return checks, all(checks.values())


def filter_diff(tr, n=10_000, seed=0):
    """tr: trades with columns net, drop (bool), month. Kept mean − dropped mean and month-clustered bootstrap CI."""
    d = float(tr.net[~tr["drop"]].mean() - tr.net[tr["drop"]].mean())
    months = tr.month.unique(); rng = np.random.default_rng(seed)
    g = {m: x for m, x in tr.groupby("month")}
    sums = {m: (x.net[~x["drop"]].sum(), (~x["drop"]).sum(), x.net[x["drop"]].sum(), x["drop"].sum()) for m, x in g.items()}
    A = np.array([sums[m] for m in months])
    bs = []
    for _ in range(n):
        s = A[rng.integers(0, len(A), len(A))].sum(0)
        bs.append(s[0] / s[1] - s[2] / s[3] if s[1] and s[3] else np.nan)
    lo, hi = np.nanquantile(bs, [0.025, 0.975])
    return d, float(lo), float(hi)
