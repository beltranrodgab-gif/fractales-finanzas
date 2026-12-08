"""Statistics, confidence intervals on the edge, and the overfit flag from the shuffled controls."""
import numpy as np, pandas as pd

def edge_ci(trades, n_boot=2000, seed=7, col="net"):
    """95% bootstrap CI of the mean net return per trade. Trades opened on the same day are resampled together
    (they share the market's move, so they are not independent)."""
    if len(trades) == 0:
        return np.nan, np.nan, np.nan
    g = trades.groupby("signal")[col].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), np.quantile(boots, 0.025), np.quantile(boots, 0.975)

def series_stats(r):
    """Annual return, Sharpe (the long/short book is self-financing, so its P&L is already an excess return), max drawdown."""
    r = r.dropna()
    if len(r) == 0 or r.std() == 0:
        return dict(ann_return=np.nan, sharpe=np.nan, max_drawdown=np.nan)
    eq = (1 + r).cumprod()
    return dict(ann_return=eq.iloc[-1] ** (252 / len(r)) - 1, sharpe=r.mean() / r.std() * np.sqrt(252),
                max_drawdown=(eq / eq.cummax() - 1).min())

def report(trades, pnl, periods, n_boot=2000, seed=7, label=""):
    rows = []
    for a, b in periods:
        t = trades[(trades.signal >= a) & (trades.signal <= f"{b}-12-31")] if len(trades) else trades
        mean, lo, hi = edge_ci(t, n_boot, seed)
        rows.append(dict(run=label, period=f"{a}-{b}", trades=len(t), win_rate=(t.net > 0).mean() if len(t) else np.nan,
                         ev_per_trade=mean, ev_ci_low=lo, ev_ci_high=hi,
                         long_share=(t.side == "long").mean() if len(t) else np.nan, **series_stats(pnl[a:b])))
    return pd.DataFrame(rows)

def overfit_flag(control_report, sharpe_max=0.3):
    """True if a shuffled control still shows an edge: Sharpe ≥ 0.3 or EV lower bound > 0 in any period."""
    r = control_report
    return bool(((r.sharpe >= sharpe_max) | (r.ev_ci_low > 0)).any())

def diff_ci(real, ctrl, n_boot=2000, seed=7, col="net"):
    """Real minus control mean net per trade, with a 95% bootstrap CI (TRIALS.md row 62). Each side's trades are
    resampled by signal day, independently of the other side. Returns (diff, low, high)."""
    if len(real) == 0 or len(ctrl) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    def boots(t):
        g = t.groupby("signal")[col].agg(["sum", "count"]); s, c = g["sum"].values, g["count"].values
        idx = rng.integers(0, len(g), (n_boot, len(g)))
        return s.sum() / c.sum(), s[idx].sum(1) / c[idx].sum(1)
    m1, b1 = boots(real); m2, b2 = boots(ctrl)
    d = b1 - b2
    return m1 - m2, np.quantile(d, 0.025), np.quantile(d, 0.975)

def beats_control(real_trades, real_rep, ctrl_trades, ctrl_rep, periods, n_boot=2000, seed=7):
    """Row 62 rule (c) for one control, per period: CI lower bound of (real − control) > 0 AND real Sharpe > control's."""
    rows = []
    for a, b in periods:
        sel = lambda t: t[(t.signal >= a) & (t.signal <= f"{b}-12-31")] if len(t) else t
        d, lo, hi = diff_ci(sel(real_trades), sel(ctrl_trades), n_boot, seed)
        rs = real_rep.set_index("period").loc[f"{a}-{b}", "sharpe"]; cs = ctrl_rep.set_index("period").loc[f"{a}-{b}", "sharpe"]
        rows.append(dict(period=f"{a}-{b}", diff=d, diff_ci_low=lo, diff_ci_high=hi, real_sharpe=rs, control_sharpe=cs,
                         passed=bool(lo > 0 and rs > cs)))
    return pd.DataFrame(rows)
