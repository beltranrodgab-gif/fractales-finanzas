"""Walk-forward portfolio simulation with realistic costs.

Signal at day t's close → trade at day t+1's close (no look-ahead) → exit at the close of day t+1+h.
Costs per side: commission + half-spread (by 20-day dollar volume) + slippage; shorts pay borrow daily.
Weights are fractions of equity fixed at entry. Every trade is logged.
"""
import numpy as np, pandas as pd
from .portfolio import position_weight, select

def run_backtest(cands, close, dates, horizon_of_year, cluster_of_year, corr_of_year, cfg, names=None):
    """cands: DataFrame with columns t, i, side, ev, sigma, cost_side (signals already above the EV threshold,
    for the horizon in force that year). close: (T × N) prices. Returns (trade log DataFrame, daily P&L Series)."""
    T, N = close.shape
    C = pd.DataFrame(close).ffill().values                                  # a delisted stock exits at its last price
    borrow = cfg["costs"]["borrow_annual"] / 252
    open_, trades = [], []
    cur_year, clus, corr = None, None, None
    for t, grp in cands.groupby("t", sort=True):
        y = dates[t].year
        h = horizon_of_year(y)
        entry = t + 1; exit_ = entry + h
        if exit_ >= T:
            break
        if y != cur_year:
            cur_year, clus, corr = y, cluster_of_year(y), corr_of_year(y)
        open_ = [x for x in open_ if x["exit"] > entry]
        g = grp.sort_values("ev", ascending=False)
        lst = [dict(i=int(r.i), side=int(r.side), ev=float(r.ev), w=float(position_weight(r.sigma, h, cfg)), cost=float(r.cost_side))
               for r in g.itertuples()]
        for c in select(lst, open_, clus, corr, cfg):
            if not (np.isfinite(C[entry, c["i"]]) and C[entry, c["i"]] > 0):
                continue
            c.update(entry=entry, exit=exit_, h=h, t=t); open_.append(c); trades.append(c)
    pnl = np.zeros(T); rows = []
    for c in trades:
        i, s, w, e, x = c["i"], c["side"], c["w"], c["entry"], c["exit"]
        p = C[e:x + 1, i]
        daily = s * (p[1:] / p[:-1] - 1)
        if s < 0:
            daily = daily - borrow
        pnl[e + 1:x + 1] += w * daily
        pnl[e] -= w * c["cost"]; pnl[x] -= w * c["cost"]
        gross = s * (p[-1] / p[0] - 1)
        net = gross - 2 * c["cost"] - (borrow * c["h"] if s < 0 else 0.0)
        rows.append(dict(signal=dates[c["t"]], entry=dates[e], exit=dates[x], stock=names[i] if names is not None else i,
                         side="long" if s > 0 else "short", h=c["h"], weight=w, ev_pred=c["ev"], gross=gross, net=net))
    return pd.DataFrame(rows), pd.Series(pnl, index=dates)
