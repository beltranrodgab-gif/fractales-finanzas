"""Diagnostic for TRIALS.md row 62 (not a new trial: no rule is chosen or tuned here). Where did the 2013–now profits,
mostly SHORTS, come from? Rebuilds every logged trade from the same prices and splits its hedged return into
  stock part  = the stock's own move (what an unhedged position earns)
  hedge part  = −beta × the equal-weight survivor market (the hedge leg row 62 used)
and reprices each trade with a TRADABLE hedge: beta to SPY (past 250 days, refit each January, same method) × SPY.

  PYTHONPATH=. python tools/d62_short_check.py      (needs data_cache/fund2_*.pkl and market_*.pkl; builds them if missing)
"""
import glob, os, subprocess, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if not glob.glob("data_cache/fund2_*.pkl"):
    subprocess.run([sys.executable, "tools/build_price_cache.py"], check=True)
from system_d.data import load_config, load_prices, universe
from system_d.neutral import market_return, yearly_betas
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)

cfg = load_config(); nc = cfg["neutral"]
C, DV = load_prices(start=cfg["data"]["start"])
dates = C.index; years = dates.year.values
lc = np.log(C.values); Rv = np.diff(lc, axis=0, prepend=np.nan)
uni = universe(C, DV, cfg).values
MKT = market_return(Rv, uni)
B = yearly_betas(Rv, MKT, years, nc["beta_window"], nc["beta_min_obs"], tuple(nc["beta_clip"]))
_, spy, _ = pd.read_pickle(sorted(glob.glob("data_cache/market_*.pkl"))[-1])
spy_l = np.log(spy.Close.squeeze().reindex(dates).ffill().values); SPYR = np.diff(spy_l, prepend=np.nan)
BS = yearly_betas(Rv, np.nan_to_num(SPYR), years, nc["beta_window"], nc["beta_min_obs"], tuple(nc["beta_clip"]))
col = {t: i for i, t in enumerate(C.columns)}; pos = {d: i for i, d in enumerate(dates)}

T = pd.read_csv("out/system_d_trades_neutral_aw.csv", parse_dates=["signal", "entry", "exit"])
rows = []
for r in T.itertuples():
    i = col[r.stock]; e, x = pos[r.entry], pos[r.exit]; s = 1 if r.side == "long" else -1
    d = slice(e + 1, x + 1)
    stock_log = np.nansum(Rv[d, i]); mkt_hedge_log = np.nansum(B[d, i] * MKT[d]); spy_hedge_log = np.nansum(BS[d, i] * SPYR[d])
    hedged = np.expm1(stock_log - mkt_hedge_log)                       # what row 62's backtest traded
    stock = np.expm1(stock_log)
    rows.append(dict(signal=r.signal, year=r.signal.year, side=r.side, h=r.h, logged_gross=r.gross,
                     rebuilt_gross=s * hedged, beta_mkt=B[e, i], beta_spy=BS[e, i],
                     mkt_20d=np.expm1(np.nansum(MKT[d])), spy_20d=np.expm1(np.nansum(SPYR[d])),
                     stock_part=s * stock, hedge_part=s * hedged - s * stock,
                     spy_hedged=s * np.expm1(stock_log - spy_hedge_log), cost=r.gross - r.net))
X = pd.DataFrame(rows)
X["period"] = np.where(X.year >= 2013, "2013-now", "2003-12")
X["spy_hedged_net"] = X.spy_hedged - X.cost
X.to_csv("out/d62_short_check.csv", index=False)

err = (X.rebuilt_gross - X.logged_gross).abs()
print(f"rebuild check: {len(X):,} trades, median |rebuilt − logged| = {err.median():.2e}, 99th pct {err.quantile(.99):.2e}"
      f" → {'MATCHES the backtest' if err.quantile(.99) < 1e-3 else 'DOES NOT MATCH — read with care'}")

print("\n=== Where each trade's return came from (means per trade; net = after row 62's costs) ===")
g = X.groupby(["period", "side"])
print(pd.DataFrame({"trades": g.size(), "row62_net": g.apply(lambda d: (d.logged_gross - d.cost).mean()),
                    "stock_part": g.stock_part.mean(), "hedge_part": g.hedge_part.mean(),
                    "SPY_hedged_net": g.spy_hedged_net.mean(), "SPY_hedged_median": g.spy_hedged_net.median(),
                    "beta_to_mkt": g.beta_mkt.mean(), "beta_to_SPY": g.beta_spy.mean(),
                    "mkt_20d": g.mkt_20d.mean(), "SPY_20d": g.spy_20d.mean()}).round(4).to_string())

print("\n=== Shorts by year ===")
sh = X[X.side == "short"].groupby("year")
print(pd.DataFrame({"shorts": sh.size(), "row62_net": sh.apply(lambda d: (d.logged_gross - d.cost).mean()),
                    "stock_part": sh.stock_part.mean(), "hedge_part": sh.hedge_part.mean(), "SPY_hedged_net": sh.spy_hedged_net.mean(),
                    "beta_to_mkt": sh.beta_mkt.mean(), "mkt_20d": sh.mkt_20d.mean(), "SPY_20d": sh.spy_20d.mean()}).round(4).to_string())

print("\n=== Survivor equal-weight market vs SPY, per year (the hedge's underlying) ===")
yr = pd.DataFrame({"survivor_mkt": MKT, "spy": np.nan_to_num(SPYR)}, index=dates).groupby(years).sum().apply(np.expm1)
print(yr.loc[2003:].round(3).T.to_string())

def edge(x):
    x = x.dropna(); g_ = x.groupby(X.loc[x.index, "signal"]).agg(["sum", "count"]); rng = np.random.default_rng(7)
    ix = rng.integers(0, len(g_), (2000, len(g_))); b = g_["sum"].values[ix].sum(1) / g_["count"].values[ix].sum(1)
    return x.mean(), np.quantile(b, .025), np.quantile(b, .975)
print("\n=== Same trades with a tradable SPY hedge: mean net per trade [95% CI, resampled by signal day] ===")
for (p, sd), d in X.groupby(["period", "side"]):
    m, lo, hi = edge(d.spy_hedged_net); print(f"{p} {sd:5s}: {m:+.3%} [{lo:+.3%}, {hi:+.3%}]  ({len(d)} trades)")
for p, d in X.groupby("period"):
    m, lo, hi = edge(d.spy_hedged_net); print(f"{p} all  : {m:+.3%} [{lo:+.3%}, {hi:+.3%}]  ({len(d)} trades)")
