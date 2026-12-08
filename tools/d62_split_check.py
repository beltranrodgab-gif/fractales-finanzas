"""Second diagnostic for TRIALS.md row 62 (not a new trial; nothing is tuned): do trial 62's short profits come from
REVERSE-SPLIT ADJUSTMENT? Prices in the cache are split-adjusted, so after e.g. a 1-for-50 reverse split every EARLIER
price is multiplied by 50: a stock that really traded at $0.20 looks like $10 and passes the 'price > $5' filter, and
the later reverse split (a sign of continued collapse) leaks future information into the universe.

For every trade: actual price on the signal day = adjusted close × Π(split ratios dated after the signal) (Yahoo split
ratio = new shares per old share, so a 1-for-50 reverse split is 0.02). Flags trades whose ACTUAL price was below $5,
and trades with a reverse split within 12 months after the signal; compares their results with the rest.
  PYTHONPATH=. python tools/d62_split_check.py     (needs network for split histories; price cache built if missing)
"""
import glob, os, subprocess, sys, io, contextlib, warnings, time
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if not glob.glob("data_cache/fund2_*.pkl"):
    subprocess.run([sys.executable, "tools/build_price_cache.py"], check=True)
import yfinance as yf
from system_d.data import load_config, load_prices
pd.set_option("display.width", 220)

T = pd.read_csv("out/system_d_trades_neutral_aw.csv", parse_dates=["signal", "entry", "exit"])
C, _ = load_prices(start=load_config()["data"]["start"])
f = "data_cache/splits_d62.pkl"
SPL = pd.read_pickle(f) if os.path.exists(f) else {}
todo = [t for t in T.stock.unique() if t not in SPL]
print(f"{T.stock.nunique()} traded stocks, fetching split histories for {len(todo)}", flush=True)
for k, t in enumerate(todo):
    for attempt in range(3):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                s = yf.Ticker(t).splits
            s.index = pd.to_datetime(s.index).tz_localize(None); SPL[t] = s[s > 0]; break
        except Exception:
            time.sleep(2 * (attempt + 1))
    if k % 200 == 199:
        pd.to_pickle(SPL, f); print(f"  {k + 1}/{len(todo)}", flush=True)
pd.to_pickle(SPL, f)
missing = [t for t in T.stock.unique() if t not in SPL]
print(f"split histories: {len(SPL)} fetched, {len(missing)} failed (excluded from the flags, kept as 'unknown')")

rows = []
for r in T.itertuples():
    s = SPL.get(r.stock)
    adj = C.at[r.signal, r.stock] if r.stock in C.columns else np.nan
    if s is None:
        rows.append(dict(actual_price=np.nan, reverse_within_12m=np.nan, n_splits_after=np.nan)); continue
    after = s[s.index > r.signal]
    rows.append(dict(actual_price=adj * after.prod() if len(after) else adj,
                     reverse_within_12m=float(((after < 1) & (after.index <= r.signal + pd.Timedelta(days=365))).any()),
                     n_splits_after=len(after)))
X = pd.concat([T.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
X["period"] = np.where(X.signal.dt.year >= 2013, "2013-now", "2003-12")
X["really_under_5"] = (X.actual_price < 5).astype(float).where(X.actual_price.notna())
X.to_csv("out/d62_split_check.csv", index=False)

def ci(x, sig):
    if len(x) < 5:
        return np.nan, np.nan, np.nan
    g = pd.DataFrame({"x": x.values, "s": sig.values}).groupby("s").x.agg(["sum", "count"])
    ix = np.random.default_rng(7).integers(0, len(g), (2000, len(g)))
    b = g["sum"].values[ix].sum(1) / g["count"].values[ix].sum(1)
    return x.mean(), np.quantile(b, .025), np.quantile(b, .975)

print("\n=== Trades by side and period: share that were REALLY under $5 / had a reverse split within 12 months ===")
g = X.groupby(["period", "side"])
print(pd.DataFrame({"trades": g.size(), "really_under_5": g.really_under_5.mean(), "reverse_split_12m": g.reverse_within_12m.mean(),
                    "unknown_split_history": g.actual_price.apply(lambda s: s.isna().mean())}).round(3).to_string())

print("\n=== Mean net per trade [95% CI by signal day]: flagged vs clean ===")
for (p, sd), d in X.groupby(["period", "side"]):
    for lab, m in [("really under $5", d.really_under_5 == 1), ("reverse split ≤ 12m", d.reverse_within_12m == 1),
                   ("CLEAN (≥ $5 actual, no reverse split ≤ 12m)", (d.really_under_5 == 0) & (d.reverse_within_12m == 0))]:
        mu, lo, hi = ci(d.net[m], d.signal[m])
        print(f"{p} {sd:5s} {lab:45s} n={int(m.sum()):5d}  {mu:+.3%} [{lo:+.3%}, {hi:+.3%}]")

print("\n=== 2013-now shorts by year: share flagged and clean-trade mean ===")
sh = X[(X.side == "short") & (X.period == "2013-now")]
print(sh.groupby(sh.signal.dt.year).apply(lambda d: pd.Series({
    "shorts": len(d), "really_under_5": d.really_under_5.mean(), "reverse_12m": d.reverse_within_12m.mean(),
    "mean_net_all": d.net.mean(), "mean_net_clean": d.net[(d.really_under_5 == 0) & (d.reverse_within_12m == 0)].mean()})).round(3).to_string())
