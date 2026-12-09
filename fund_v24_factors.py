"""TRIALS.md rows 72–74 (rules written before results): monthly value + profitability book (SEC XBRL), monthly
low-volatility (beta-neutral) book, and System A hedged with SPY — all on the Tiingo survivorship-free set.

  SEC_USER_AGENT="name email" PYTHONPATH=. python fund_v24_factors.py download   # SEC company facts → data_cache/sec_facts.pkl
  PYTHONPATH=. python fund_v24_factors.py run                                     # rows 72–74 → out/v24_*.csv
"""
import os, sys, glob, time
import numpy as np, pandas as pd

CACHE = "data_cache"; TI = f"{CACHE}/tiingo_fund2"; START = "2009-01-01"
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

# ------------------------------------------------------------------ data
def load_tiingo():
    """Closes and 20-day $volume for stocks that ever pass price > $5 and $volume > $10M since 2009."""
    cl_all, dv_all = {}, {}
    for f in sorted(glob.glob(f"{TI}/fund2_*.pkl")):
        _, cl, dv = pd.read_pickle(f)
        for t in cl:
            c = cl[t][START:]; d = dv[t].reindex(cl[t].index)[START:]
            if ((c > 5) & (d > 10e6)).any():
                cl_all[t] = c; dv_all[t] = d
    _, spy, _ = pd.read_pickle(sorted(glob.glob(f"{CACHE}/market_*.pkl"))[-1])
    spy = (spy["Close"].squeeze() if isinstance(spy, pd.DataFrame) else spy)
    dates = spy.index[spy.index >= START]
    C = pd.DataFrame(cl_all).reindex(dates).astype("float64"); DV = pd.DataFrame(dv_all).reindex(dates)[C.columns].astype("float64")
    return C.where(C > 0), DV, spy.reindex(dates)

CONCEPTS = {("us-gaap", "StockholdersEquity"): "equity", ("us-gaap", "Assets"): "assets",
            ("us-gaap", "NetIncomeLoss"): "ni", ("dei", "EntityCommonStockSharesOutstanding"): "shares",
            ("us-gaap", "CommonStockSharesOutstanding"): "shares2"}

def download():
    import sec_data as SD
    C, _, _ = load_tiingo()
    base = sorted({t.split("~")[0] for t in C.columns})
    t2c = SD.ticker_ciks(base, out=f"{CACHE}/sec_tickers_tiingo.pkl")
    ciks = sorted({c for c in t2c.values() if c})
    log(f"{len(ciks):,} companies with a current SEC ticker among {len(base):,} Tiingo symbols")
    rows = []
    for n, cik in enumerate(ciks):
        r = SD.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
        if r is None:
            continue
        facts = r.json().get("facts", {})
        for (tax, name), key in CONCEPTS.items():
            units = facts.get(tax, {}).get(name, {}).get("units", {})
            for unit, vals in units.items():
                for v in vals:
                    if v.get("form") not in ("10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F"):
                        continue
                    rows.append((cik, key, v.get("start"), v.get("end"), v.get("val"), v.get("filed"), v.get("fp")))
        if (n + 1) % 500 == 0:
            log(f"{n + 1:,}/{len(ciks):,} companies, {len(rows):,} facts")
    df = pd.DataFrame(rows, columns=["cik", "item", "start", "end", "val", "filed", "fp"])
    for c in ["start", "end", "filed"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df.to_pickle(f"{CACHE}/sec_facts.pkl"); log(f"saved {len(df):,} facts")

def fundamentals_at(F, day):
    """Latest value per company and item with a filing date before `day` (point in time). NI = latest fiscal-year (≈ 1-year duration)."""
    f = F[F.filed < day]
    ni = f[(f.item == "ni") & ((f.end - f.start).dt.days.between(330, 400))]
    out = {}
    for item, g in [("equity", f[f.item == "equity"]), ("assets", f[f.item == "assets"]), ("ni", ni),
                    ("shares", f[f.item.isin(["shares", "shares2"])])]:
        g = g.sort_values(["end", "filed"]).groupby("cik").tail(1)
        out[item] = g.set_index("cik").val
    return pd.DataFrame(out)

# ------------------------------------------------------------------ books
def month_ends(dates):
    s = dates.to_series()
    return dates[s.dt.month != s.shift(-1).dt.month]

def run_book(C, DV, spy, score_at, costs, beta_neutral=False, seed=None):
    """Monthly long/short book. score_at(day_index) → Series of scores (higher = long). Returns daily P&L."""
    dates = C.index; R = C.pct_change().fillna(0.0).values; rs = spy.pct_change().fillna(0.0).values
    me = [dates.get_loc(d) for d in month_ends(dates) if d >= pd.Timestamp("2010-01-01")]
    W = np.zeros(C.shape); pnl = np.zeros(len(dates)); prev = np.zeros(C.shape[1])
    rng = np.random.default_rng(seed) if seed is not None else None
    half = np.where(DV.values >= 50e6, 0.0003, 0.0007) + 0.0001 + 0.0002     # row 58: half-spread + commission + slippage
    for k, t in enumerate(me):
        nxt = me[k + 1] if k + 1 < len(me) else len(dates) - 1
        if t + 1 >= len(dates):
            break
        ok = (C.values[t] > 5) & (DV.values[t] >= 20e6)
        sc = score_at(t).reindex(C.columns).values if rng is None else rng.random(C.shape[1])
        ok &= np.isfinite(sc)
        idx = np.where(ok)[0]
        w = np.zeros(C.shape[1])
        if len(idx) >= 50:
            q = np.argsort(sc[idx]); n = max(int(len(idx) * 0.2), 1)
            lo, hi = idx[q[:n]], idx[q[-n:]]
            wl, ws = 0.5, 0.5
            if beta_neutral:
                b = betas_at(C, spy, t)
                bl, bs = np.nanmean(b[hi]), np.nanmean(b[lo])
                if np.isfinite(bl) and np.isfinite(bs) and bl > 0 and bs > 0:
                    wl, ws = bs / (bl + bs), bl / (bl + bs)                    # wl·bl = ws·bs, wl + ws = 1
            w[hi] = wl / n; w[lo] = -ws / n
        trade = np.abs(w - prev); pnl[t + 1] -= (trade * half[t]).sum()
        W[t + 2:nxt + 2] = w                                                   # enter at close t+1, earn from t+2
        prev = w
    W = W[:len(dates)]
    pnl += (W * R).sum(axis=1) - np.clip(-W, 0, None).sum(axis=1) * costs["borrow_annual"] / 252
    return pd.Series(pnl, index=dates)

_BETA = {}
def betas_at(C, spy, t):
    if t not in _BETA:
        r = C.pct_change().iloc[max(0, t - 251):t + 1]; m = spy.pct_change().iloc[max(0, t - 251):t + 1]
        cov = r.sub(r.mean()).mul(m - m.mean(), axis=0).mean(); _BETA.clear(); _BETA[t] = (cov / m.var()).values
    return _BETA[t]

def evaluate(name, pnl, placebo, fund=None):
    from system_d.validate import series_stats
    rows = []
    for a, b in [("2010", "2012"), ("2013", "2026")]:
        x = pnl[a:b]; mo = (1 + x).groupby(x.index.to_period("M")).prod() - 1
        rng = np.random.default_rng(7); bs = [rng.choice(mo.values, len(mo)).mean() for _ in range(2000)]
        st = series_stats(x)
        pls = [series_stats(p[a:b])["sharpe"] for p in placebo]
        rows.append(dict(book=name, period=f"{a}-{b}", months=len(mo), mean_month=mo.mean(), ci_lo=np.quantile(bs, 0.025),
                         ci_hi=np.quantile(bs, 0.975), placebo_sharpe_95=np.quantile(pls, 0.95) if pls else np.nan,
                         corr_fund=x.corr(fund.reindex(x.index)) if fund is not None else np.nan, **st))
    return pd.DataFrame(rows)

def run():
    C, DV, spy = load_tiingo(); log(f"{C.shape[1]:,} stocks × {C.shape[0]:,} days")
    import tomllib
    costs = tomllib.load(open("system_d/config.toml", "rb"))["costs"]
    T = pd.read_pickle(f"{CACHE}/v23_tiingo.pkl"); fund = T["ret"]; RF = T["RF"]
    out = []
    # ---- row 72: value + profitability
    F = pd.read_pickle(f"{CACHE}/sec_facts.pkl"); t2c = pd.read_pickle(f"{CACHE}/sec_tickers_tiingo.pkl").dropna().astype(int)
    last_piece = {}
    for col in C.columns:                                # the CIK belongs to the CURRENT holder = the latest piece of a symbol
        b = col.split("~")[0]; k = int(col.split("~")[1]) if "~" in col else 0
        if b in t2c.index and (b not in last_piece or k > last_piece[b][1]):
            last_piece[b] = (col, k)
    col2cik = {v[0]: int(t2c[b]) for b, v in last_piece.items()}
    log(f"{len(col2cik):,} price series mapped to SEC companies")
    def fund_score(t):
        day = C.index[t]; fa = fundamentals_at(F, day)
        px = C.iloc[t]; s = pd.Series(col2cik)
        cik = s[s.index.isin(px.index)]
        f = fa.reindex(cik.values); f.index = cik.index
        mcap = px.reindex(f.index) * f.shares
        bm = (f.equity / mcap).where((mcap > 0) & (f.equity > 0))
        roa = (f.ni / f.assets).where(f.assets > 0)
        sc = pd.concat([bm.rank(pct=True), roa.rank(pct=True)], axis=1).mean(axis=1, skipna=False)
        return sc
    p72 = run_book(C, DV, spy, fund_score, costs)
    pl72 = [run_book(C, DV, spy, fund_score, costs, seed=s) for s in range(20)]
    out.append(evaluate("72 value + profitability", p72, pl72, fund)); log("row 72 done")
    # ---- row 73: low volatility, beta-neutral
    vol = C.pct_change().rolling(252, min_periods=200).std()
    p73 = run_book(C, DV, spy, lambda t: -vol.iloc[t], costs, beta_neutral=True)
    pl73 = [run_book(C, DV, spy, lambda t: -vol.iloc[t], costs, beta_neutral=True, seed=s) for s in range(20)]
    out.append(evaluate("73 low volatility (beta-neutral)", p73, pl73, fund)); log("row 73 done")
    E = pd.concat(out, ignore_index=True); E.to_csv("out/v24_books.csv", index=False)
    pd.set_option("display.width", 250); print(E.round(4).to_string(index=False))
    for name, p in [("72", p72), ("73", p73)]:
        r = E[(E.book.str.startswith(name)) & (E.period == "2013-2026")].iloc[0]
        ok = r.ci_lo > 0 and r.sharpe > 0.5 and r.sharpe > r.placebo_sharpe_95
        print(f"Row {name} verdict (2013–now): CI low {r.ci_lo:+.3%} > 0: {r.ci_lo > 0}; Sharpe {r.sharpe:.2f} > 0.5: {r.sharpe > 0.5}; "
              f"> placebo 95th pct {r.placebo_sharpe_95:.2f}: {r.sharpe > r.placebo_sharpe_95} → {'PASS (shadow book)' if ok else 'reject'}")
        for a, b in [("2000", "2012"), ("2013", "2026")]:
            x = fund[a:b] + 0.5 * p.reindex(fund[a:b].index).fillna(0); ex = x - RF.reindex(x.index).fillna(0); eq = (1 + x).cumprod()
            print(f"   info: fund + 0.5 × book {a}-{b}: {eq.iloc[-1] ** (252 / len(x)) - 1:.2%}/yr, Sharpe {ex.mean() / ex.std() * np.sqrt(252):.3f}, "
                  f"worst drop {(eq / eq.cummax() - 1).min():.1%}")
    pd.DataFrame({"72": p72, "73": p73}).to_csv("out/v24_daily.csv")
    # ---- row 74: System A hedged
    A = T["X"]["A"]; s = spy.pct_change().reindex(A.index)
    beta = (A.rolling(252, min_periods=200).cov(s) / s.rolling(252, min_periods=200).var()).shift(1)
    AH = A - beta.fillna(0) * s.fillna(0)
    from system_d.validate import series_stats
    rows = []
    for a, b in [("2000", "2012"), ("2013", "2026")]:
        for nm, x in [("A", A), ("A hedged", AH)]:
            rows.append(dict(series=nm, period=f"{a}-{b}", beta_mean=beta[a:b].mean(), **series_stats(x[a:b])))
    H = pd.DataFrame(rows); H.to_csv("out/v24_a_hedged.csv", index=False); print(H.round(4).to_string(index=False))
    h = H.set_index(["series", "period"]); p_ = "2013-2026"
    ok74 = h.loc[("A hedged", p_), "sharpe"] > h.loc[("A", p_), "sharpe"] and h.loc[("A hedged", p_), "max_drawdown"] > h.loc[("A", p_), "max_drawdown"]
    print(f"Row 74 verdict (2013–now): {'PASS' if ok74 else 'reject'}")

if __name__ == "__main__":
    {"download": download, "run": run}[sys.argv[1]]()
