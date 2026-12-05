# %% [markdown]
# # System A v4 — all liquid US stocks + more dip signals (same filters)
#
# Rules FROZEN on 2026-12-05 before running on this universe:
# * Universe: every US common stock on NYSE / Nasdaq / NYSE American in today's official
#   Nasdaq Trader symbol list (~5,200). Point-in-time liquidity filter at each signal:
#   price > $5 and 20-day average dollar volume > $10M.
#   Caveat: free data has only stocks that still exist today (survivorship bias; bigger
#   for small companies) → results are optimistic until re-run on Sharadar.
# * Filters (unchanged): close > 200-day average, yesterday's VIX > 20.
# * Dip signal: "RSI only" = RSI(2) < 15 (v3), or "ANY of 5" = RSI(2) < 15 OR close in
#   bottom 15% of day's range OR close = 5-day low OR close < lower Bollinger(20,2)
#   OR 3 down days in a row.
# * Entry: limit buy at signal close − 0.5×ATR(10), valid next day only.
# * Exit: RSI(2) > 65 or 10 days → next open; disaster stop entry − 3×ATR(10).
# * Costs per side: 0.05% if 20-day dollar volume ≥ $50M, else 0.10%.
# * Account: 20 slots × 5% of equity, most oversold signals get orders first, no leverage.
#
# Colab: `!pip install yfinance pyarrow` then Run all (~10 min first run, cached after).

# %%
import numpy as np, pandas as pd, yfinance as yf, warnings, io, contextlib, os, urllib.request
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
CACHE = "data_cache"; os.makedirs(CACHE, exist_ok=True)
START = "1998-01-01"
SLOTS, MIN_PX, MIN_DV, BIG_DV = 20, 5.0, 10e6, 50e6

# %% Universe
def us_universe():
    path = f"{CACHE}/nasdaqtraded.txt"
    if not os.path.exists(path):
        urllib.request.urlretrieve("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt", path)
    df = pd.read_csv(path, sep="|", keep_default_na=False)[:-1]
    df = df[(df.ETF == "N") & (df["Test Issue"] == "N") & (df["Nasdaq Traded"] == "Y")
            & df["Listing Exchange"].isin(["Q", "N", "A"])]
    name = df["Security Name"].str.lower()
    keep = (name.str.contains("common stock|ordinary shares|class a|class b|common shares")
            & ~name.str.contains("warrant|right|unit|preferred|depositary|notes|debenture|%"))
    return sorted(s.replace(".", "-") for s in df[keep].Symbol if s and "$" not in s)

SYMS = us_universe()
print(f"universe: {len(SYMS)} US common stocks")

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    VIX = yf.download("^VIX", start=START, progress=False, auto_adjust=True)["Close"].squeeze()
    SPY = yf.download("SPY", start=START, progress=False, auto_adjust=True)["Close"].squeeze()
VIX_Y = VIX.shift(1)

# %% Signals + trades, processed chunk by chunk (keeps memory small)
def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def stock_signals(t, df):
    """Return one row per signal day (filled or not) for both signal sets, with the trade path."""
    c, o, h, l, v = df.Close, df.Open, df.High, df.Low, df.Volume
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(10).mean()
    dv = (c * v).rolling(20).mean()
    r2 = rsi(c)
    rng = (h - l).replace(0, np.nan)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    base = ((c > c.rolling(200).mean()) & (c > MIN_PX) & (dv > MIN_DV)
            & (VIX_Y.reindex(df.index, method="ffill") > 20))
    trig_rsi = r2 < 15
    trig_any = (trig_rsi | ((c - l) / rng < 0.15) | (c <= c.rolling(5).min())
                | (c < mid - 2 * sd) | ((c.diff() < 0).rolling(3).sum() == 3))
    O, H, L, C, A, R, D = o.values, h.values, l.values, c.values, atr.values, r2.values, df.index
    cost = np.where(dv.values >= BIG_DV, 0.0005, 0.001)
    out = []
    for label, mask in (("RSI only", (base & trig_rsi).values), ("ANY of 5", (base & trig_any).values)):
        n, i = len(df), 0
        while i < n - 2:
            if not mask[i] or np.isnan(A[i]):
                i += 1; continue
            e = i + 1; lim = C[i] - 0.5 * A[i]
            if L[e] > lim:                                   # limit not filled
                out.append((label, t, D[i], R[i], False, None, None, np.nan, None)); i += 1; continue
            en = min(O[e], lim); st = en - 3 * A[i]; j = e; px = xd = None
            while j < n:
                if L[j] <= st:
                    px, xd = (min(O[j], st) if j > e else st), j; break
                if j + 1 >= n:
                    break
                if R[j] > 65 or j - e + 1 >= 10:
                    px, xd = O[j + 1], j + 1; break
                j += 1
            if px is None:
                break
            k = cost[i]
            # daily return path for the account simulation: entry day ... exit day
            closes = C[e:xd]                                  # closes held overnight
            prev = np.concatenate([[en], closes])
            path = np.concatenate([closes / prev[:-1] - 1, [px / prev[-1] - 1 - 2 * k]])
            out.append((label, t, D[i], R[i], True, D[e], D[xd], px / en - 1 - 2 * k, (D[e:xd + 1], path)))
            i = xd
    return out

def run_universe(syms, chunk=200):
    rows = []
    for s in range(0, len(syms), chunk):
        part = syms[s:s + chunk]
        f = f"{CACHE}/sig_{s:05d}.pkl"
        if os.path.exists(f):
            rows += pd.read_pickle(f); continue
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            raw = yf.download(part, start=START, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        got = []
        for t in part:
            try:
                df = raw[t].dropna()
            except KeyError:
                continue
            df = df[(df.Open > 0) & (df.High >= df.Low)]
            if len(df) > 300:
                got += stock_signals(t, df)
        pd.to_pickle(got, f); rows += got
        print(f"  {min(s + chunk, len(syms))}/{len(syms)} tickers processed", flush=True)
    return pd.DataFrame(rows, columns=["set", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])

S = run_universe(SYMS)
T = S[S.filled].copy()
print(f"{S.ticker.nunique()} stocks with data | {len(S):,} signals | {len(T):,} filled trades")

# %% 1. Trade-level results
def stats(r, years):
    w, lo = r[r > 0], r[r <= 0]
    return pd.Series(dict(trades=len(r), per_year=round(len(r) / years), win=round((r > 0).mean() * 100, 1),
                          EV=round(r.mean() * 100, 3), avg_win=round(w.mean() * 100, 2),
                          avg_loss=round(lo.mean() * 100, 2),
                          breakeven=round(abs(lo.mean()) / (w.mean() + abs(lo.mean())) * 100, 1)))
PER = {"2000-09": ("2000-01-01", "2009-12-31", 10), "2010-18": ("2010-01-01", "2018-12-31", 9),
       "2019-now": ("2019-01-01", "2100-01-01", 7.9), "ALL 2000-now": ("2000-01-01", "2100-01-01", 26.9)}
print("\n=== 1. Every trade (no slot limit) ===")
for st_ in ("RSI only", "ANY of 5"):
    x = T[T.set == st_]
    print(f"\n{st_}:")
    print(pd.DataFrame({k: stats(x[(x.signal >= a) & (x.signal <= b)].ret, y) for k, (a, b, y) in PER.items()}))

print("\nWin rate % / EV % by year (ANY of 5, every trade):")
x = T[(T.set == "ANY of 5") & (T.signal >= "2000-01-01")]
print(x.groupby(x.signal.dt.year).ret.agg(n="size", win=lambda r: round((r > 0).mean() * 100, 1),
                                           EV=lambda r: round(r.mean() * 100, 2)).T)

# %% 2. Account simulation: 20 slots x 5%, orders to the most oversold first
def account(sig):
    sig = sig[sig.signal >= "1999-06-01"].sort_values(["signal", "rsi"])
    daily = pd.Series(0.0, index=SPY.index)
    open_until, taken = [], []
    for d, grp in sig.groupby("signal"):
        open_until = [x for x in open_until if x > d]
        free = SLOTS - len(open_until)
        for _, r in grp.head(max(free, 0)).iterrows():      # orders only for free slots
            if r.filled:
                open_until.append(r.exit); taken.append(r)
    w = 1 / SLOTS
    for r in taken:
        dates, path = r.path
        daily.loc[dates] += w * path
    return daily, pd.DataFrame(taken)

def perf(d, a, b):
    d = d[(d.index >= a) & (d.index <= b)]
    eq = (1 + d).cumprod(); yrs = len(d) / 252
    yr = (1 + d).groupby(d.index.year).prod() - 1
    return dict(CAGR=round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1),
                Sharpe=round(d.mean() / d.std() * np.sqrt(252), 2),
                MaxDD=round(((eq / eq.cummax()) - 1).min() * 100, 1),
                worst_year=round(yr.min() * 100, 1), years_up=f"{(yr > 0).sum()}/{len(yr)}")

spy = SPY.pct_change().fillna(0)
print("\n=== 2. Account: 20 positions x 5%, no leverage ===")
ACC = {}
for st_ in ("RSI only", "ANY of 5"):
    ACC[st_] = account(S[S.set == st_])
rows = {}
for k, (a, b, _) in PER.items():
    for st_ in ACC:
        rows[(st_, k)] = perf(ACC[st_][0], a, b)
    rows[("SPY buy&hold", k)] = perf(spy, a, b)
print(pd.DataFrame(rows).T)
for st_, (d, P) in ACC.items():
    P = P[P.signal >= "2000-01-01"]
    print(f"{st_}: account trades {len(P):,} ({len(P)/26.9:.0f}/yr), win rate {(P.ret > 0).mean():.1%}, EV {P.ret.mean()*100:+.2f}%")

yr = pd.DataFrame({st_: ((1 + d).groupby(d.index.year).prod() - 1) * 100 for st_, (d, _) in ACC.items()})
yr["SPY"] = ((1 + spy).groupby(spy.index.year).prod() - 1) * 100
for st_, (d, P) in ACC.items():
    yr[f"{st_} win%"] = P.groupby(P.signal.dt.year).ret.apply(lambda r: (r > 0).mean() * 100)
print("\nYear by year (%):"); print(yr.loc[2000:].round(1))

# %% 3. Crash periods (every trade, ANY of 5)
CR = [("2000-02 dot-com", "2000-03-01", "2002-12-31"), ("2007-09 financial crisis", "2007-07-01", "2009-03-31"),
      ("2011 euro crisis", "2011-07-01", "2011-12-31"), ("2015-16 China/oil", "2015-06-01", "2016-02-29"),
      ("2020 covid", "2020-02-15", "2020-04-30"), ("2022 rate shock", "2022-01-01", "2022-10-31")]
print("\n=== 3. Crash periods ===")
for st_ in ("RSI only", "ANY of 5"):
    x = T[T.set == st_]
    print(st_ + ": " + " | ".join(
        f"{lab}: {(s > 0).mean():.0%} / {s.mean()*100:+.2f}% (n={len(s)})"
        for lab, a, b in CR for s in [x[(x.signal >= a) & (x.signal <= b)].ret]))
