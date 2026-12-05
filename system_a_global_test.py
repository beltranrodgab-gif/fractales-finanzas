# %% [markdown]
# # System A v2 — unseen-market test: Europe + Asia-Pacific
#
# Rules FROZEN before downloading any of this data (written 2026-12-05).
# These markets were never used to design or tune anything.
#
# * Universe: ~200 large caps in Germany, France, UK, Netherlands, Switzerland,
#   Spain, Italy, Japan, Hong Kong, Korea, Australia (today's large caps:
#   survivorship bias applies, as in the US test).
# * Trend filter: stock close > its 200-day average.
# * Entry: RSI(2) < 15 AND fear: US VIX > 20 (yesterday's VIX close: Europe and
#   Asia close before the US, so today's VIX is not yet known — no lookahead).
# * Crash brake (new, decided before this test): no new entries when the
#   local index is below its 200-day average AND yesterday's VIX > 30.
# * Exit: RSI(2) > 65 or 10 days → sell next open; disaster stop entry − 3×ATR(10).
# * Costs: 0.15% per side (higher than US: wider spreads, some stamp duties).
#
# Reported: per-trade win rate and profit (EV) per region, year and crash period,
# compared with the original "starting point" rules and with/without the brake.
# Pass mark (frozen): win rate > 55% and EV > 0 overall, with brake.

# %%
import numpy as np, pandas as pd, yfinance as yf, warnings, io, contextlib
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)

COST = 0.0015
MARKETS = {  # suffix: (region, local index, tickers)
    ".DE": ("Germany", "^GDAXI", "SAP SIE ALV DTE MBG BMW BAS BAYN MUV2 DBK IFX ADS DB1 RWE EOAN VOW3 HEN3 FRE BEI MRK DHL CBK HEI CON MTX SY1 ZAL VNA PAH3 RHM"),
    ".PA": ("France", "^FCHI", "MC OR TTE SAN AI SU BNP CS DG RI KER EL CAP SGO ACA GLE ENGI ORA VIE BN AIR SAF HO ML DSY PUB VIV ATO LR"),
    ".L":  ("UK", "^FTSE", "SHEL AZN HSBA ULVR BP GSK RIO DGE BATS LSEG REL BARC LLOY VOD NG PRU AAL GLEN TSCO BT-A IMB RKT CPG EXPN AV LGEN BA RR SSE"),
    ".AS": ("Netherlands", "^AEX", "ASML INGA PHIA HEIA AD KPN AKZA WKL RAND"),
    ".SW": ("Switzerland", "^SSMI", "NESN NOVN ROG UBSG ABBN ZURN CFR SREN LONN GIVN"),
    ".MC": ("Spain", "^IBEX", "SAN BBVA ITX IBE TEF REP"),
    ".MI": ("Italy", "FTSEMIB.MI", "ENI ENEL ISP UCG G RACE"),
    ".T":  ("Japan", "^N225", "7203 6758 9984 6861 8306 9432 6501 7267 8035 4063 9433 6954 7974 4502 8058 8031 6367 6902 7751 4568 8316 8411 6098 9983 6981 6594 4519 7741 6273 8001 2914 4661 6752 7201 5108"),
    ".HK": ("Hong Kong", "^HSI", "0700 0005 0941 1299 0388 0939 1398 3988 0011 0016 0001 0002 0003 0006 0027 0066 0883 0857 0386 2318 0688 1810 9988 3690 0823 1928 0669 2388 0267 0762"),
    ".KS": ("Korea", "^KS11", "005930 000660 005380 035420 051910 006400 035720 068270 005490 012330"),
    ".AX": ("Australia", "^AXJO", "BHP CBA CSL NAB WBC ANZ WES MQG WOW RIO TLS FMG WDS GMG TCL"),
}

# %% Data
def dl(tickers, start="1998-01-01"):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        raw = yf.download(tickers, start=start, auto_adjust=True, progress=False,
                          group_by="ticker", threads=True)
    out = {}
    for t in tickers:
        try:
            df = raw[t].dropna()
        except KeyError:
            continue
        df = df[(df.Volume > 0) | (df.index < "2001-01-01")] if "Volume" in df else df
        if len(df) > 300:
            out[t] = df[["Open", "High", "Low", "Close", "Volume"]]
    return out

tick2mkt, all_t = {}, []
for suf, (_, _, names) in MARKETS.items():
    for n in names.split():
        tick2mkt[n + suf] = suf; all_t.append(n + suf)
data = dl(all_t)
idx = dl([v[1] for v in MARKETS.values()])
vix = yf.download("^VIX", start="1998-01-01", progress=False, auto_adjust=True)["Close"].squeeze()
print(f"{len(data)} of {len(all_t)} stocks downloaded; indices: {sorted(idx)}")

# %% Indicators
def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

F = {}
for t, df in data.items():
    suf = tick2mkt[t]; ix = idx.get(MARKETS[suf][1])
    c = df.Close
    x = pd.DataFrame(index=df.index)
    x["rsi"] = rsi(c)
    x["sma5"] = c.rolling(5).mean()
    x["trend"] = c > c.rolling(200).mean()
    tr = pd.concat([df.High - df.Low, (df.High - c.shift()).abs(), (df.Low - c.shift()).abs()], axis=1).max(axis=1)
    x["atr"] = tr.rolling(10).mean()
    # yesterday's US VIX close, mapped onto local trading dates
    x["vix"] = vix.shift(1).reindex(df.index, method="ffill")
    if ix is not None:
        ic = ix.Close
        x["idx_down"] = (ic < ic.rolling(200).mean()).reindex(df.index, method="ffill").fillna(False)
    else:
        x["idx_down"] = False
    F[t] = x

# %% Simulator (one trade at a time per stock, next-open fills)
def sim(entry_fn, exit_mode, hold, stop=3.0):
    rows = []
    for t, df in data.items():
        x = F[t]; o, l, c = df.Open.values, df.Low.values, df.Close.values
        sma, atr, r2 = x.sma5.values, x.atr.values, x.rsi.values
        m = entry_fn(x).fillna(False).values; d = df.index; n = len(df); i = 0
        while i < n - 2:
            if not m[i] or np.isnan(atr[i]) or o[i + 1] <= 0:
                i += 1; continue
            e = i + 1; en = o[e]; st = en - stop * atr[i]; j = e; px = None
            while j < n:
                if l[j] <= st:
                    px = min(o[j], st) if j > e else st; break
                hit = c[j] > sma[j] if exit_mode == "sma5" else r2[j] > 65
                if (hit or j - e + 1 >= hold) and j + 1 < n:
                    px = o[j + 1]; j += 1; break
                j += 1
            if px is None:
                break
            rows.append((t, MARKETS[tick2mkt[t]][0], d[i], px / en - 1 - 2 * COST))
            i = j
    return pd.DataFrame(rows, columns=["ticker", "region", "date", "ret"])

def stats(r):
    w, lo = r[r > 0], r[r <= 0]
    return pd.Series(dict(trades=len(r), win=round((r > 0).mean() * 100, 1),
                          EV_pct=round(r.mean() * 100, 2),
                          avg_win=round(w.mean() * 100, 2), avg_loss=round(lo.mean() * 100, 2)))

base = lambda x: x.trend & (x.rsi < 15)
v2_nobrake = lambda x: base(x) & (x.vix > 20)
v2 = lambda x: v2_nobrake(x) & ~(x.idx_down & (x.vix > 30))

RUNS = {"Starting point (RSI<15, exit >SMA5, 5d)": sim(base, "sma5", 5),
        "v2 without crash brake": sim(v2_nobrake, "rsi65", 10),
        "v2 FROZEN (with crash brake)": sim(v2, "rsi65", 10)}

# %% Results
print("\n=== 1. All markets, 2000-now ===")
print(pd.DataFrame({k: stats(v[v.date >= "2000-01-01"].ret) for k, v in RUNS.items()}))

V2 = RUNS["v2 FROZEN (with crash brake)"]; V2 = V2[V2.date >= "2000-01-01"]
B0 = RUNS["Starting point (RSI<15, exit >SMA5, 5d)"]; B0 = B0[B0.date >= "2000-01-01"]
print("\n=== 2. v2 FROZEN by region (vs starting point EV) ===")
reg = V2.groupby("region").ret.apply(stats).unstack()
reg["start_EV"] = B0.groupby("region").ret.mean().mul(100).round(2)
print(reg.sort_values("EV_pct", ascending=False))

print("\n=== 3. Crash periods: win% / EV% per trade ===")
CR = [("2000-02 dot-com", "2000-03-01", "2002-12-31"), ("2007-09 financial crisis", "2007-07-01", "2009-03-31"),
      ("2011 euro crisis", "2011-07-01", "2011-12-31"), ("2015-16 China/oil", "2015-06-01", "2016-02-29"),
      ("2020 covid", "2020-02-15", "2020-04-30"), ("2022 rate shock", "2022-01-01", "2022-10-31")]
rows = {}
for lab, a, b in CR:
    rows[lab] = {k: (lambda s: f"{(s>0).mean():.0%} / {s.mean()*100:+.2f}% (n={len(s)})" if len(s) else "no trades")
                 (v[(v.date >= a) & (v.date <= b)].ret) for k, v in RUNS.items()}
print(pd.DataFrame(rows).T)

print("\n=== 4. v2 FROZEN by year ===")
y = V2.groupby(V2.date.dt.year).ret.apply(stats).unstack()[["trades", "win", "EV_pct"]]
print(y.T)

# %% Random-entry comparison (same exits, same eligible days, same signal rate)
rng = np.random.default_rng(7)
elig = {t: (F[t].trend & (F[t].vix > 20) & ~(F[t].idx_down & (F[t].vix > 30))).fillna(False) for t in data}
p = len(V2) / max(1, sum(e[e.index >= "2000-01-01"].sum() for e in elig.values()))
for t in data:
    F[t].attrs["t"] = t
rand = []
for s in range(20):
    masks = {t: elig[t] & pd.Series(rng.random(len(elig[t])) < p, index=elig[t].index) for t in data}
    r = sim(lambda x: masks[x.attrs["t"]], "rsi65", 10)
    rand.append(r[r.date >= "2000-01-01"].ret.mean())
rand = np.array(rand)
print(f"\n=== 5. Random entries (same exits, fearful uptrend days): EV {rand.mean()*100:+.2f}% "
      f"(best of 20 {rand.max()*100:+.2f}%) vs v2 {V2.ret.mean()*100:+.2f}%")

# %% Verdict
ok = (V2.ret > 0).mean() > 0.55 and V2.ret.mean() > 0
print(f"\nVERDICT (frozen pass mark: win > 55% and EV > 0): {'PASS' if ok else 'FAIL'} "
      f"— win {(V2.ret>0).mean():.1%}, EV {V2.ret.mean()*100:+.2f}% over {len(V2):,} trades")
