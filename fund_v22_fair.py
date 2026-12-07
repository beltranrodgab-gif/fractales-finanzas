"""TRIALS.md row 62: System A's frozen trade rules on survivorship-free data (Tiingo, delisted stocks included)
vs the same code on the Yahoo cache (survivors only). Rules written before results; frozen fund untouched.

Needs: Tiingo download in data_cache/tiingo/chunk_*.pkl (dict ticker -> DataFrame with adjOpen/High/Low/Close/Volume)
and data_cache/tiingo/universe_candidates.csv (Tiingo ticker list rows). Writes data_cache/tiingo_fund2/ (same
format as data_cache/fund2_*.pkl, reused by System D for row 63) and out/v22_fair_*.csv.
Run: PYTHONPATH=. python fund_v22_fair.py
"""
import glob, os, re, shutil, pickle, time
import numpy as np, pandas as pd

T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

# frozen trade code (market data, rsi, simulate, stock_pass) without loading the Yahoo universe
NS = {}
exec(open("fund_engine.py").read().split("SYMS = us_universe()")[0], NS)
stock_pass, CACHE = NS["stock_pass"], NS["CACHE"]
from system_d.validate import edge_ci

TI = f"{CACHE}/tiingo"; OUT = f"{CACHE}/tiingo_fund2"
os.makedirs(OUT, exist_ok=True); os.makedirs("out", exist_ok=True)
meta = pd.read_csv(f"{TI}/universe_candidates.csv").set_index("ticker")
BAD = re.compile(r"-(P|PR|WS|W|WT|U|UN|R|RT)(-|[A-Z]?$)")      # preferreds, warrants, units, rights

def unreliable():
    """Symbols in both sources whose daily returns disagree on tradable days (Yahoo price > $5 and $volume > $10M,
    ≥ 100 such days, correlation < 0.95): which source is right is unknown, so the Tiingo series is left out."""
    yc, yd = {}, {}
    for f in sorted(glob.glob(f"{CACHE}/fund2_*.pkl")):
        _, cl, dv = pd.read_pickle(f); yc.update(cl); yd.update(dv)
    bad = set()
    for f in sorted(glob.glob(f"{TI}/chunk_*.pkl")):
        for t, df in pickle.load(open(f, "rb")).items():
            if df is None or not isinstance(t, str) or t not in yc:
                continue
            x = df.adjClose[~df.index.duplicated()].astype(float).where(lambda s: s > 0)
            y, dv = yc[t].astype(float), yd[t].astype(float)
            liq = y[(y > 5) & (dv > 10e6)].index.intersection(x.index)
            ry, rx = np.log(y).diff().reindex(liq), np.log(x).diff().reindex(liq)
            ok = ry.notna() & rx.notna()
            if ok.sum() >= 100 and ry[ok].corr(rx[ok]) < 0.95:
                bad.add(t)
    return bad

# ---- convert Tiingo chunks to the fund2 format (trades, closes, 20-day $volume); cached
if not glob.glob(f"{OUT}/fund2_*.pkl"):
    UNRELIABLE = unreliable()
    log(f"Tiingo series left out (disagree with Yahoo on tradable days): {len(UNRELIABLE)}")
    n_in = n_keep = 0
    for k, f in enumerate(sorted(glob.glob(f"{TI}/chunk_*.pkl"))):
        rows, cl, dvl = [], {}, {}
        for t, df in pickle.load(open(f, "rb")).items():
            n_in += 1
            if df is None or not isinstance(t, str) or BAD.search(t):     # (a ticker named 'NA' was read as missing)
                continue
            raw_split = {t: df.splitFactor[~df.index.duplicated()].astype("float64")} if "splitFactor" in df else {}
            df = df.rename(columns=dict(adjOpen="Open", adjHigh="High", adjLow="Low", adjClose="Close", adjVolume="Volume"))
            df = df[["Open", "High", "Low", "Close", "Volume"]].astype("float64").dropna()
            if t in UNRELIABLE:
                continue
            df = df[(df.Close < 1e5) & (df.Open < 1e5)]                       # impossible prices
            df["High"] = df[["High", "Open", "Close"]].max(axis=1)           # repair open/close outside high-low
            df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
            df = df[(df.Open > 0) & (df.High >= df.Low)]
            df = df[~df.index.duplicated()].sort_index()
            # data hygiene (written before results, TRIALS rows 62-63): Tiingo sometimes joins two companies that used
            # the same symbol, or has a bad print. Cut the series at a hole > 30 calendar days or at a one-day RISE
            # > ×3 with no split recorded; each piece is treated as a separate stock. Falls (real crashes) are kept.
            sf = raw_split.get(t)
            rise = np.log(df.Close).diff() > np.log(3)
            if sf is not None:
                rise &= sf.reindex(df.index).fillna(1.0).values == 1.0
            cut = (df.index.to_series().diff().dt.days > 30) | rise
            piece = cut.cumsum().values
            for p in np.unique(piece):
                part = df[piece == p]
                if len(part) > 300:
                    name = t if p == 0 else f"{t}~{p}"
                    r, c, d = stock_pass(name, part); rows += r; cl[name] = c; dvl[name] = d; n_keep += 1
        pd.to_pickle((rows, cl, dvl), f"{OUT}/fund2_{k:05d}.pkl")
    for m in glob.glob(f"{CACHE}/market_*.pkl"):
        shutil.copy(m, OUT)
    log(f"converted {n_in:,} Tiingo symbols → {n_keep:,} stocks with > 300 days")

def trades(cache):
    rows, last = [], {}
    for f in sorted(glob.glob(f"{cache}/fund2_*.pkl")):
        r, cl, _ = pd.read_pickle(f); rows += r
        last.update({t: c.dropna().index.max() for t, c in cl.items()})
    s = pd.DataFrame(rows, columns=["sys", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])
    s = s[(s.sys == "A full") & s.filled].drop(columns="path").rename(columns={"ret": "net"})
    s["signal"] = pd.to_datetime(s.signal)
    return s, pd.Series(last)

(TT, LAST_T), (TY, _) = trades(OUT), trades(CACHE)
# Tiingo's list repeats symbols that several companies used over time; the price API returns only the current
# holder of a symbol, so "later delisted" is judged from each series' own last price date.
TT["later_delisted"] = pd.to_datetime(TT.ticker.map(LAST_T).values) < pd.Timestamp("2026-11-01")
hidden = meta.sort_values("endDate")
log(f"older companies hidden behind a reused symbol (not downloadable): {hidden.index.duplicated(keep='last').sum():,}")
log(f"A full filled trades: Tiingo {len(TT):,}, Yahoo {len(TY):,}")

rows = []
for a, b in [("2000", "2012"), ("2013", "2026")]:
    for name, t in [("Tiingo (survivorship-free)", TT), ("Yahoo (survivors only)", TY)]:
        x = t[(t.signal >= a) & (t.signal <= f"{b}-12-31")]
        m, lo, hi = edge_ci(x, 2000, 7, "net")
        r = dict(data=name, period=f"{a}-{b}", trades=len(x), stocks=x.ticker.nunique(), win_rate=(x.net > 0).mean(),
                 mean=m, lo=lo, hi=hi)
        if "later_delisted" in x:
            d = x[x.later_delisted]
            r.update(delisted_share=len(d) / max(len(x), 1), delisted_mean=d.net.mean() if len(d) else np.nan,
                     survivor_mean=x[~x.later_delisted].net.mean())
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv("out/v22_fair_A.csv", index=False)
TT.to_csv("out/v22_fair_A_trades_tiingo.csv", index=False)
pd.set_option("display.width", 250)
f = R.copy()
for c in ["win_rate", "mean", "lo", "hi", "delisted_share", "delisted_mean", "survivor_mean"]:
    f[c] = f[c].map(lambda v: "" if pd.isna(v) else f"{v:+.2%}")
print("\n=== System A (frozen trade rules, 'A full'), mean net return per filled trade, 95% CI by signal date ===")
print(f.to_string(index=False))
t13 = R[(R.period == "2013-2026") & R.data.str.startswith("Tiingo")].iloc[0]
y13 = R[(R.period == "2013-2026") & R.data.str.startswith("Yahoo")].iloc[0]
ok = (t13.lo > 0) and (t13["mean"] >= 0.5 * y13["mean"])
print(f"\nRow 62 verdict (2013–now): Tiingo CI low {t13.lo:+.2%} > 0: {t13.lo > 0}; Tiingo mean {t13['mean']:+.2%} ≥ 50% of "
      f"Yahoo {y13['mean']:+.2%}: {t13['mean'] >= 0.5 * y13['mean']} → {'CONFIRMED' if ok else 'SURVIVORSHIP-INFLATED'}")
log("done")
