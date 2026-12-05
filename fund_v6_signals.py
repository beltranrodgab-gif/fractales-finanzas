"""Extra System A trade sets for fund_v6 (same rules and strict fills as fund_engine.py, only one thing changed):

  A calm5   : VIX ≤ 20 (calm market), RSI(2) < 5,  limit 0.5×ATR below the close
  A calm10  : VIX ≤ 20,               RSI(2) < 10, limit 0.5×ATR
  A d025    : normal A (VIX > 20, RSI(2) < 15), limit 0.25×ATR below the close
  A d075    : normal A,                          limit 0.75×ATR below the close
Cached in data_cache/v6sig_*.pkl (~15–20 min first run). Run: python fund_v6_signals.py
"""
import os, io, contextlib, pandas as pd, numpy as np
src = open("fund_engine.py").read().split("def load_all")[0]
src = src.replace("lim = C[i] - 0.5 * A[i]", "lim = C[i] - DEPTH * A[i]")
G = {"DEPTH": 0.5}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src, G)
yf, CACHE, START, rsi, simulate = G["yf"], G["CACHE"], G["START"], G["rsi"], G["simulate"]

def stock_rows(t, df):
    c, o, h, l, v = df.Close, df.Open, df.High, df.Low, df.Volume
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(10).mean(); dv = (c * v).rolling(20).mean(); r2 = rsi(c)
    sma200 = c.rolling(200).mean(); vix = G["VIX_Y"].reindex(df.index, method="ffill")
    cost = np.where(dv.values >= 50e6, 0.0005, 0.001)
    args = (df.index, o.values, h.values, l.values, c.values, atr.values, r2.values)
    base = (c > sma200) & (c > 5) & (dv > 10e6)
    rows = []
    G["DEPTH"] = 0.5
    rows += simulate("A calm5", t, *args, (base & (vix <= 20) & (r2 < 5)).values, cost, 1, False, 65)
    rows += simulate("A calm10", t, *args, (base & (vix <= 20) & (r2 < 10)).values, cost, 1, False, 65)
    normal = (base & (vix > 20) & (r2 < 15)).values
    G["DEPTH"] = 0.25; rows += simulate("A d025", t, *args, normal, cost, 1, False, 65)
    G["DEPTH"] = 0.75; rows += simulate("A d075", t, *args, normal, cost, 1, False, 65)
    G["DEPTH"] = 0.5
    return rows

def load(syms, chunk=200):
    rows = []
    for s in range(0, len(syms), chunk):
        f = f"{CACHE}/v6sig_{s:05d}.pkl"
        if os.path.exists(f):
            r = pd.read_pickle(f)
        else:
            part = syms[s:s + chunk]
            for attempt in range(3):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    raw = yf.download(part, start=START, auto_adjust=True, progress=False, group_by="ticker", threads=True)
                if raw is not None and len(raw):
                    break
            r = []
            for t in part:
                try:
                    df = raw[t].dropna()
                except KeyError:
                    continue
                df = df[(df.Open > 0) & (df.High >= df.Low)]
                if len(df) > 300:
                    r += stock_rows(t, df)
            pd.to_pickle(r, f)
            print(f"  {min(s + chunk, len(syms))}/{len(syms)} tickers", flush=True)
        rows += r
    return pd.DataFrame(rows, columns=["sys", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])

if __name__ == "__main__":
    S6 = load(G["us_universe"]())
    f = S6[S6.filled]
    print(f.groupby("sys").ret.agg(["count", "mean", lambda x: (x > 0).mean()]).rename(columns={"<lambda_0>": "win"}))
    print("fill rate by version:", S6.groupby("sys").filled.mean().round(3).to_dict())
