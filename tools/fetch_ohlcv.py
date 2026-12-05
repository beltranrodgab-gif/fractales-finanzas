"""Download daily open/high/low/close/volume for every stock in the backtest (for the pressure test).
Saves data_cache/ohlcv_00000.pkl … in chunks of 200 (resumable).  python tools/fetch_ohlcv.py"""
import glob, os, sys, io, contextlib, numpy as np, pandas as pd, yfinance as yf
rows = []
for f in sorted(glob.glob("data_cache/fund2_*.pkl")):
    rows += [r[1] for r in pd.read_pickle(f)[0] if r[0] == "A full"]
syms = sorted(set(rows))
print(len(syms), "stocks", flush=True)
for s in range(0, len(syms), 200):
    out = f"data_cache/ohlcv_{s:05d}.pkl"
    if os.path.exists(out):
        continue
    part = syms[s:s + 200]
    for k in range(4):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            raw = yf.download(part, start="1998-01-01", auto_adjust=True, progress=False, group_by="ticker", threads=True)
        if raw is not None and len(raw):
            break
    d = {}
    for t in part:
        try:
            x = raw[t].dropna(how="all")
        except KeyError:
            continue
        if len(x) > 300:
            d[t] = x[["Open", "High", "Low", "Close", "Volume"]].astype("float32")
    pd.to_pickle(d, out)
    print(f"{min(s + 200, len(syms))}/{len(syms)}", flush=True)
print("done")
