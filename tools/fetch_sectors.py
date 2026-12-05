"""Download today's sector label for every stock in the fund cache (free, Yahoo .info, ~20 min).

Writes data_cache/sectors.csv (ticker,sector). Re-running only fills in missing tickers.
Used by fund_v3.py for the System A sector cap (max 5 of 20 slots per sector).
Note: these are TODAY's sectors, so they are only used as a cap, never as a trading signal.
"""
import os, sys, glob, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, yfinance as yf

CACHE = "data_cache"; OUT = f"{CACHE}/sectors.csv"
prefix = sys.argv[1] if len(sys.argv) > 1 else "fund2"
tickers = set()
for f in sorted(glob.glob(f"{CACHE}/{prefix}_*.pkl")):
    tickers |= set(pd.read_pickle(f)[1].keys())
done = pd.read_csv(OUT, keep_default_na=False) if os.path.exists(OUT) else pd.DataFrame(columns=["ticker", "sector"])
todo = sorted(tickers - set(done.ticker))
print(f"{len(tickers)} tickers, {len(todo)} still to fetch", flush=True)

def get(t):
    for attempt in range(3):
        try:
            return t, yf.Ticker(t).info.get("sector", "") or ""
        except Exception:
            time.sleep(2 * (attempt + 1))
    return t, ""

rows = []
with ThreadPoolExecutor(6) as ex:
    for i, r in enumerate(ex.map(get, todo), 1):
        rows.append(r)
        if i % 250 == 0 or i == len(todo):
            pd.concat([done, pd.DataFrame(rows, columns=["ticker", "sector"])]).to_csv(OUT, index=False)
            print(f"  {i}/{len(todo)}", flush=True)
out = pd.read_csv(OUT, keep_default_na=False)
print(out.sector.replace("", "(none)").value_counts().to_string())
