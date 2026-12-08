"""Survivorship-aware price cache from Tiingo (TRIALS.md row 67). Needs a Tiingo API token: in a cloud session the network
proxy adds it; elsewhere set TIINGO_API_KEY. Tiingo data is licensed to the subscriber: the cache stays in data_cache/
(git-ignored) and is never committed or uploaded.

Universe of tickers: every USD common stock in Tiingo's ticker list that traded after 2001, INCLUDING delisted and
OTC/bankrupt tickers (collapsed companies move to PINK under a new ticker, e.g. BBBYQ, SIVBQ, with their full history).
Excluded: tickers with '-' or '.' (preferreds, warrants, units, share classes Tiingo lists separately) and 5-letter OTC
tickers ending in F or Y (foreign ordinaries / ADRs). Kept only if the stock EVER passed System D's universe on
unadjusted data (close > $5, 20-day average close × volume > $10M) — anything else can never be traded.

Output (data_cache/tiingo/):
  part_XXXXX.pkl  dict ticker -> DataFrame(adj, raw, dv) float32 (adjusted close, unadjusted close, 20-day $volume)
  spy.pkl         SPY DataFrame(adj, raw, dv)
  done.txt        tickers already processed (resumable)
  PYTHONPATH=. python tools/tiingo_cache.py [--limit N]
"""
import io, os, sys, time, zipfile, argparse, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests

OUT = "data_cache/tiingo"; START = "1998-01-01"
LIST_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
PRICE_URL = "https://api.tiingo.com/tiingo/daily/{t}/prices"
LISTED = {"NYSE", "NASDAQ", "AMEX", "NYSE ARCA", "NYSE MKT", "BATS"}
OTC = {"PINK", "OTCMKTS", "OTCGREY", "OTCBB", "OTCQB", "OTCQX", "OTCCE", "EXPM"}
S = requests.Session()
if os.environ.get("TIINGO_API_KEY"):
    S.headers["Authorization"] = f"Token {os.environ['TIINGO_API_KEY']}"

def ticker_list():
    f = f"{OUT}/supported_tickers.csv"
    if not os.path.exists(f):
        z = zipfile.ZipFile(io.BytesIO(S.get(LIST_URL, timeout=120).content))
        pd.read_csv(z.open(z.namelist()[0])).to_csv(f, index=False)
    d = pd.read_csv(f, keep_default_na=False, na_values=[""])
    d = d[d.ticker.astype(str).str.len() > 0]
    d = d[(d.assetType == "Stock") & (d.priceCurrency == "USD") & d.exchange.isin(LISTED | OTC)].copy()
    for c in ["startDate", "endDate"]:
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d = d[d.endDate.notna() & (d.endDate >= "2001-01-01") & ((d.endDate - d.startDate).dt.days > 420)]
    t = d.ticker.astype(str)
    d = d[~t.str.contains(r"[-.]") & ~(d.exchange.isin(OTC) & (t.str.len() == 5) & t.str[-1].isin(["F", "Y"]))]
    return sorted(d.ticker.astype(str).str.upper().unique())

def fetch(t):
    """DataFrame(adj, raw, dv) or None (no data / never tradable)."""
    attempt = limited = 0
    while attempt < 6:
        attempt += 1
        try:
            r = S.get(PRICE_URL.format(t=t), params=dict(startDate=START, format="csv", columns="date,close,adjClose,volume"), timeout=60)
        except requests.RequestException:
            time.sleep(5 * attempt); continue
        if r.status_code == 429 or "request allocation" in r.text[:300] or r.text.startswith("Error"):
            print(f"  rate limit ({t}): waiting 5 min", flush=True); time.sleep(300); limited += 1
            if limited > 30:
                raise RuntimeError("Tiingo rate limit did not clear in 2.5 h")
            attempt -= 1; continue
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            time.sleep(5 * attempt); continue
        if not r.text.startswith("date"):
            return None
        x = pd.read_csv(io.StringIO(r.text), parse_dates=["date"]).set_index("date")
        if len(x) < 300:
            return None
        x.index = x.index.tz_localize(None) if x.index.tz is not None else x.index
        x = x[(x.close > 0) & (x.adjClose > 0)]
        dv = (x.close * x.volume).rolling(20).mean()
        if not ((x.close > 5) & (dv > 10e6)).any():
            return None
        return pd.DataFrame({"adj": x.adjClose, "raw": x.close, "dv": dv}).astype("float32")
    raise RuntimeError(f"{t}: Tiingo kept failing")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); ap.add_argument("--chunk", type=int, default=500)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(f"{OUT}/spy.pkl"):
        pd.to_pickle(fetch("SPY"), f"{OUT}/spy.pkl")
    syms = ticker_list()[: a.limit]
    done_f = f"{OUT}/done.txt"
    done = set(open(done_f).read().split()) if os.path.exists(done_f) else set()
    todo = [t for t in syms if t not in done]
    print(f"{len(syms):,} candidate tickers, {len(todo):,} to fetch", flush=True)
    part = len([f for f in os.listdir(OUT) if f.startswith("part_")])
    for s in range(0, len(todo), a.chunk):
        batch = todo[s:s + a.chunk]
        with ThreadPoolExecutor(4) as ex:
            res = dict(zip(batch, ex.map(fetch, batch)))
        keep = {t: v for t, v in res.items() if v is not None}
        pd.to_pickle(keep, f"{OUT}/part_{part:05d}.pkl"); part += 1
        with open(done_f, "a") as f:
            f.write("\n".join(batch) + "\n")
        print(f"  {s + len(batch):,}/{len(todo):,} fetched, {len(keep)} tradable in this batch", flush=True)

def load(cache=OUT):
    """(adjusted closes, unadjusted closes, 20-day $volume, SPY adjusted close) as dates × tickers DataFrames."""
    parts = {}
    for f in sorted(os.listdir(cache)):
        if f.startswith("part_"):
            parts.update(pd.read_pickle(f"{cache}/{f}"))
    spy = pd.read_pickle(f"{cache}/spy.pkl")
    get = lambda k: pd.DataFrame({t: v[k] for t, v in parts.items()})
    return get("adj"), get("raw"), get("dv"), spy.adj

if __name__ == "__main__":
    main()
