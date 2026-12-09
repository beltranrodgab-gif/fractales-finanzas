"""Does EODHD's 'EOD Historical All-World' plan give survivorship-free stock data outside the US?  (no trading, no trial)

  EODHD_API_KEY=… EODHD_SAMPLE=0  python -m regimes.discovery.eodhd_test   # free plan: lists only (~20 calls)
  EODHD_API_KEY=… EODHD_SAMPLE=15 python -m regimes.discovery.eodhd_test   # paid month: + full history of 15 dead
                                                                            #   and 5 live stocks per exchange
Writes out/eodhd_test_*.csv (counts and dates only — never prices).

Pass rule for buying (fixed before the test): for an exchange to count as covered, (1) delisted common stocks listed
≥ 20% of active ones, (2) sampled delisted stocks have history that starts ≥ 5 years before it ends for ≥ 60% of them
and ends within 1 year of the delisting, (3) ≤ 5% of sampled trading days missing and no price ≤ 0.
Buy only if ≥ 6 of the 9 main exchanges pass.
"""
import os, json, time, urllib.request, urllib.parse
import pandas as pd, numpy as np

KEY = os.environ.get("EODHD_API_KEY", "")
SAMPLE = int(os.environ.get("EODHD_SAMPLE", "0"))
MAX_CALLS = int(os.environ.get("EODHD_MAX_CALLS", "20"))
UA = {"User-Agent": "Mozilla/5.0 (research terminal)"}
WANT = {"UK": ["United Kingdom", "UK"], "Germany": ["Germany"], "France": ["France"], "Japan": ["Japan"],
        "Hong Kong": ["Hong Kong", "HK"], "Australia": ["Australia"], "Canada": ["Canada"], "Korea": ["Korea"],
        "India": ["India"]}
ONLY = [m for m in os.environ.get("EODHD_MARKETS", "").split(",") if m]
PREFERRED = {"Germany": "XETRA", "UK": "LSE", "France": "PA", "Canada": "TO", "Australia": "AU", "Hong Kong": "HK",
             "Korea": "KO", "India": "NSE"}
calls = 0
rows = []
os.makedirs("out", exist_ok=True)


def api(path, **params):
    global calls
    if calls >= MAX_CALLS:
        raise RuntimeError("call budget used up")
    calls += 1
    q = urllib.parse.urlencode(dict(params, api_token=KEY, fmt="json"))
    raw = urllib.request.urlopen(urllib.request.Request(f"https://eodhd.com/api/{path}?{q}", headers=UA), timeout=120).read()
    return json.loads(raw)


def main():
    if not KEY:
        raise SystemExit("EODHD_API_KEY is not set")
    if not ONLY:
      try:
        u = api("user")
        print(f"plan: {u.get('subscriptionType')} | daily limit {u.get('dailyRateLimit')} | used today {u.get('apiRequests')}")
      except Exception as e:
        print(f"user endpoint: {str(e)[:80]}")
    ex = pd.DataFrame(api("exchanges-list"))
    ex.to_csv("out/eodhd_test_exchanges.csv", index=False)
    codes = {}
    for mk, names in WANT.items():
        if ONLY and mk not in ONLY:
            continue
        cand = ex[ex.Country.isin(names) | ex.Name.str.contains("|".join(names), case=False, na=False)]
        code = PREFERRED.get(mk) if PREFERRED.get(mk) in set(cand.Code) else (cand.Code.iloc[0] if len(cand) else None)
        codes[mk] = code
        if code is None:
            rows.append(dict(market=mk, exchange=None, note="exchange not offered")); continue
        try:
            act = pd.DataFrame(api(f"exchange-symbol-list/{code}"))
            dead = pd.DataFrame(api(f"exchange-symbol-list/{code}", delisted=1))
        except Exception as e:
            rows.append(dict(market=mk, exchange=code, note=f"list failed: {str(e)[:60]}")); continue
        cs = lambda d: d[d.get("Type", pd.Series(dtype=str)).eq("Common Stock")] if len(d) else d
        a, d = cs(act), cs(dead)
        rows.append(dict(market=mk, exchange=code, active_common=len(a), delisted_common=len(d),
                         delisted_share=round(len(d) / max(len(a), 1), 3), list_ok=len(d) >= 0.2 * max(len(a), 1)))
        if SAMPLE:
            rng = np.random.default_rng(7)
            for kind, pool, n in (("delisted", d, SAMPLE), ("active", a, 5)):
                if not len(pool):
                    continue
                for t in pool.Code.sample(min(n, len(pool)), random_state=int(rng.integers(1e9))):
                    try:
                        h = pd.DataFrame(api(f"eod/{t}.{code}", **{"from": "1990-01-01"}))
                    except Exception as e:
                        rows.append(dict(market=mk, exchange=code, sample=kind, ticker=t, note=str(e)[:60])); continue
                    if not len(h):
                        rows.append(dict(market=mk, exchange=code, sample=kind, ticker=t, days=0)); continue
                    dts = pd.to_datetime(h.date); bd = pd.bdate_range(dts.min(), dts.max())
                    rows.append(dict(market=mk, exchange=code, sample=kind, ticker=t, first=dts.min().date(),
                                     last=dts.max().date(), years=round((dts.max() - dts.min()).days / 365.25, 1),
                                     days=len(h), missing_pct=round(100 * (1 - len(h) / max(len(bd), 1)), 1),
                                     bad_prices=int((h.close <= 0).sum())))


def report():
    R = pd.DataFrame(rows)
    f = "out/eodhd_test_detail.csv"
    if ONLY and os.path.exists(f):
        old = pd.read_csv(f); R = pd.concat([old[~old.market.isin(ONLY)], R], ignore_index=True)
    R.to_csv(f, index=False)
    print(R.to_string(index=False))
    print(f"\nAPI calls used: {calls}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print(f"stopped: {e} (free plan limit) — partial results kept")
    finally:
        report()
