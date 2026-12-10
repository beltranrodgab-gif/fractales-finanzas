"""EODHD retest (TRIALS row 107, amendment G2): is EODHD's history of normal company shares complete outside the US?

  EODHD_API_KEY=… python -m regimes.discovery.eodhd_retest

Fixes the three measurement flaws of the first test (amendment G), with a FRESH sample (new seed, tickers already
seen in out/eodhd_test_detail.csv excluded). Writes out/eodhd_retest_*.csv (counts and dates only — never prices).

Rule (fixed before running; same limits as amendment G):
  * only real company shares: Type 'Common Stock' AND code patterns that are not shares removed
    (Korea: code must be 6 digits; UK: codes starting with '0' = foreign lines; Canada: codes with '-' = preferreds,
    units, warrants);
  * trading calendar = days on which at least half of 5 large reference stocks of that exchange (those listed on that
    date) have a row; a day of a sampled stock is MISSING when the exchange traded and the stock has no row inside its
    own first…last dates. A row with zero volume is NOT missing (the stock existed, nobody traded) — reported apart;
  * an exchange passes if (1) delisted shares ≥ 20% of active ones, (2) ≥ 60% of the 20 sampled delisted shares have
    ≥ 5 years of history, (3) missing days ≤ 5% (weighted over all 30 sampled shares), (4) no price ≤ 0;
  * EODHD is used only if all 6 offered exchanges (UK, Germany, France, Australia, Canada, Korea) pass.
"""
import os, json, re, urllib.request, urllib.parse
import pandas as pd, numpy as np

KEY = os.environ.get("EODHD_API_KEY", "")
UA = {"User-Agent": "Mozilla/5.0 (research terminal)"}
N_DEAD, N_LIVE, SEED = 20, 10, 2026
EXCH = {"UK": "LSE", "Germany": "XETRA", "France": "PA", "Australia": "AU", "Canada": "TO", "Korea": "KO"}
REFS = {"LSE": ["VOD", "HSBA", "BP", "GSK", "BARC"], "XETRA": ["SAP", "SIE", "ALV", "BAS", "DTE"],
        "PA": ["MC", "TTE", "SAN", "OR", "BNP"], "AU": ["BHP", "CBA", "CSL", "WBC", "NAB"],
        "TO": ["RY", "TD", "ENB", "BNS", "BMO"], "KO": ["005930", "000660", "005380", "051910", "035420"]}
calls = 0
os.makedirs("out", exist_ok=True)


def api(path, **params):
    global calls
    if calls >= 2000:
        raise RuntimeError("call budget used up")
    calls += 1
    q = urllib.parse.urlencode(dict(params, api_token=KEY, fmt="json"))
    return json.loads(urllib.request.urlopen(urllib.request.Request(f"https://eodhd.com/api/{path}?{q}", headers=UA),
                                             timeout=120).read())


def is_share(code, ex):
    code = str(code)
    if ex == "KO":
        return bool(re.fullmatch(r"\d{6}", code))
    if ex == "LSE":
        return not code.startswith("0")
    if ex == "TO":
        return "-" not in code
    return True


def history(t, ex):
    h = pd.DataFrame(api(f"eod/{t}.{ex}", **{"from": "1990-01-01"}))
    if not len(h):
        return h
    h["date"] = pd.to_datetime(h.date)
    return h.drop_duplicates("date").set_index("date").sort_index()


def calendar(ex):
    """Days on which ≥ half of the reference stocks listed at that date have a row."""
    have = {}
    for t in REFS[ex]:
        try:
            h = history(t, ex)
            if len(h):
                have[t] = h.index
        except Exception as e:
            print(f"  {ex} reference {t}: {str(e)[:60]}")
    if len(have) < 3:
        return None
    days = pd.DatetimeIndex(sorted(set().union(*have.values())))
    rows = pd.DataFrame({t: days.isin(ix) for t, ix in have.items()}, index=days)
    listed = pd.DataFrame({t: (days >= ix.min()) & (days <= ix.max()) for t, ix in have.items()}, index=days)
    return days[rows.sum(1) >= 0.5 * listed.sum(1).clip(lower=1)]


def main():
    if not KEY:
        raise SystemExit("EODHD_API_KEY is not set")
    seen = set()
    if os.path.exists("out/eodhd_test_detail.csv"):
        old = pd.read_csv("out/eodhd_test_detail.csv", dtype=str)
        seen = set(zip(old.get("exchange", []), old.get("ticker", [])))
    rows, verdict = [], []
    for mk, ex in EXCH.items():
        act, dead = (pd.DataFrame(api(f"exchange-symbol-list/{ex}", **kw)) for kw in ({}, {"delisted": 1}))
        cs = lambda d: d[d.Type.eq("Common Stock") & d.Code.map(lambda c: is_share(c, ex))] if len(d) else d
        a, d = cs(act), cs(dead)
        cal = calendar(ex)
        print(f"{mk} ({ex}): {len(a)} active / {len(d)} delisted shares; calendar "
              f"{'missing' if cal is None else f'{len(cal)} days from {cal.min().date()}'}")
        rng = np.random.default_rng(SEED)
        for kind, pool, n in (("delisted", d, N_DEAD), ("active", a, N_LIVE)):
            pool = pool[[(ex, c) not in seen for c in pool.Code.astype(str)]]
            for t in pool.Code.astype(str).sample(min(n, len(pool)), random_state=int(rng.integers(1e9))):
                try:
                    h = history(t, ex)
                except Exception as e:
                    rows.append(dict(market=mk, exchange=ex, sample=kind, ticker=t, note=str(e)[:60])); continue
                if not len(h):
                    rows.append(dict(market=mk, exchange=ex, sample=kind, ticker=t, rows=0)); continue
                life = cal[(cal >= h.index.min()) & (cal <= h.index.max())] if cal is not None else h.index
                vol = pd.to_numeric(h.get("volume"), errors="coerce")
                rows.append(dict(market=mk, exchange=ex, sample=kind, ticker=t, first=h.index.min().date(),
                                 last=h.index.max().date(), years=round((h.index.max() - h.index.min()).days / 365.25, 1),
                                 rows=len(h), exchange_days=len(life), missing=int((~life.isin(h.index)).sum()),
                                 zero_volume=int((vol.reindex(life) == 0).sum()) if vol is not None else None,
                                 bad_prices=int((pd.to_numeric(h.close, errors="coerce") <= 0).sum())))
        R = pd.DataFrame([r for r in rows if r["exchange"] == ex])
        ok = R[R.get("rows", 0) > 0] if len(R) else R
        dd = ok[ok["sample"] == "delisted"]
        c1 = len(d) >= 0.2 * max(len(a), 1)
        c2 = float((dd.years >= 5).mean()) if len(dd) else 0.0
        c3 = float(ok.missing.sum() / max(ok.exchange_days.sum(), 1)) if len(ok) else 1.0
        c4 = int(ok.bad_prices.sum()) if len(ok) else 0
        verdict.append(dict(market=mk, exchange=ex, active=len(a), delisted=len(d), delisted_share=round(len(d) / max(len(a), 1), 3),
                            sampled=len(ok), delisted_5y_share=round(c2, 2), missing_pct=round(100 * c3, 2),
                            zero_volume_pct=round(100 * ok.zero_volume.sum() / max(ok.exchange_days.sum(), 1), 2) if len(ok) else None,
                            bad_prices=c4, calendar_ok=cal is not None,
                            passes=bool(c1 and c2 >= 0.6 and c3 <= 0.05 and c4 == 0 and cal is not None)))
    pd.DataFrame(rows).to_csv("out/eodhd_retest_detail.csv", index=False)
    V = pd.DataFrame(verdict)
    V.to_csv("out/eodhd_retest_verdict.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n" + V.to_string(index=False))
    n = int(V.passes.sum())
    print(f"\n{n} of 6 exchanges pass → EODHD {'USED' if n == 6 else 'NOT used'} | API calls: {calls}")


if __name__ == "__main__":
    main()
