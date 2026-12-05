"""Event / stress awareness data — everything that can shift the stock market, as daily numbers.

FREE sources (used now, all with long history so they can be backtested):
  * Yahoo:  VIX, VIX3M (3-month VIX, from 2006), VVIX (volatility of VIX, 2007), SKEW (crash-insurance price)
  * FRED (St. Louis Fed): BAA10Y credit spread, T10Y3M yield curve, NFCI and STLFSI4 financial-stress
    indexes, ICSA weekly jobless claims
  * Baker-Bloom-Davis daily Economic Policy Uncertainty index (policyuncertainty.com)
  * Caldara-Iacoviello daily Geopolitical Risk index (matteoiacoviello.com) — wars, terror, tensions
  * Federal Reserve: FOMC meeting dates 2000–next year (federalreserve.gov), incl. FUTURE scheduled dates

PAID adapters (switched on when the key is set in the environment, e.g. EODHD_API_KEY):
  * EODHD earnings calendar, economic-events calendar (CPI, jobs, GDP… with consensus vs actual),
    news sentiment per ticker. Not used in backtests (no history here yet) — awareness only.

No lookahead: every series is shifted by its PUBLICATION delay, so the value on day t is what was
actually public by the US close of day t:
  daily market data 0 days · FRED daily 1 day · policy uncertainty 2 days · geopolitical risk 7 days ·
  weekly NFCI / STLFSI4 / claims: 7 calendar days after the week they describe.
Caveat: NFCI is revised every week and only today's version is free (no vintage data), so its
backtest use is slightly optimistic. It is therefore one input among many, never decisive.
"""
import os, re, io, json, time, datetime as dt, urllib.request, contextlib
import numpy as np, pandas as pd, yfinance as yf

CACHE = "data_cache"; os.makedirs(CACHE, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research client)"}

def _get(url, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))

def _cached(name, fn, max_age_days=1):
    f = f"{CACHE}/aw_{name}.pkl"
    if os.path.exists(f) and (time.time() - os.path.getmtime(f)) < max_age_days * 86400:
        return pd.read_pickle(f)
    try:
        out = fn()
        pd.to_pickle(out, f)
        return out
    except Exception as e:                       # offline → use the last good copy, say so
        if os.path.exists(f):
            print(f"  [awareness] {name}: download failed ({str(e)[:60]}), using cached copy")
            return pd.read_pickle(f)
        raise

# ---------------------------------------------------------------- free sources
def fred(series_id):
    def fn():
        d = pd.read_csv(io.BytesIO(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}")))
        s = pd.to_numeric(d.iloc[:, 1], errors="coerce"); s.index = pd.to_datetime(d.iloc[:, 0])
        return s.dropna()
    return _cached(f"fred_{series_id}", fn)

def yahoo(symbols):
    def fn():
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            d = yf.download(symbols, start="1990-01-01", auto_adjust=True, progress=False)["Close"]
        return d
    return _cached("yahoo_" + "_".join(s.strip("^") for s in symbols), fn)

def policy_uncertainty():
    def fn():
        d = pd.read_csv(io.BytesIO(_get("https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv")))
        s = d.daily_policy_index.astype(float)
        s.index = pd.to_datetime(dict(year=d.year, month=d.month, day=d.day))
        return s
    return _cached("epu", fn)

def geopolitical_risk():
    def fn():
        d = pd.read_excel(io.BytesIO(_get("https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls")))
        s = d.GPRD.astype(float); s.index = pd.to_datetime(d.DAY.astype(str), format="%Y%m%d")
        return s.dropna()
    return _cached("gpr", fn, max_age_days=3)

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}

def _last_day(year, text):
    """'January 31-February 1' / 'June 29-30' / 'March 22' → decision (last) day."""
    text = text.lower().replace("*", "").strip()
    parts = re.findall(r"([a-z]+)?\s*(\d{1,2})", text)
    month = None
    for mo, dd in parts:
        if mo in MONTHS:
            month = MONTHS[mo]
    if month is None:
        return None
    return pd.Timestamp(year, month, int(parts[-1][1]))

def fomc_dates():
    """Scheduled FOMC decision days (unscheduled conference calls excluded), 2000 → next year."""
    def fn():
        days = []
        this_year = dt.date.today().year
        for y in range(2000, this_year):
            try:
                h = _get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm", tries=1).decode("utf-8", "ignore")
            except Exception:
                continue                                  # recent years live on the calendar page below
            for m in re.finditer(r"<h5[^>]*>(.*?)</h5>", h, re.S):
                t = re.sub("<.*?>", "", m.group(1))
                if "Meeting" in t and "Conference" not in t and "unscheduled" not in t.lower():
                    d = _last_day(y, t.split("Meeting")[0])
                    if d is not None:
                        days.append(d)
        h = _get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm").decode("utf-8", "ignore")
        chunks = re.split(r"(\d{4}) FOMC Meetings", h)
        for i in range(1, len(chunks) - 1, 2):
            y = int(chunks[i]); body = chunks[i + 1]
            for mo, dd in re.findall(r'fomc-meeting__month[^>]*><strong>([^<]+)</strong>.*?fomc-meeting__date[^>]*>([^<]+)<',
                                     body, re.S):
                if "unscheduled" in dd.lower() or "notation" in dd.lower():
                    continue
                first_month = mo.split("/")[0].strip()
                last_month = mo.split("/")[-1].strip()
                nums = re.findall(r"\d{1,2}", dd)
                if nums and last_month.lower() in MONTHS:
                    days.append(pd.Timestamp(y, MONTHS[last_month.lower()], int(nums[-1])))
        return pd.DatetimeIndex(sorted(set(days)))
    return _cached("fomc", fn, max_age_days=7)

# ---------------------------------------------------------------- paid adapters (awareness only)
def eodhd(path, **params):
    """Call the EODHD API if EODHD_API_KEY is set; otherwise None. Example paths:
       'calendar/earnings' (from, to) · 'economic-events' (from, to, country='US') · 'sentiments' (s='AAPL.US')."""
    key = os.environ.get("EODHD_API_KEY")
    if not key:
        return None
    q = "&".join(f"{k}={v}" for k, v in {**params, "api_token": key, "fmt": "json"}.items())
    return json.loads(_get(f"https://eodhd.com/api/{path}?{q}"))

def upcoming_events(days=7):
    """Next week's earnings + macro events (paid). Returns a small DataFrame, or None without a key."""
    a, b = dt.date.today(), dt.date.today() + dt.timedelta(days=days)
    ev = eodhd("economic-events", **{"from": a, "to": b, "country": "US"})
    er = eodhd("calendar/earnings", **{"from": a, "to": b})
    if ev is None and er is None:
        return None
    rows = [dict(date=e.get("date"), kind="macro", what=e.get("type"), estimate=e.get("estimate"),
                 previous=e.get("previous")) for e in (ev or [])]
    rows += [dict(date=e.get("report_date"), kind="earnings", what=e.get("code"), estimate=e.get("estimate"))
             for e in ((er or {}).get("earnings", []) if isinstance(er, dict) else [])]
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- assemble on trading days
def _on(dates, s, lag_days=0, calendar=False):
    """Value public by the close of each trading day: shift by publication delay, then forward-fill."""
    s = s.copy()
    s.index = s.index + (pd.Timedelta(days=lag_days) if calendar else pd.offsets.BDay(lag_days))
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(dates)).ffill().reindex(dates)

def build(dates):
    """DataFrame of raw awareness inputs on the given trading days (all known by that day's close)."""
    y = yahoo(["^VIX", "^VIX3M", "^VVIX", "^SKEW"])
    out = pd.DataFrame(index=dates)
    out["vix"] = _on(dates, y["^VIX"].dropna())
    out["vix_term"] = _on(dates, (y["^VIX"] / y["^VIX3M"]).dropna())          # > 1 = short-term panic
    out["vvix"] = _on(dates, y["^VVIX"].dropna())
    out["skew"] = _on(dates, y["^SKEW"].dropna())
    out["credit"] = _on(dates, fred("BAA10Y"), 1)
    out["credit_chg"] = out.credit - out.credit.shift(20)
    out["curve"] = _on(dates, fred("T10Y3M"), 1)
    out["nfci"] = _on(dates, fred("NFCI"), 7, calendar=True)
    out["stlfsi"] = _on(dates, fred("STLFSI4"), 7, calendar=True)
    cl = fred("ICSA")
    out["claims_chg"] = _on(dates, cl.rolling(4).mean().pct_change(13), 7, calendar=True)   # 4-wk avg vs 13 wks ago
    epu = policy_uncertainty()
    out["epu"] = _on(dates, np.log(epu.rolling(10).mean()), 2)
    gpr = geopolitical_risk()
    out["gpr"] = _on(dates, np.log(gpr.rolling(10).mean()), 7, calendar=True)
    fd = fomc_dates()
    pos = np.searchsorted(fd.values, dates.values)                          # next decision day on/after t
    nxt = pd.Series([fd[p] if p < len(fd) else pd.NaT for p in pos], index=dates)
    out["days_to_fomc"] = [np.busday_count(d.date(), n.date()) if pd.notna(n) else np.nan for d, n in zip(dates, nxt)]
    out["fomc_day"] = (out.days_to_fomc == 0).astype(float)
    return out

if __name__ == "__main__":
    d = yf.download("SPY", start="1998-01-01", progress=False, auto_adjust=True).index
    A = build(d)
    print(A.tail(5).round(2).to_string())
    print("\nfirst valid date per input:"); print(A.apply(lambda s: s.first_valid_index()).to_string())
    print(f"\nFOMC decision days: {len(fomc_dates())}, next: {[x.date() for x in fomc_dates() if x >= pd.Timestamp.today()][:4]}")
    ev = upcoming_events()
    print("paid calendar:", "no EODHD_API_KEY set (free mode)" if ev is None else ev.head(20).to_string())
