"""Phase 1 of the market-condition discovery study (TRIALS.md row 107): build the daily input panel.

  PYTHONPATH=. python -m regimes.discovery.data tiingo     # industry funds, sectors, cross-assets (Tiingo)
  PYTHONPATH=. python -m regimes.discovery.data macro      # FRED + VIX family (GitHub Actions: blocked in some sandboxes)
  PYTHONPATH=. python -m regimes.discovery.data world      # every market: index, local volatility index, currency, rates
  PYTHONPATH=. python -m regimes.discovery.data global_stocks   # per-market stock aggregates + top-50 stock returns (Actions)
  PYTHONPATH=. WIDE=<wide.pkl> python -m regimes.discovery.data stocks   # breadth etc. from all US stocks (local cache)
  PYTHONPATH=. python -m regimes.discovery.data report     # assemble the panel + data-quality report

Raw downloads and the panel go to data_cache/regimes/ (never committed to the public repo). Only the data-quality
report (out/regimes_data_quality.*: coverage, gaps, suspicious moves — no prices) is committed publicly.

No lookahead: market prices are known at that day's close (lag 0); FRED daily series are shifted 1 business day
(published the next morning). Weekly / revised series (e.g. NFCI) are NOT used.
"""
import os, io, sys, time, json, contextlib, urllib.request
import numpy as np, pandas as pd

CACHE = "data_cache/regimes"; os.makedirs(CACHE, exist_ok=True); os.makedirs("out", exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research terminal)"}
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)

# ------------------------------------------------------------------------------------------------ universe
# Matrix universe: Fidelity Select industry funds (single-industry mutual funds, daily NAV incl. distributions).
INDUSTRIES = {
    "fsaix": "Air transport", "fsavx": "Automotive", "fsrbx": "Banking", "fbiox": "Biotech", "fschx": "Chemicals",
    "fscsx": "Software", "fspcx": "Insurance", "fcyix": "Industrials", "fsdax": "Defense & aerospace",
    "fselx": "Semiconductors", "fsenx": "Energy", "fsesx": "Energy services", "fslex": "Environment",
    "fidsx": "Financials", "fdfax": "Consumer staples", "fsagx": "Gold miners", "fsphx": "Health care",
    "fshcx": "Health care services", "fshox": "Construction & housing", "fdcpx": "Tech hardware",
    "fsrpx": "Retailing", "fslbx": "Brokerage", "fsmex": "Medical devices", "fbmpx": "Communication services",
    "fnarx": "Natural resources", "fsdpx": "Materials", "fsptx": "Technology", "fstcx": "Telecom",
    "fsrfx": "Transportation", "fsutx": "Utilities", "fwrlx": "Wireless", "fscpx": "Consumer discretionary",
    "fphax": "Pharma", "fresx": "Real estate", "fscgx": "Industrial equipment", "fsvlx": "Consumer finance/fintech",
    "fsngx": "Natural gas", "fsdcx": "Communications equipment"}
SECTORS = {t: f"SPDR {t.upper()}" for t in ["xlb", "xle", "xlf", "xli", "xlk", "xlp", "xlu", "xlv", "xly"]}
ASSETS = {
    "spy": "S&P 500 ETF", "vfinx": "S&P 500 fund (1976)", "naesx": "US small caps fund", "iwm": "Russell 2000 ETF",
    "qqq": "Nasdaq 100 ETF", "vustx": "Long Treasury fund (1986)", "vfitx": "Intermediate Treasury fund (1991)",
    "vfisx": "Short Treasury fund", "tlt": "20y+ Treasury ETF", "ief": "7-10y Treasury ETF", "shy": "1-3y Treasury ETF",
    "vwesx": "Long investment-grade corporate fund", "lqd": "Investment-grade corporate ETF",
    "vwehx": "High-yield corporate fund (1980)", "hyg": "High-yield corporate ETF", "gld": "Gold ETF (2004)",
    "uup": "US dollar ETF (2007)", "dbc": "Commodities ETF (2006)", "pcrix": "Commodity fund (2002)",
    "efa": "Developed markets ex-US ETF", "eem": "Emerging markets ETF", "vgtsx": "International stock fund (1996)"}
FRED = {  # id: (name, kind) — kind 'level' (rates, spreads) or 'price'
    "DGS10": ("10y Treasury yield", "level"), "DGS2": ("2y Treasury yield", "level"),
    "DGS3MO": ("3m Treasury yield", "level"), "DFF": ("Fed funds rate", "level"),
    "BAA10Y": ("Baa corporate − 10y spread", "level"), "AAA10Y": ("Aaa corporate − 10y spread", "level"),
    "BAMLH0A0HYM2": ("High-yield OAS", "level"), "T10YIE": ("10y breakeven inflation", "level"),
    "DTWEXBGS": ("Broad dollar index", "price"), "DTWEXM": ("Major-currency dollar index (to 2019)", "price"),
    "DEXJPUS": ("Yen per dollar", "price"), "DCOILWTICO": ("WTI oil", "price")}
YAHOO = {"^VIX": "VIX", "^VIX3M": "VIX 3-month", "^VVIX": "VIX of VIX", "^SKEW": "SKEW", "^MOVE": "MOVE (bond volatility)",
         "GC=F": "Gold futures", "CL=F": "Oil futures"}


def _get(url, headers=None, tries=5):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers or UA), timeout=120).read()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))


# ------------------------------------------------------------------------------------------------ stages
def stage_tiingo():
    key = os.environ.get("TIINGO_API_KEY", "")
    hdr = dict(UA, **({"Authorization": f"Token {key}"} if key else {}))
    out = {}
    for t in list(INDUSTRIES) + list(SECTORS) + list(ASSETS):
        url = f"https://api.tiingo.com/tiingo/daily/{t}/prices?startDate=1975-01-01&format=json"
        for attempt in range(40):
            raw = _get(url, hdr)
            d = json.loads(raw)
            if isinstance(d, dict) and any(w in str(d.get("detail", "")).lower() for w in ("allocation", "rate limit", "too many")):
                log(f"{t}: Tiingo hourly limit — waiting 5 min"); time.sleep(300); continue
            break
        if not isinstance(d, list) or not d:
            log(f"{t}: NO DATA ({str(d)[:80]})"); continue
        df = pd.DataFrame(d); df.index = pd.to_datetime(df.date).dt.tz_localize(None).dt.normalize()
        out[t] = df.adjClose.astype(float)
        log(f"{t}: {len(df):,} days {df.index[0].date()} → {df.index[-1].date()}")
    pd.to_pickle(pd.DataFrame(out).sort_index(), f"{CACHE}/tiingo.pkl")


def stage_macro():
    out = {}
    for sid in FRED:
        try:
            d = pd.read_csv(io.BytesIO(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")))
            s = pd.to_numeric(d.iloc[:, 1], errors="coerce"); s.index = pd.to_datetime(d.iloc[:, 0])
            out[f"fred_{sid}"] = s.dropna()
            log(f"FRED {sid}: {s.notna().sum():,} values {s.dropna().index[0].date()} → {s.dropna().index[-1].date()}")
        except Exception as e:
            log(f"FRED {sid}: FAILED {str(e)[:80]}")
    import yfinance as yf
    for sym in YAHOO:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            d = yf.download(sym, start="1985-01-01", auto_adjust=True, progress=False)
        if not len(d):
            log(f"Yahoo {sym}: NO DATA"); continue
        c = d["Close"]; c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
        out[f"yh_{sym}"] = c.dropna(); log(f"Yahoo {sym}: {c.notna().sum():,} days from {c.dropna().index[0].date()}")
    pd.to_pickle(out, f"{CACHE}/macro.pkl")


# Every market gets its OWN conditions. Per market: main index (Yahoo), local volatility index where one exists,
# currency vs USD (FRED daily H.10 series where available, else Yahoo), long and short interest rates (FRED / OECD,
# MONTHLY, lagged 2 months for publication), and — for the 18 markets of the global stock universe — local breadth,
# dispersion and the daily returns of the 50 most-traded local stocks (for the per-market correlation matrix).
# Caveat fixed in advance: non-US stock lists are TODAY's listed companies (survivors), so stock-based inputs are
# biased in old crises; index, currency, volatility and rate inputs are not.
MARKETS = {  # name: (index, local volatility index or None, currency, FRED H.10 id or None (and whether it is USD per unit), OECD code)
    "US": ("^GSPC", "^VIX", "USD", None, "US"), "Canada": ("^GSPTSE", None, "CAD", ("DEXCAUS", False), "CA"),
    "Brazil": ("^BVSP", None, "BRL", ("DEXBZUS", False), "BR"), "Mexico": ("^MXX", None, "MXN", ("DEXMXUS", False), "MX"),
    "Argentina": ("^MERV", None, "ARS", None, None), "Chile": ("^IPSA", None, "CLP", None, "CL"),
    "UK": ("^FTSE", None, "GBP", ("DEXUSUK", True), "GB"), "Germany": ("^GDAXI", "^V1X", "EUR", ("DEXUSEU", True), "DE"),
    "France": ("^FCHI", None, "EUR", ("DEXUSEU", True), "FR"), "Netherlands": ("^AEX", None, "EUR", ("DEXUSEU", True), "NL"),
    "Spain": ("^IBEX", None, "EUR", ("DEXUSEU", True), "ES"), "Italy": ("FTSEMIB.MI", None, "EUR", ("DEXUSEU", True), "IT"),
    "Switzerland": ("^SSMI", None, "CHF", ("DEXSZUS", False), "CH"), "Sweden": ("^OMX", None, "SEK", ("DEXSDUS", False), "SE"),
    "Denmark": ("^OMXC25", None, "DKK", ("DEXDNUS", False), "DK"), "Norway": ("OBX.OL", None, "NOK", ("DEXNOUS", False), "NO"),
    "Euro area": ("^STOXX50E", "^V2TX", "EUR", ("DEXUSEU", True), "EA19"), "Poland": ("WIG20.WA", None, "PLN", None, "PL"),
    "Turkey": ("XU100.IS", None, "TRY", None, "TR"), "Israel": ("^TA125.TA", None, "ILS", None, "IL"),
    "South Africa": ("^J203.JO", None, "ZAR", ("DEXSFUS", False), "ZA"), "Saudi Arabia": ("^TASI.SR", None, "SAR", None, None),
    "Japan": ("^N225", "^JNIV", "JPY", ("DEXJPUS", False), "JP"), "Hong Kong": ("^HSI", "^VHSI", "HKD", ("DEXHKUS", False), None),
    "China": ("000001.SS", None, "CNY", ("DEXCHUS", False), "CN"), "Korea": ("^KS11", None, "KRW", ("DEXKOUS", False), "KR"),
    "Taiwan": ("^TWII", None, "TWD", ("DEXTAUS", False), None), "Australia": ("^AXJO", None, "AUD", ("DEXUSAL", True), "AU"),
    "New Zealand": ("^NZ50", None, "NZD", ("DEXUSNZ", True), "NZ"), "India": ("^BSESN", "^INDIAVIX", "INR", ("DEXINUS", False), "IN"),
    "Indonesia": ("^JKSE", None, "IDR", None, "ID"), "Malaysia": ("^KLSE", None, "MYR", ("DEXMAUS", False), None),
    "Singapore": ("^STI", None, "SGD", ("DEXSIUS", False), None), "Thailand": ("^SET.BK", None, "THB", ("DEXTHUS", False), None)}
STOCK_REGION = {"Canada": "ca", "UK": "gb", "Germany": "de", "France": "fr", "Netherlands": "nl", "Spain": "es", "Italy": "it",
                "Switzerland": "ch", "Sweden": "se", "Denmark": "dk", "Norway": "no", "Japan": "jp", "Australia": "au",
                "Hong Kong": "hk", "Singapore": "sg", "Korea": "kr"}          # + Finland, Belgium in the universe (no own index here)


def _yahoo_close(sym, start="1970-01-01"):
    import yfinance as yf
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        d = yf.download(sym, start=start, auto_adjust=True, progress=False)
    if not len(d):
        return None
    c = d["Close"]; c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
    c.index = pd.to_datetime(c.index).tz_localize(None)
    return c.dropna()


def _fred(sid):
    d = pd.read_csv(io.BytesIO(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")))
    s = pd.to_numeric(d.iloc[:, 1], errors="coerce"); s.index = pd.to_datetime(d.iloc[:, 0])
    return s.dropna()


def stage_world():
    out = {}
    for name, (idx, vol, cur, h10, oecd) in MARKETS.items():
        got = []
        c = _yahoo_close(idx)
        if c is not None:
            out[f"{name}|index"] = c; got.append(f"index {c.index[0].year}")
        if vol:
            v = _yahoo_close(vol)
            if v is not None:
                out[f"{name}|vol_index"] = v; got.append(f"vol {v.index[0].year}")
        if cur != "USD":
            fx = None
            if h10:
                try:
                    fx = _fred(h10[0]); fx = fx if h10[1] else 1 / fx       # USD per unit of local currency
                    fx = fx.shift(1, freq="B")                               # H.10 published the next day
                except Exception as e:
                    log(f"{name}: FRED {h10[0]} failed ({str(e)[:50]})")
            if fx is None:
                fx = _yahoo_close(f"{cur}USD=X")
            if fx is not None:
                out[f"{name}|fx_usd"] = fx; got.append(f"fx {fx.index[0].year}")
        if oecd:
            for kind, sid in (("long_rate", f"IRLTLT01{oecd}M156N"), ("short_rate", f"IR3TIB01{oecd}M156N")):
                try:
                    m = _fred(sid)
                    m.index = m.index + pd.offsets.MonthEnd(2)              # monthly value usable 2 months later
                    out[f"{name}|{kind}"] = m; got.append(f"{kind} {m.index[0].year}")
                except Exception:
                    pass
        log(f"{name}: " + (", ".join(got) or "NOTHING"))
    pd.to_pickle(out, f"{CACHE}/world.pkl")


def stage_global_stocks():
    from markets.run import global_data
    B, U, FX = global_data()
    reg = U.set_index("ticker").region.to_dict()
    out = {}
    for name, code in STOCK_REGION.items():
        ticks = [t for t in B if reg.get(t) == code]
        if len(ticks) < 30:
            log(f"{name}: only {len(ticks)} stocks — skipped"); continue
        C = pd.DataFrame({t: B[t].Close for t in ticks}).sort_index()
        V = pd.DataFrame({t: B[t].Close * B[t].Volume for t in ticks}).reindex(C.index)
        r = C.pct_change(fill_method=None); r = r.where((r > -0.5) & (r < 1.0))
        live = C.notna() & (C.rolling(60, min_periods=40).count() >= 40)
        n = live.sum(axis=1).replace(0, np.nan)
        A = pd.DataFrame(index=C.index)
        A["n_stocks"] = live.sum(axis=1)
        A["breadth_50d"] = ((C > C.rolling(50, min_periods=40).mean()) & live).sum(axis=1) / n
        A["breadth_200d"] = ((C > C.rolling(200, min_periods=150).mean()) & live).sum(axis=1) / n
        hi = C >= C.rolling(252, min_periods=200).max(); lo = C <= C.rolling(252, min_periods=200).min()
        A["new_high_minus_low"] = ((hi & live).sum(axis=1) - (lo & live).sum(axis=1)) / n
        A["dispersion"] = r.where(live.shift(1, fill_value=False)).std(axis=1)
        # top 50 by past 60-day traded value, re-picked at each month end (past data only)
        tv = V.rolling(60, min_periods=40).mean()
        picks = {}
        for d in C.index[C.index.to_series().dt.month.diff().fillna(0).ne(0).values]:
            row = tv.loc[:d].iloc[-1].dropna()
            picks[d] = list(row.sort_values(ascending=False).index[:50])
        out[name] = dict(aggregates=A, returns=r.astype("float32"), picks=picks)
        log(f"{name}: {len(ticks)} stocks, {C.index[0].date()} → {C.index[-1].date()}")
    pd.to_pickle(out, f"{CACHE}/global_stocks.pkl")


def stage_stocks():
    """Market-internal aggregates from every US stock (delisted included). Liquid = close > $5 and 20-day $vol > $10M."""
    adj, raw, dv = pd.read_pickle(os.environ.get("WIDE", "data_cache/cap_wide.pkl"))
    adj = adj.sort_index(); raw = raw.reindex(adj.index); dv = dv.reindex(adj.index)
    r = adj.pct_change(fill_method=None); r = r.where((r > -0.9) & (r < 3.0))
    liq = (raw > 5) & (dv > 10e6)
    n = liq.sum(axis=1).replace(0, np.nan)
    hi52 = adj >= adj.rolling(252, min_periods=200).max(); lo52 = adj <= adj.rolling(252, min_periods=200).min()
    rl = r.where(liq.shift(1, fill_value=False))
    A = pd.DataFrame(index=adj.index)
    A["n_liquid"] = liq.sum(axis=1)
    A["breadth_50d"] = ((adj > adj.rolling(50, min_periods=40).mean()) & liq).sum(axis=1) / n
    A["breadth_200d"] = ((adj > adj.rolling(200, min_periods=150).mean()) & liq).sum(axis=1) / n
    A["new_high_minus_low"] = ((hi52 & liq).sum(axis=1) - (lo52 & liq).sum(axis=1)) / n
    A["advance_share"] = (rl > 0).sum(axis=1) / rl.notna().sum(axis=1).replace(0, np.nan)
    A["dispersion"] = rl.std(axis=1)                           # cross-sectional spread of daily returns
    A["ew_return"] = rl.mean(axis=1)                           # equal-weight liquid market
    A["median_20d"] = (adj / adj.shift(20) - 1).where(liq).median(axis=1)
    A.to_pickle(f"{CACHE}/stocks.pkl")
    log(f"stocks aggregates: {A.index[0].date()} → {A.index[-1].date()}, liquid names median {A.n_liquid.median():.0f}")


# ------------------------------------------------------------------------------------------------ report
def quality(s, kind):
    s = s.dropna()
    row = dict(start=s.index[0].date() if len(s) else None, end=s.index[-1].date() if len(s) else None, days=len(s))
    if len(s) < 2:
        return row
    bd = pd.bdate_range(s.index[0], s.index[-1])
    row["missing_business_days_pct"] = round(100 * (1 - len(s.index.intersection(bd)) / len(bd)), 2)
    if kind == "price":
        r = s.pct_change().dropna()
        row["moves_over_15pct"] = int((r.abs() > 0.15).sum())
        row["largest_move_pct"] = round(100 * r.abs().max(), 1)
        row["stale_runs_5d"] = int(((r == 0).astype(int).groupby((r != 0).cumsum()).cumsum() == 5).sum())
    else:
        d = s.diff().dropna()
        row["largest_daily_change"] = round(d.abs().max(), 3)
    return row


def stage_report():
    rows, panel = [], {}
    def add(name, s, source, kind, lag=0):
        s = s.sort_index(); s = s[~s.index.duplicated()]
        if lag:
            s = s.shift(lag, freq="B")
        panel[name] = s
        rows.append(dict(series=name, source=source, kind=kind, publication_lag_days=lag, **quality(s, kind)))
    if os.path.exists(f"{CACHE}/tiingo.pkl"):
        T = pd.read_pickle(f"{CACHE}/tiingo.pkl")
        for t in T:
            label = INDUSTRIES.get(t) or SECTORS.get(t) or ASSETS.get(t)
            group = "industry" if t in INDUSTRIES else ("sector" if t in SECTORS else "asset")
            add(f"{group}:{t}", T[t], f"Tiingo ({label})", "price")
    if os.path.exists(f"{CACHE}/macro.pkl"):
        for k, s in pd.read_pickle(f"{CACHE}/macro.pkl").items():
            if k.startswith("fred_"):
                sid = k[5:]; name, kind = FRED[sid]
                add(f"macro:{sid}", s, f"FRED ({name})", kind, lag=1)
            else:
                sym = k[3:]; add(f"macro:{sym}", s, f"Yahoo ({YAHOO[sym]})", "price")
    if os.path.exists(f"{CACHE}/world.pkl"):
        for k, s in pd.read_pickle(f"{CACHE}/world.pkl").items():
            mk, kind = k.split("|")
            src = {"index": "Yahoo index", "vol_index": "Yahoo volatility index", "fx_usd": "FRED H.10 / Yahoo FX",
                   "long_rate": "FRED/OECD monthly (lag 2m)", "short_rate": "FRED/OECD monthly (lag 2m)"}[kind]
            add(f"world:{mk}:{kind}", s, src, "price" if kind in ("index", "fx_usd", "vol_index") else "level")
    if os.path.exists(f"{CACHE}/global_stocks.pkl"):
        for mk, d in pd.read_pickle(f"{CACHE}/global_stocks.pkl").items():
            for c in d["aggregates"]:
                add(f"world:{mk}:{c}", d["aggregates"][c], "Yahoo local stocks (today's listings)", "level")
    if os.path.exists(f"{CACHE}/stocks.pkl"):
        A = pd.read_pickle(f"{CACHE}/stocks.pkl")
        for c in A:
            add(f"stocks:{c}", A[c], "Tiingo all US stocks (aggregate)", "level")
    Q = pd.DataFrame(rows)
    Q.to_csv("out/regimes_data_quality.csv", index=False)
    P = pd.DataFrame(panel).sort_index()
    P = P[P.index >= "1980-01-01"]
    pd.to_pickle(P, f"{CACHE}/panel_raw.pkl")
    from regimes.discovery.clean import clean_panel
    P, usable, L = clean_panel(P, dict(zip(Q.series, Q.kind)))
    pd.to_pickle(P, f"{CACHE}/panel.pkl"); pd.to_pickle(usable, f"{CACHE}/usable.pkl")
    L.to_csv("out/regimes_data_cleaning.csv", index=False)
    log(f"cleaning: removed impossible {L.impossible.sum()}, spikes {L.spikes.sum()}, cross-source {L.cross_source.sum()}, "
        f"stale {L.stale.sum()}; filled gaps {L.filled_gaps.sum()}; grades {L.grade.value_counts().to_dict()}")
    # matrix-universe coverage over time (how many industry/sector/asset series exist each year)
    cov = P.notna().groupby(P.index.year).mean()
    groups = {g: [c for c in P if c.startswith(g + ":")] for g in ("industry", "sector", "asset", "macro", "stocks")}
    C = pd.DataFrame({g: (cov[cols] > 0.5).sum(axis=1) for g, cols in groups.items() if cols})
    for kind in ("index", "vol_index", "fx_usd", "long_rate", "breadth_50d"):
        cols = [c for c in P if c.startswith("world:") and c.endswith(":" + kind)]
        if cols:
            C[f"markets with {kind}"] = (cov[cols] > 0.5).sum(axis=1)
    # per market: which inputs exist and from when → decides whether a market gets its own catalogue (≥ 15 years of index)
    mk_rows = []
    for mk in sorted({c.split(":")[1] for c in P if c.startswith("world:")}):
        cols = {c.split(":")[2]: P[c].dropna() for c in P if c.startswith(f"world:{mk}:")}
        ix = cols.get("index")
        yrs = (ix.index[-1] - ix.index[0]).days / 365.25 if ix is not None and len(ix) else 0
        mk_rows.append(dict(market=mk, index_years=round(yrs, 1), own_catalogue=yrs >= 15,
                            **{f"{k}_from": (v.index[0].year if len(v) else None) for k, v in cols.items()}))
    M = pd.DataFrame(mk_rows); M.to_csv("out/regimes_data_markets.csv", index=False)
    C.to_csv("out/regimes_data_coverage_by_year.csv")
    lines = ["# Phase 1 data quality (row 107) — no prices, coverage only", "",
             f"Panel: {P.shape[1]} series, {P.index[0].date()} → {P.index[-1].date()}", "",
             "## Series available per year", "", C.to_markdown(), "",
             "## Markets (own catalogue needs ≥ 15 years of index history)", "", M.to_markdown(index=False), "",
             "## Reliability filter (clean.py rules R1–R8): values removed / filled and grade per series", "",
             L.to_markdown(index=False), "",
             "## Every series (before cleaning)", "", Q.to_markdown(index=False)]
    open("out/regimes_data_quality.md", "w").write("\n".join(lines) + "\n")
    log(f"panel {P.shape}, report out/regimes_data_quality.md")
    print(C.to_string())


if __name__ == "__main__":
    {"tiingo": stage_tiingo, "macro": stage_macro, "world": stage_world, "global_stocks": stage_global_stocks, "stocks": stage_stocks,
     "report": stage_report}[sys.argv[1]]()
