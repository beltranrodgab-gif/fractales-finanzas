"""Phase 1 of the market-condition discovery study (TRIALS.md row 107): build the daily input panel.

  PYTHONPATH=. python -m regimes.discovery.data tiingo     # industry funds, sectors, cross-assets (Tiingo)
  PYTHONPATH=. python -m regimes.discovery.data macro      # FRED + VIX family (GitHub Actions: blocked in some sandboxes)
  PYTHONPATH=. python -m regimes.discovery.data world      # every market: index, local volatility index, currency, rates
  PYTHONPATH=. python -m regimes.discovery.data global_stocks   # per-market industries, aggregates, top-50 stocks (Yahoo)
  PYTHONPATH=. python -m regimes.discovery.data china      # China A-shares from Tiingo (delisted included)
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
# Tiingo (paid subscription): a SECOND, USD-based source for every market (cross-checks the Yahoo index) and a
# global industry layer.
COUNTRY_ETF = {"Australia": "ewa", "Canada": "ewc", "Sweden": "ewd", "Germany": "ewg", "Hong Kong": "ewh", "Italy": "ewi",
               "Japan": "ewj", "Belgium": "ewk", "Switzerland": "ewl", "Malaysia": "ewm", "Netherlands": "ewn",
               "Austria": "ewo", "Spain": "ewp", "France": "ewq", "Singapore": "ews", "UK": "ewu", "Mexico": "eww",
               "Korea": "ewy", "Taiwan": "ewt", "Brazil": "ewz", "South Africa": "eza", "China": "fxi", "Chile": "ech",
               "Turkey": "tur", "Israel": "eis", "Thailand": "thd", "Indonesia": "eido", "Poland": "epol",
               "New Zealand": "enzl", "Argentina": "argt", "Norway": "enor", "Denmark": "eden", "India": "inda",
               "Saudi Arabia": "ksa"}
COUNTRY_FUND = {"fpbfx": "Pacific Basin fund (1986)", "ficdx": "Canada fund (1990)", "femkx": "Emerging markets fund (1990)",
                "fjpnx": "Japan fund (1992)", "fseax": "Emerging Asia fund (1993)", "flatx": "Latin America fund (1993)",
                "fnorx": "Nordic fund (1995)", "fhkcx": "China region fund (1996)"}
GLOBAL_SECTOR = {"ixn": "Global technology", "ixg": "Global financials", "ixj": "Global health care", "ixc": "Global energy",
                 "ixp": "Global telecom", "mxi": "Global materials", "exi": "Global industrials",
                 "kxi": "Global consumer staples", "rxi": "Global consumer discretionary", "jxi": "Global utilities"}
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
    for t in list(INDUSTRIES) + list(SECTORS) + list(ASSETS) + list(COUNTRY_ETF.values()) + list(COUNTRY_FUND) + list(GLOBAL_SECTOR):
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


# Industries in every market: Yahoo's screener lists each market's stocks by sector (and industry when given).
# Each market × sector gets an equal-weight index built from FILTERED member stocks (rules S1–S6, fixed in advance):
#   S1 members: up to 60 largest stocks per market × sector (today's listings = survivors → grade C);
#      a stock counts on a day only if it traded on ≥ 80% of the past 60 days and its past-60-day median traded value
#      is in the top 60 of its market × sector;
#   S2 daily returns beyond −50% / +100% removed; lonely spike-and-revert moves > 20% (≥ 80% reversed next day, NOT
#      matched by ≥ 3 peers in the same market × sector) removed;
#   S3 a close unchanged ≥ 5 days in a row → those days removed (not really trading);
#   S4 member returns winsorized at the 1st / 99th percentile of that day's members when ≥ 20 members;
#   S5 the index exists on a day only with ≥ 8 members (finer industries likewise need ≥ 8);
#   S6 sanity: the past-year correlation of each sector index with its market index is reported; < 0.3 is flagged.
# The same aggregates as before (breadth, new highs − lows, dispersion) and the top-50 stock returns per market
# (for the per-market correlation matrix) are built from the same filtered stocks.
YAHOO_SECTORS = ["Technology", "Financial Services", "Healthcare", "Consumer Cyclical", "Industrials",
                 "Communication Services", "Consumer Defensive", "Energy", "Basic Materials", "Real Estate", "Utilities"]
YAHOO_REGION = {"US": "us", "Canada": "ca", "Brazil": "br", "Mexico": "mx", "Argentina": "ar", "Chile": "cl", "UK": "gb",
                "Germany": "de", "France": "fr", "Netherlands": "nl", "Spain": "es", "Italy": "it", "Switzerland": "ch",
                "Sweden": "se", "Denmark": "dk", "Norway": "no", "Finland": "fi", "Belgium": "be", "Poland": "pl",
                "Turkey": "tr", "Israel": "il", "South Africa": "za", "Saudi Arabia": "sa", "Japan": "jp",
                "Hong Kong": "hk", "China": "cn", "Korea": "kr", "Taiwan": "tw", "Australia": "au", "New Zealand": "nz",
                "India": "in", "Indonesia": "id", "Malaysia": "my", "Singapore": "sg", "Thailand": "th"}
PER_SECTOR, MIN_MEMBERS = 60, 8


def global_universe_by_sector():
    f = f"{CACHE}/universe_sectors.csv"
    if os.path.exists(f):
        return pd.read_csv(f, keep_default_na=False)
    import yfinance as yf
    from yfinance import EquityQuery as Q
    rows = []
    for mk, reg in YAHOO_REGION.items():
        n0 = len(rows)
        for sec in YAHOO_SECTORS:
            try:
                res = yf.screen(Q("and", [Q("eq", ["region", reg]), Q("eq", ["sector", sec])]), size=PER_SECTOR,
                                sortField="intradaymarketcap", sortAsc=False)
            except Exception as e:
                log(f"  screener {mk}/{sec}: {str(e)[:60]}"); continue
            for x in (res.get("quotes", []) if isinstance(res, dict) else []):
                if x.get("quoteType", "EQUITY") == "EQUITY" and x.get("symbol"):
                    rows.append(dict(ticker=x["symbol"], market=mk, sector=sec, industry=x.get("industry", "") or "",
                                     currency=x.get("currency", "")))
        log(f"  universe {mk}: {len(rows) - n0} stocks")
    U = pd.DataFrame(rows).drop_duplicates("ticker")
    U.to_csv(f, index=False)
    return U


def _filter_members(C, V, top=PER_SECTOR):
    """S1–S4 on one market × sector (or a whole market). C closes, V traded value. Returns filtered daily returns."""
    r = C.pct_change(fill_method=None)
    r = r.where((r > -0.5) & (r < 1.0))                                            # S2 hard bounds
    x = np.log1p(r)
    lone = (r.abs() > 0.20) & (np.sign(x) != np.sign(x.shift(-1))) & ((x + x.shift(-1)).abs() <= 0.2 * x.abs())
    same_dir = r.apply(lambda col: ((np.sign(r).eq(np.sign(col), axis=0)) & (r.abs().ge(0.5 * col.abs(), axis=0))).sum(axis=1) - 1)
    r = r.mask(lone & (same_dir < 3))                                              # S2 lonely spikes
    same = C.diff() == 0; grp = (~same).cumsum()
    run = same.apply(lambda col: col.groupby(grp[col.name]).transform("sum"))
    r = r.mask(same & (run >= 4))                                                  # S3 stale ≥ 5 days
    traded = (V > 0).rolling(60, min_periods=40).mean() >= 0.8                     # S1 really trading
    rank = V.rolling(60, min_periods=40).median().rank(axis=1, ascending=False)
    ok = (traded & (rank <= top) if top else traded).shift(1, fill_value=False)
    r = r.where(ok)
    n = r.notna().sum(axis=1)
    lo = r.quantile(0.01, axis=1); hi = r.quantile(0.99, axis=1)                    # S4 winsorize (≥ 20 members)
    r = r.where(n.lt(20).values[:, None] | r.ge(lo, axis=0) | r.isna(), lo, axis=0)
    r = r.where(n.lt(20).values[:, None] | r.le(hi, axis=0) | r.isna(), hi, axis=0)
    return r


def stage_global_stocks():
    from markets.run import ydl
    U = global_universe_by_sector()
    log(f"universe: {len(U):,} stocks in {U.market.nunique()} markets")
    B = ydl(sorted(U[U.market != "China"].ticker), start="1990-01-01")
    W = pd.read_pickle(f"{CACHE}/world.pkl") if os.path.exists(f"{CACHE}/world.pkl") else {}
    TI = pd.read_pickle(f"{CACHE}/tiingo.pkl") if os.path.exists(f"{CACHE}/tiingo.pkl") else None
    out = {}
    for mk, g in U.groupby("market"):
        if mk == "China":
            continue                                   # China stocks come from Tiingo (delisted included): stage china
        ticks = [t for t in g.ticker if t in B]
        if len(ticks) < 30:
            log(f"{mk}: only {len(ticks)} stocks with data — skipped"); continue
        C = pd.DataFrame({t: B[t].Close for t in ticks}).sort_index()
        V = pd.DataFrame({t: B[t].Close * B[t].Volume for t in ticks}).reindex(C.index)
        sec_of = g.set_index("ticker").sector.to_dict(); ind_of = g.set_index("ticker").industry.to_dict()
        local = W.get(f"{mk}|index")
        if (local is None or len(local) < 500) and COUNTRY_ETF.get(mk) and TI is not None and COUNTRY_ETF[mk] in TI:
            local = TI[COUNTRY_ETF[mk]].dropna()                                  # Tiingo country ETF (USD)
        home = _home_mask(C, local, W.get("US|index")) if mk != "US" else None
        out[mk] = _market_block(C, V, sec_of, ind_of, home); I = out[mk]["industries"]
        if home is not None:
            log(f"  {mk}: S7 excluded {int((~home & C.notna()).sum().sum() / max(C.notna().sum().sum(), 1) * 100)}% of stock-days "
                f"(behave like US stocks), e.g. {', '.join(list(C.columns[(~home & C.notna()).mean() > 0.5])[:5])}")
        log(f"{mk}: {len(ticks)} stocks, {sum(k.startswith('sector:') for k in I)} sector + "
            f"{sum(k.startswith('industry:') for k in I)} industry indexes, from {C.index[0].date()}")
    pd.to_pickle(out, f"{CACHE}/global_stocks.pkl")


def _home_mask(C, local, us):
    """S7 (amendments F, F2): a stock is NOT counted for its market on day t if, over the past 250 days (to t−1), it is
    clearly US-like: correlation with the US S&P 500 ≥ 0.3 AND ≥ its correlation with the local index + 0.1. Removes
    foreign companies' local listings and receipts (Brazilian BDRs, Mexican/Argentine listings of US firms) without
    dropping thinly traded local stocks that correlate weakly with everything. Local index = Yahoo index, or the
    Tiingo country ETF where Yahoo has none. No index at all → no mask."""
    if local is None or us is None:
        return None
    r = C.pct_change(fill_method=None)
    lr = local.reindex(C.index).ffill(limit=3).pct_change(fill_method=None)
    ur = us.reindex(C.index).ffill(limit=3).pct_change(fill_method=None)
    cl = r.rolling(250, min_periods=120).corr(lr); cu = r.rolling(250, min_periods=120).corr(ur)
    us_like = (cu >= 0.3) & (cu >= cl.fillna(0) + 0.1)
    return (~us_like).shift(1).fillna(True).astype(bool)


def _market_block(C, V, sec_of, ind_of, home=None):
    """Filtered stocks → sector / industry indexes, aggregates, top-50 picks (shared by Yahoo markets and China)."""
    if home is not None:
        C = C.where(home)                              # S7: not counted while it behaves like a US stock
    ticks = list(C.columns)
    R = pd.DataFrame(index=C.index, columns=ticks, dtype=float); idx_s, idx_n = {}, {}
    for sec in YAHOO_SECTORS:
        cols = [t for t in ticks if sec_of.get(t) == sec]
        if len(cols) < MIN_MEMBERS:
            continue
        rr = _filter_members(C[cols], V[cols]); n = rr.notna().sum(axis=1)
        idx_s[f"sector:{sec}"] = rr.mean(axis=1).where(n >= MIN_MEMBERS); idx_n[f"sector:{sec}"] = n
        R[cols] = rr
    rest = [t for t in ticks if sec_of.get(t) not in YAHOO_SECTORS]
    for i in range(0, len(rest), 300):                                   # unlabelled (e.g. delisted) stocks: market only
        part = rest[i:i + 300]
        R[part] = _filter_members(C[part], V[part], top=None)
    for ind in sorted({i for i in ind_of.values() if i}):
        cols = [t for t in ticks if ind_of.get(t) == ind]
        if len(cols) < MIN_MEMBERS:
            continue
        rr = R[cols]; n = rr.notna().sum(axis=1)
        idx_s[f"industry:{ind}"] = rr.mean(axis=1).where(n >= MIN_MEMBERS); idx_n[f"industry:{ind}"] = n
    live = R.notna(); n = live.sum(axis=1).replace(0, np.nan)
    A = pd.DataFrame(index=C.index)
    A["n_stocks"] = live.sum(axis=1)
    A["breadth_50d"] = ((C > C.rolling(50, min_periods=40).mean()) & live).sum(axis=1) / n
    A["breadth_200d"] = ((C > C.rolling(200, min_periods=150).mean()) & live).sum(axis=1) / n
    hi = C >= C.rolling(252, min_periods=200).max(); lo = C <= C.rolling(252, min_periods=200).min()
    A["new_high_minus_low"] = ((hi & live).sum(axis=1) - (lo & live).sum(axis=1)) / n
    A["dispersion"] = R.std(axis=1)
    tv = V.rolling(60, min_periods=40).mean(); picks = {}
    for d in C.index[C.index.to_series().dt.month.diff().fillna(0).ne(0).values]:
        picks[d] = list(tv.loc[:d].iloc[-1].dropna().sort_values(ascending=False).index[:50])
    return dict(aggregates=A, industries=pd.DataFrame(idx_s), members=pd.DataFrame(idx_n), returns=R.astype("float32"), picks=picks)


def stage_china():
    """China A-shares from Tiingo (Shanghai + Shenzhen, delisted included); sector labels from Yahoo where known."""
    import zipfile
    zf = io.BytesIO(_get("https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"))
    T = pd.read_csv(zf, compression="zip"); T = T[T.exchange.isin(["SHE", "SHG"]) & (T.assetType == "Stock") & T.endDate.notna()]
    T = T[pd.to_datetime(T.endDate) >= "2000-06-01"]
    log(f"China: {len(T):,} A-share tickers in Tiingo ({(pd.to_datetime(T.endDate) < '2026-06-01').sum()} no longer trading)")
    key = os.environ.get("TIINGO_API_KEY", ""); hdr = dict(UA, **({"Authorization": f"Token {key}"} if key else {}))
    f = f"{CACHE}/china_raw.pkl"; got = pd.read_pickle(f) if os.path.exists(f) else {}
    for k, t in enumerate(sorted(set(T.ticker.astype(str)) - set(got))):
        for attempt in range(40):
            try:
                d = json.loads(_get(f"https://api.tiingo.com/tiingo/daily/{t}/prices?startDate=1999-01-01&format=json", hdr))
            except Exception:
                d = None; break
            if isinstance(d, dict) and any(w in str(d.get("detail", "")).lower() for w in ("allocation", "rate limit", "too many")):
                log("Tiingo hourly limit — waiting 5 min"); pd.to_pickle(got, f); time.sleep(300); continue
            break
        if isinstance(d, list) and len(d) > 250:
            df = pd.DataFrame(d); df.index = pd.to_datetime(df.date).dt.tz_localize(None).dt.normalize()
            got[t] = df[["adjClose", "close", "volume"]].astype("float32")
        else:
            got[t] = None
        if k % 500 == 0:
            log(f"  China {k:,}/{len(T):,}"); pd.to_pickle(got, f)
    pd.to_pickle(got, f)
    got = {t: d for t, d in got.items() if d is not None}
    C = pd.DataFrame({t: d.adjClose for t, d in got.items()}).sort_index()
    V = pd.DataFrame({t: d.close * d.volume for t, d in got.items()}).reindex(C.index)
    U = global_universe_by_sector(); U = U[U.market == "China"].copy()
    U["code"] = U.ticker.str.split(".").str[0]
    sec_of = U.set_index("code").sector.to_dict(); ind_of = U.set_index("code").industry.to_dict()
    out = {"China": _market_block(C, V, sec_of, ind_of)}
    log(f"China: {C.shape[1]:,} stocks with data, {sum(c in sec_of for c in C):,} with a sector label")
    pd.to_pickle(out, f"{CACHE}/china_stocks.pkl")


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


ETF_AS_INDEX = set()


def stage_report():
    rows, panel = [], {}
    def add(name, s, source, kind, lag=0):
        s = s.dropna(); s.index = pd.to_datetime(s.index).tz_localize(None).normalize() if getattr(s.index, "tz", None) else pd.to_datetime(s.index).normalize()
        s = s.sort_index(); s = s[~s.index.duplicated(keep="last")]
        if lag:
            s = s.shift(lag, freq="B")                       # a weekend value shifts onto Monday: keep the latest
            s = s[~s.index.duplicated(keep="last")]
        panel[name] = s
        rows.append(dict(series=name, source=source, kind=kind, publication_lag_days=lag, **quality(s, kind)))
    if os.path.exists(f"{CACHE}/tiingo.pkl"):
        T = pd.read_pickle(f"{CACHE}/tiingo.pkl")
        for t in T:
            etf_mk = {v: k for k, v in COUNTRY_ETF.items()}
            label = (INDUSTRIES.get(t) or SECTORS.get(t) or ASSETS.get(t) or COUNTRY_FUND.get(t) or GLOBAL_SECTOR.get(t)
                     or f"{etf_mk.get(t)} country ETF")
            group = ("industry" if t in INDUSTRIES else "sector" if t in SECTORS else "country_etf" if t in etf_mk
                     else "country_fund" if t in COUNTRY_FUND else "global_sector" if t in GLOBAL_SECTOR else "asset")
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
    sanity = []
    blocks = {}
    for fn in ("global_stocks.pkl", "china_stocks.pkl"):
        if os.path.exists(f"{CACHE}/{fn}"):
            blocks.update(pd.read_pickle(f"{CACHE}/{fn}"))
    if blocks:
        W = pd.read_pickle(f"{CACHE}/world.pkl") if os.path.exists(f"{CACHE}/world.pkl") else {}
        for mk, d in blocks.items():
            for c in d["aggregates"]:
                add(f"world:{mk}:{c}", d["aggregates"][c], "Yahoo local stocks (today's listings)", "level")
            mret = W[f"{mk}|index"].pct_change() if f"{mk}|index" in W else None
            for c in d["industries"]:
                r = d["industries"][c]
                lvl = (1 + r.fillna(0)).cumprod().where(r.notna())                  # index level, NaN where < 8 members
                add(f"world:{mk}:{c}", lvl, "built from filtered local stocks (S1–S6)", "price")
                if mret is not None:
                    j = pd.concat([r, mret], axis=1).dropna().iloc[-252:]
                    corr = j.corr().iloc[0, 1] if len(j) > 100 else np.nan
                    sanity.append(dict(market=mk, index=c, members_median=float(d["members"][c][d["members"][c] > 0].median()),
                                       from_year=int(r.first_valid_index().year) if r.notna().any() else None,
                                       corr_with_market_last_year=corr, flagged=bool(corr < 0.3) if corr == corr else None))
    if sanity:
        pd.DataFrame(sanity).to_csv("out/regimes_data_industries.csv", index=False)
    if os.path.exists(f"{CACHE}/stocks.pkl"):
        A = pd.read_pickle(f"{CACHE}/stocks.pkl")
        for c in A:
            add(f"stocks:{c}", A[c], "Tiingo all US stocks (aggregate)", "level")
    P = pd.DataFrame(panel).sort_index()
    P = P[P.index >= "1980-01-01"]
    # Amendment E: where the Yahoo index is missing or < 15 years, the Tiingo country ETF (USD) becomes the market's
    # index if it is longer (grade B). China: the cross-check ETF (FXI) holds Hong Kong-listed shares, not A-shares,
    # so China is excluded from the cross-check.
    for mk, etf in COUNTRY_ETF.items():
        ic, ec = f"world:{mk}:index", f"country_etf:{etf}"
        if ec not in P:
            continue
        yi = P[ic].dropna() if ic in P else pd.Series(dtype=float)
        ye = P[ec].dropna()
        span = lambda x: (x.index[-1] - x.index[0]).days / 365.25 if len(x) > 1 else 0
        if span(yi) < 15 and span(ye) > span(yi):
            P[ic] = P[ec]
            rows.append(dict(series=ic, source=f"Tiingo {etf.upper()} (country ETF in USD, replaces a short/missing Yahoo index)",
                             kind="price", publication_lag_days=0, **quality(P[ic], "price")))
            log(f"{mk}: index from {etf.upper()} ({span(ye):.0f} years) instead of Yahoo ({span(yi):.0f} years)")
            ETF_AS_INDEX.add(mk)
    Q = pd.DataFrame(rows).drop_duplicates("series", keep="last")
    Q.to_csv("out/regimes_data_quality.csv", index=False)
    pd.to_pickle(P, f"{CACHE}/panel_raw.pkl")
    from regimes.discovery.clean import clean_panel
    related = {}
    for mk in {c.split(":")[1] for c in P if c.startswith("world:")} | set(COUNTRY_ETF):
        grp = [c for c in P if c.startswith(f"world:{mk}:") and c.split(":")[2] in ("index", "fx_usd", "vol_index", "sector", "industry")]
        if mk in COUNTRY_ETF and f"country_etf:{COUNTRY_ETF[mk]}" in P:
            grp.append(f"country_etf:{COUNTRY_ETF[mk]}")
        for c in grp:
            related[c] = [g for g in grp if g != c]
    P, usable, L = clean_panel(P, dict(zip(Q.series, Q.kind)), related)
    pd.to_pickle(P, f"{CACHE}/panel.pkl"); pd.to_pickle(usable, f"{CACHE}/usable.pkl")
    # Second-source check for every market: Yahoo local index × FX (USD) vs the Tiingo country ETF, over 5 days
    # (daily returns differ because markets close at different hours). Agreement = |5-day difference| ≤ 5 points.
    # Only 2 sources → nothing removed; agreement ≥ 95% upgrades the index to grade A, < 80% marks it grade C.
    xc = []
    for mk, etf in COUNTRY_ETF.items():
        ic, fc, ec = f"world:{mk}:index", f"world:{mk}:fx_usd", f"country_etf:{etf}"
        if ic not in P or ec not in P or mk == "China" or mk in ETF_AS_INDEX:
            continue
        usd = P[ic] * (P[fc] if fc in P else 1.0)
        a = usd.pct_change(5, fill_method=None); b = P[ec].pct_change(5, fill_method=None)
        both = a.notna() & b.notna()
        if both.sum() < 250:
            continue
        agree = float(((a - b).abs()[both] <= 0.05).mean())
        xc.append(dict(market=mk, etf=etf, weeks=int(both.sum() / 5), agreement=round(agree, 4),
                       corr_5d=round(float(a[both].corr(b[both])), 3)))
        L.loc[L.series == ic, "agree_with_other_sources"] = agree
        L.loc[L.series == ic, "grade"] = "A" if agree >= 0.95 else ("C" if agree < 0.80 else "B")
    if xc:
        pd.DataFrame(xc).to_csv("out/regimes_data_crosscheck.csv", index=False)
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
        allc = [c for c in P if c.startswith(f"world:{mk}:")]
        cols = {c.split(":")[2]: P[c].dropna() for c in allc if c.split(":")[2] not in ("sector", "industry")}
        ix = cols.get("index")
        yrs = (ix.index[-1] - ix.index[0]).days / 365.25 if ix is not None and len(ix) else 0
        mk_rows.append(dict(market=mk, index_years=round(yrs, 1), own_catalogue=yrs >= 15,
                            sector_indexes=sum(c.split(":")[2] == "sector" for c in allc),
                            industry_indexes=sum(c.split(":")[2] == "industry" for c in allc),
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
     "china": stage_china, "report": stage_report}[sys.argv[1]]()
