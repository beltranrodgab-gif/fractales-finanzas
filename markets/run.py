"""TRIALS.md rows 92–95 (rules fixed before results): MORE MARKETS for the System A dip rule.

  python -m markets.run crypto     # 94: Tiingo crypto (dead coins included), adapted rules       — runs anywhere Tiingo works
  python -m markets.run global     # 92: every liquid stock in 18 markets abroad (Yahoo)          — GitHub Actions
  python -m markets.run small      # 93: US stocks with $2–10M a day (Tiingo, delisted included)  — GitHub Actions
  python -m markets.run futures    # 95: futures + currencies, long AND short, vol-sized (Yahoo)  — GitHub Actions
Each stage writes out/mk_<name>_*.csv (results only; prices stay in data_cache/, never committed).

Common to all four (see TRIALS.md for the full rules):
  * trades come from the FROZEN simulator (fund_engine.simulate: limit close − 0.5×ATR(10) next day, filled only 0.1%
    through, stop 3×ATR, exit at the next open when RSI(2) crosses back or after 10 days, costs on both sides);
  * a sleeve account (slots × weight, lowest RSI first — highest for shorts) turns trades into a daily return; each
    trade's daily P&L lands on the same or next US trading day of the frozen fund (history/daily.csv);
  * the fund test uses the frozen fund's own daily return: new = fund + w × (sleeve − cash), or for row 92 the abroad
    sleeve is SWAPPED (fund − its AI contribution + its AI weight × the wide sleeve);
  * random-entry control: every filled trade is re-drawn 20 times on random days of the same instrument where the trend
    filter held, same holding length and costs — the dip rule must beat it (rules out pure drift / survivor drift).
"""
import os, sys, io, re, time, zlib, contextlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests

CACHE = "data_cache/mk"; os.makedirs(CACHE, exist_ok=True); os.makedirs("out", exist_ok=True)
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)

# frozen simulator + RSI, straight from fund_engine.py (no market download)
_src = open("fund_engine.py").read()
SIM = {"np": np, "pd": pd, "FILL_PEN": 0.001, "C_DV": 50e6, "C_BORROW": 0.05, "A_VARIANTS": False}
exec(_src[_src.index("def rsi("):_src.index("def stock_pass(")], SIM)
simulate, rsi = SIM["simulate"], SIM["rsi"]

H = pd.read_csv("history/daily.csv", parse_dates=["date"], index_col="date")
DATES, FUND, RF = H.index, H.ret, H.rf
STOCK_PERIODS = [("2000-2012", "2000-01-01", "2012-12-31"), ("2013-now", "2013-01-01", "2100-01-01")]
CRYPTO_PERIODS = [("2014-2020", "2014-01-01", "2020-12-31"), ("2021-now", "2021-01-01", "2100-01-01")]
CRYPTO4H_PERIODS = [("2017-2020", "2017-01-01", "2020-12-31"), ("2021-now", "2021-01-01", "2100-01-01")]
N_CTRL = 20


def quiet():
    s = contextlib.ExitStack()
    s.enter_context(contextlib.redirect_stdout(io.StringIO())); s.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return s


def atr10(h, l, c):
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(10).mean()


def hurst100(c):
    lp = np.log(c); lr = lp.diff()
    return (0.5 * np.log(lp.diff(10).rolling(100).var() / (10 * lr.rolling(100).var())) / np.log(10) + 0.5).clip(0, 1)


def run_sim(tag, t, df, mask, cost, side, size=None, group=None, entry=0.5):
    """Frozen simulator on one instrument; adds size multiplier (vol scaling) and group (country) to each trade."""
    a = atr10(df.High, df.Low, df.Close); r2 = rsi(df.Close)
    cost = np.broadcast_to(np.asarray(cost, float), (len(df),)) if np.ndim(cost) == 0 else np.asarray(cost, float)
    ex = 65 if side == 1 else 35
    rows = simulate(tag, t, df.index, df.Open.values, df.High.values, df.Low.values, df.Close.values, a.values, r2.values,
                    np.asarray(mask, bool), cost, side, False, ex, entry=entry)
    pos = {d: i for i, d in enumerate(df.index)}
    out = []
    for r in rows:
        i = pos[pd.Timestamp(r[2])]
        out.append(dict(sys=tag, ticker=t, signal=pd.Timestamp(r[2]), rsi=r[3], filled=bool(r[4]), entry=r[5], exit=r[6],
                        ret=r[7], path=r[8], side=side, size=1.0 if size is None else float(size[i]),
                        group=group, cost=float(cost[i]), hold=0 if r[8] is None else len(r[8][0])))
    return out


def control(df, trades, trend_ok, side, seed):
    """Random-entry control for one instrument: same count, holding length and cost; random days where trend held."""
    if not len(trades):
        return []
    rng = np.random.default_rng(seed)
    O, C = df.Open.values, df.Close.values; n = len(df)
    ok = np.flatnonzero(np.asarray(trend_ok, bool)[: n - 12])
    if not len(ok):
        return []
    out = []
    for tr in trades:
        hd = max(1, tr["hold"]); vals = []
        for _ in range(N_CTRL):
            i = ok[rng.integers(len(ok))]; e = i + 1; x = min(n - 1, e + hd - 1)
            vals.append(side * (C[x] / O[e] - 1) - 2 * tr["cost"])
        out.append(dict(ticker=tr["ticker"], signal=tr["signal"], ctrl=float(np.mean(vals))))
    return out


def sleeve(S, slots, w, ascending=True, group_cap=None, scale=1.0):
    """Daily P&L and occupancy of a slot account. An order takes a slot for its signal day whether it fills or not
    (as the frozen A sleeve); filled trades hold their slot until their exit day."""
    s = S.sort_values(["signal", "rsi"], ascending=[True, ascending]).reset_index(drop=True)
    pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES)); taken = []
    open_x = []                                           # (exit, group)
    dv = DATES.values
    for d, day in s.groupby("signal", sort=True):
        open_x = [x for x in open_x if x[0] > d]
        free = slots - len(open_x)
        cnt = {}
        for g, _ in open_x:
            cnt[g] = cnt.get(g, 0) + 1
        for r in day.itertuples():
            if free <= 0:
                break
            if group_cap is not None and cnt.get(r.group, 0) >= group_cap:
                continue
            free -= 1
            if r.filled:
                open_x.append((r.exit, r.group)); cnt[r.group] = cnt.get(r.group, 0) + 1
                days, p = r.path
                wt = w * r.size * scale
                idx = np.searchsorted(dv, days.values.astype("datetime64[ns]")); keep = idx < len(dv)
                np.add.at(pnl, idx[keep], wt * p[keep]); occ[np.unique(idx[keep])] += wt   # held once per US day
                taken.append(r.Index)
    occ_s = pd.Series(occ, index=DATES)
    return pd.Series(pnl, index=DATES), occ_s, s.loc[taken]


def stats(r, a, b, rf=RF):
    x = r[(r.index >= a) & (r.index <= b)].dropna()
    if len(x) < 50:
        return dict(ret=np.nan, sharpe=np.nan, worst_drop=np.nan)
    ex = x - rf.reindex(x.index).fillna(0); eq = (1 + x).cumprod()
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan,
                worst_drop=(eq / eq.cummax() - 1).min())


def report(name, S, C, unit, new_fund, periods, taken, extra=None):
    """Writes out/mk_<name>_*.csv and prints the verdict (rules in TRIALS.md)."""
    S = S.copy(); f = S[S.filled]
    if len(C):
        Cm = pd.DataFrame(C).groupby(["ticker", "signal"]).ctrl.mean()
        f = f.join(Cm, on=["ticker", "signal"])
    else:
        f["ctrl"] = np.nan
    trows, frows, ok_all = [], [], True
    for p, a, b in periods:
        s = S[(S.signal >= a) & (S.signal <= b)]; ff = f[(f.signal >= a) & (f.signal <= b)]
        tk = taken[(taken.signal >= a) & (taken.signal <= b)]
        yrs = max(1e-9, (min(pd.Timestamp(b), DATES[-1]) - max(pd.Timestamp(a), DATES[0])).days / 365.25)
        edge = ff.ret.mean() - ff.ctrl.mean()
        trows.append(dict(trial=name, period=p, instruments=s.ticker.nunique(), signals=len(s), fill_rate=s.filled.mean(),
                          filled=len(ff), sleeve_trades=len(tk), sleeve_trades_per_year=len(tk) / yrs,
                          avg_trade=ff.ret.mean(), win_rate=(ff.ret > 0).mean(), control_avg=ff.ctrl.mean(),
                          edge_vs_control=edge, sleeve_avg_trade=tk.ret.mean(), sleeve_win=(tk.ret > 0).mean()))
        base, new, sl = stats(FUND, a, b), stats(new_fund, a, b), stats(unit + RF, a, b)
        corr = unit[(unit.index >= a) & (unit.index <= b)].corr(FUND[(FUND.index >= a) & (FUND.index <= b)])
        frows += [dict(trial=name, period=p, series="frozen fund", **base), dict(trial=name, period=p, series="fund with change", **new),
                  dict(trial=name, period=p, series="sleeve alone", corr_with_fund=corr, **sl)]
        okp = (new["ret"] > base["ret"]) and (new["sharpe"] > base["sharpe"]) and (new["worst_drop"] >= base["worst_drop"]) \
            and (edge > 0)
        ok_all &= bool(okp)
    T, F = pd.DataFrame(trows), pd.DataFrame(frows)
    T.to_csv(f"out/mk_{name}_trades.csv", index=False); F.to_csv(f"out/mk_{name}_fund.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(T.round(4).to_string(index=False)); print(); print(F.round(4).to_string(index=False))
    if extra is not None:
        extra.to_csv(f"out/mk_{name}_detail.csv", index=False); print(); print(extra.round(4).to_string(index=False))
    v = f"{name}: {'PASS → shadow book candidate' if ok_all else 'REJECTED'}"
    print("\n" + v)
    with open(f"out/mk_{name}_verdict.txt", "w") as fh:
        fh.write(v + "\n")
    return ok_all


# ====================================================================================================== 94 CRYPTO
TIINGO = requests.Session()
if os.environ.get("TIINGO_API_KEY"):
    TIINGO.headers["Authorization"] = f"Token {os.environ['TIINGO_API_KEY']}"
STABLE = set("usdt usdc dai busd tusd usdp pax gusd husd fdusd pyusd usdd frax lusd susd ust ustc usde usds eurt eurs eurc "
             "xaut paxg wbtc weth steth wsteth cbeth reth wbeth eur gbp jpy aud cad chf try brl rub cnh krw mxn".split())


def tget(url, params):
    from fundamentals.experiment import rate_limited
    errors = 0
    for _ in range(40):
        try:
            r = TIINGO.get(url, params=params, timeout=60)
            if rate_limited(r):
                log("  Tiingo request limit reached — waiting 5 minutes"); time.sleep(300); continue
            if r.status_code == 200:
                return r.json()
            if r.status_code in (400, 404):
                return None
        except (requests.RequestException, ValueError):
            pass
        errors += 1
        if errors >= 6:
            break
        time.sleep(3 * errors)
    raise SystemExit(f"Tiingo fetch failed for {params} — not a valid result")


def crypto_bars(t):
    f = f"{CACHE}/crypto_{t}.pkl"
    if os.path.exists(f):
        return pd.read_pickle(f)
    rows, start = [], "2013-01-01"
    while True:
        js = tget("https://api.tiingo.com/tiingo/crypto/prices", dict(tickers=t, startDate=start, resampleFreq="1day"))
        if not js or not js[0].get("priceData"):
            break
        p = js[0]["priceData"]; rows += p
        if len(p) < 4990:
            break
        start = (pd.Timestamp(p[-1]["date"]).tz_localize(None) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if not rows:
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(rows); df.index = pd.to_datetime(df.date).dt.tz_localize(None).dt.normalize()
        df = df[~df.index.duplicated()].rename(columns=dict(open="Open", high="High", low="Low", close="Close"))
        df = df[["Open", "High", "Low", "Close", "volumeNotional"]].astype(float)
    pd.to_pickle(df, f)
    return df


def clean_crypto(df):
    d = df[(df.Close > 0) & (df.Open > 0) & (df.Low > 0) & (df.High >= df.Low)].copy()
    d["High"] = d[["High", "Open", "Close"]].max(axis=1); d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    L = np.log(d.Close); ln3 = np.log(3)
    for _ in range(2):
        r = L.diff(); nx = r.shift(-1)
        sp = ((r > ln3) & (nx < -ln3)) | ((r < -ln3) & (nx > ln3))
        d = d[~sp]; L = np.log(d.Close)
    return d                                                 # gaps stay gaps (no fill)


def stage_crypto():
    meta = tget("https://api.tiingo.com/tiingo/crypto", {}) or []
    pairs = []
    for m in meta:
        b, q = (m.get("baseCurrency") or "").lower(), (m.get("quoteCurrency") or "").lower()
        if q != "usd" or b in STABLE or not re.fullmatch(r"[a-z0-9]+", b):
            continue
        if len(b) > 4 and re.search(r"(up|down|bull|bear|[235]l|[235]s)$", b):
            continue
        pairs.append(m["ticker"])
    pairs = sorted(set(pairs)); log(f"crypto: {len(pairs)} USD pairs (stablecoins, fiat, wrapped and leveraged tokens out)")
    bars = {}
    with ThreadPoolExecutor(8) as ex:
        raw = list(ex.map(crypto_bars, pairs))
    for k, (t, df) in enumerate(zip(pairs, raw)):
        if len(df) > 260:
            d = clean_crypto(df)
            if len(d) > 260:
                bars[t] = d
        if k % 100 == 0:
            log(f"crypto bars: {k}/{len(pairs)}, {len(bars)} usable")
    btc = bars["btcusd"].Close
    btc_up = btc > btc.rolling(200).mean()
    # eligibility: ≥ 250 days of history, 30-day average $ volume ≥ $1M, top 30 of eligible coins by that volume
    vol = pd.DataFrame({t: d.volumeNotional.rolling(30, min_periods=20).mean().where(np.arange(len(d)) >= 250)
                        for t, d in bars.items()})
    vol = vol.where(vol >= 1e6)
    top = vol.rank(axis=1, ascending=False) <= 30
    log(f"crypto: eligible coins per day — median {int(top.sum(axis=1)[top.index >= '2017'].median())}, "
        f"{int(top.any().sum())} different coins ever eligible")
    sig, ctrl = [], []
    for t, d in bars.items():
        if not top[t].any():
            continue
        c = d.Close; el = top[t].reindex(d.index).fillna(False).values
        gate = btc_up.reindex(d.index).fillna(False).values
        trend = (c > c.rolling(200).mean()).values
        r2 = rsi(c).values
        sz = np.minimum(1.0, 0.02 / c.pct_change().rolling(20).std().values)
        mask = el & gate & trend & (r2 < 15)
        rows = run_sim("crypto", t, d, mask, 0.0025, 1, size=np.nan_to_num(sz, nan=0.0), group=t)
        sig += rows; ctrl += control(d, [r for r in rows if r["filled"]], el & gate & trend, 1, zlib.crc32(t.encode()))
    S = pd.DataFrame(sig)
    pnl, occ, taken = sleeve(S, 10, 0.10)
    unit = pnl - occ * RF
    new = FUND + 0.5 * unit
    log(f"crypto: {len(S):,} signals, {S.filled.mean():.1%} filled, {len(taken):,} sleeve trades")
    yrs = S[S.filled].groupby(S.signal.dt.year).ret.agg(["count", "mean"]).reset_index().rename(columns={"signal": "year"})
    return report("crypto", S, ctrl, unit, new, CRYPTO_PERIODS, taken, extra=yrs)


# ====================================================================================================== 96–97 CRYPTO 4-HOUR
def vol_target(unit, target=0.08, cap=1.5):
    """Risk control for the crypto sleeves: scale the sleeve each day by target ÷ its own trailing 60-day realized
    volatility (known the day before), capped at 1.5×. Cuts exposure automatically when crypto gets wild."""
    rv = unit.rolling(60, min_periods=20).std().shift(1) * np.sqrt(252)
    return unit * (target / rv).clip(upper=cap).fillna(0.0)


def crypto_4h(t):
    f = f"{CACHE}/crypto4h_{t}.pkl"
    if os.path.exists(f):
        return pd.read_pickle(f)
    # Tiingo's intraday crypto bars: a request needs an explicit end date (open-ended ones come back cut short) and
    # at most ~5,000 rows → one calendar year per request; years before a coin's (or Tiingo's, ~2018) data are empty
    rows = []
    for y in range(2016, pd.Timestamp.today().year + 1):
        js = tget("https://api.tiingo.com/tiingo/crypto/prices",
                  dict(tickers=t, startDate=f"{y}-01-01", endDate=f"{y}-12-31", resampleFreq="4hour"))
        if js and js[0].get("priceData"):
            rows += js[0]["priceData"]
    df = pd.DataFrame(rows)
    if len(df):
        df.index = pd.to_datetime(df.date).dt.tz_localize(None)
        df = df[~df.index.duplicated()].rename(columns=dict(open="Open", high="High", low="Low", close="Close"))
        df = df[["Open", "High", "Low", "Close", "volumeNotional"]].astype(float)
        df = df[(df.Close > 0) & (df.Open > 0) & (df.Low > 0) & (df.High >= df.Low)]
        df["High"] = df[["High", "Open", "Close"]].max(axis=1); df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    pd.to_pickle(df, f)
    return df


def top10_daily():
    """Each UTC day: the 10 coins with the highest 30-day average $ volume among coins with ≥ 365 days of history
    (known at the end of the PREVIOUS day). Uses the daily bars of stage_crypto (all USD pairs, dead coins included)."""
    bars = {}
    for f in os.listdir(CACHE):
        if f.startswith("crypto_") and f.endswith(".pkl"):
            d = pd.read_pickle(f"{CACHE}/{f}")
            if len(d) > 365:
                bars[f[7:-4]] = clean_crypto(d)
    vol = pd.DataFrame({t: d.volumeNotional.rolling(30, min_periods=20).mean().where(np.arange(len(d)) >= 365) for t, d in bars.items()})
    return (vol.rank(axis=1, ascending=False) <= 10).shift(1).fillna(False)


def eligible_4h(top, t, idx):
    if t not in top:
        return np.zeros(len(idx), bool)
    return top[t].reindex(idx.normalize()).fillna(False).values.astype(bool)


def stage_crypto4h():
    top = top10_daily()
    coins = sorted(top.columns[top.any()])
    log(f"crypto 4h: {len(coins)} coins were ever in the daily top 10")
    with ThreadPoolExecutor(4) as ex:
        B = dict(zip(coins, ex.map(crypto_4h, coins)))
    B = {t: d for t, d in B.items() if len(d) > 400}
    btc = B["btcusd"]
    # ---- 96: coin vs Bitcoin (long coin, short the same $ of BTC), the A rule on the ratio
    sig96, ctrl96 = [], []
    for t, d in B.items():
        if t == "btcusd":
            continue
        j = d.index.intersection(btc.index)
        if len(j) < 400:
            continue
        o = d.Open[j] / btc.Open[j]; c = d.Close[j] / btc.Close[j]
        R = pd.DataFrame({"Open": o, "Close": c})
        R["High"] = R[["Open", "Close"]].max(axis=1); R["Low"] = R[["Open", "Close"]].min(axis=1)
        el = eligible_4h(top, t, j)
        trend = (R.Close > R.Close.rolling(200).mean()).values
        r2 = rsi(R.Close).values
        sd = R.Close.pct_change().rolling(180).std().values * np.sqrt(6)       # daily σ of the ratio
        sz = np.nan_to_num(np.minimum(1.0, 0.015 / sd), nan=0.0)
        mask = el & trend & (r2 < 10)
        rows = run_sim("crypto hedged 4h", t, R, mask, 0.0020, 1, size=sz, group=t, entry="open")
        sig96 += rows; ctrl96 += control(R, [r for r in rows if r["filled"]], el & trend, 1, zlib.crc32(t.encode()))
    S96 = pd.DataFrame(sig96)
    p96, o96, tk96 = sleeve(S96, 10, 0.10)
    u96 = vol_target(p96 - o96 * RF)
    res96 = report("crypto_hedged", S96, ctrl96, u96, FUND + 0.5 * u96, CRYPTO4H_PERIODS, tk96)
    # ---- 97: buy the top 10 after a Bitcoin liquidation flush
    rb = btc.Close.pct_change(); sd = rb.rolling(180, min_periods=90).std().shift(1)
    rng_ = (btc.High - btc.Low).replace(0, np.nan)
    flush = (rb < -3 * sd) & (btc.Close >= btc.Low + 0.4 * rng_)
    log(f"crypto 4h: {int(flush.sum())} Bitcoin flush bars")
    sig97, ctrl97 = [], []
    for t, d in B.items():
        el = eligible_4h(top, t, d.index)
        fl = flush.reindex(d.index).fillna(False).values.astype(bool)
        sd_c = d.Close.pct_change().rolling(180).std().values * np.sqrt(6)
        sz = np.nan_to_num(np.minimum(1.0, 0.02 / sd_c), nan=0.0)
        rows = run_sim("crypto flush 4h", t, d, el & fl, 0.0010, 1, size=sz, group=t, entry="open")
        sig97 += rows; ctrl97 += control(d, [r for r in rows if r["filled"]], el, 1, zlib.crc32(t.encode()) + 7)
    S97 = pd.DataFrame(sig97)
    p97, o97, tk97 = sleeve(S97, 10, 0.10)
    u97 = vol_target(p97 - o97 * RF)
    res97 = report("crypto_flush", S97, ctrl97, u97, FUND + 0.5 * u97, CRYPTO4H_PERIODS, tk97)
    return res96, res97


# ====================================================================================================== Yahoo helpers
def vix_y():
    import yfinance as yf
    with quiet():
        v = yf.download("^VIX", start="1990-01-01", auto_adjust=False, progress=False)["Close"].squeeze()
    v.index = pd.to_datetime(v.index).tz_localize(None)
    return v.shift(1)                       # yesterday's close, known before today's open


def ydl(tickers, start="1998-01-01"):
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), 100):
        part = tickers[i:i + 100]
        with quiet():
            raw = yf.download(part, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        for t in part:
            try:
                df = raw[t].dropna() if len(part) > 1 else raw.dropna()
            except KeyError:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(-1)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df[(df.Open > 0) & (df.High >= df.Low) & (df.Close > 0)]
            if len(df) > 300:
                out[t] = df
        log(f"  yahoo {min(i + 100, len(tickers))}/{len(tickers)}: {len(out)} usable")
    return out


# ====================================================================================================== 92 GLOBAL
REGIONS = {"ca": ".TO", "gb": ".L", "de": ".DE", "fr": ".PA", "nl": ".AS", "es": ".MC", "it": ".MI", "ch": ".SW", "se": ".ST",
           "dk": ".CO", "no": ".OL", "fi": ".HE", "be": ".BR", "jp": ".T", "au": ".AX", "hk": ".HK", "sg": ".SI", "kr": ".KS"}
PER_REGION = 500


def global_universe():
    f = f"{CACHE}/global_universe.csv"
    if os.path.exists(f):
        return pd.read_csv(f)
    import yfinance as yf
    from yfinance import EquityQuery
    rows = []
    for reg, suf in REGIONS.items():
        got, off = [], 0
        while len(got) < PER_REGION and off < 3000:
            try:
                res = yf.screen(EquityQuery("eq", ["region", reg]), offset=off, size=250, sortField="intradaymarketcap", sortAsc=False)
            except Exception as e:                               # noqa: BLE001
                log(f"  screener {reg} offset {off}: {e}"); break
            q = res.get("quotes", []) if isinstance(res, dict) else []
            if not q:
                break
            got += [dict(ticker=x["symbol"], region=reg, currency=x.get("currency", "")) for x in q
                    if x.get("symbol", "").endswith(suf) and x.get("quoteType", "EQUITY") == "EQUITY"]
            off += 250
        got = got[:PER_REGION]; rows += got
        log(f"  universe {reg}: {len(got)} stocks")
    U = pd.DataFrame(rows).drop_duplicates("ticker")
    gsrc = open("system_a_global_test.py").read(); G = {}
    exec(gsrc[gsrc.index("MARKETS = {"):gsrc.index("# %% Data")], G)
    old = [f"{t}{s}" for s, (_, _, names) in G["MARKETS"].items() for t in names.split()]
    U["in_ai"] = U.ticker.isin(old)
    U.to_csv(f, index=False)
    return U


def fx_usd(currencies):
    """Daily USD value of 1 unit of each currency (GBp/ZAc = 1/100 of the unit)."""
    out = {}
    import yfinance as yf
    for c in set(currencies):
        cu = c.upper(); div = 1.0
        if c in ("GBp", "GBX"):
            cu, div = "GBP", 100.0
        if cu == "USD":
            out[c] = None; continue
        if not re.fullmatch(r"[A-Z]{3}", cu):
            log(f"  FX: unknown currency {c!r} — its stocks are skipped"); out[c] = "skip"; continue
        with quiet():
            raw = yf.download(f"{cu}USD=X", start="1998-01-01", progress=False, auto_adjust=False)
        s = raw["Close"] if "Close" in raw else pd.DataFrame()
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0] if s.shape[1] else pd.Series(dtype=float)
        s = s.dropna()
        if len(s) < 250:
            log(f"  FX: no history for {cu} — its stocks are skipped"); out[c] = "skip"; continue
        s.index = pd.to_datetime(s.index).tz_localize(None)
        out[c] = s / div
    return out


def stage_global():
    U = global_universe()
    if len(U) < 1000:
        raise SystemExit(f"global universe too small ({len(U)}): the Yahoo screener failed — no result")
    VX = vix_y()
    f = f"{CACHE}/global_bars.pkl"
    B = pd.read_pickle(f) if os.path.exists(f) else ydl(sorted(set(U.ticker)))
    pd.to_pickle(B, f)
    FX = fx_usd(sorted(U.currency.dropna().unique()))
    cur = U.set_index("ticker").currency.to_dict(); reg = U.set_index("ticker").region.to_dict(); in_ai = U.set_index("ticker").in_ai.to_dict()
    sig, ctrl, old_sig = [], [], []
    B = {t: d for t, d in B.items() if isinstance(cur.get(t), str) and not isinstance(FX.get(cur.get(t)), str)}
    for t, d in B.items():
        c = d.Close
        fx = FX.get(cur.get(t))
        usd = 1.0 if fx is None else fx.reindex(d.index, method="ffill")
        dv_usd = (d.Close * d.Volume * usd).rolling(20).mean()     # adjusted close × volume ≈ $ volume (splits move both)
        vx = VX.reindex(d.index, method="ffill")
        trend = (c > c.rolling(200).mean()); r2 = rsi(c)
        liquid = (dv_usd > 5e6) & ((c * usd) > 2)
        cost = np.where(dv_usd.values >= 20e6, 0.0015, 0.0025)
        mask = (trend & liquid & (vx > 20) & (r2 < 15)).values
        rows = run_sim("global", t, d, mask, cost, 1, group=reg.get(t))
        sig += rows; ctrl += control(d, [r for r in rows if r["filled"]], (trend & liquid).values, 1, zlib.crc32(t.encode()))
        if in_ai.get(t):                    # replica of the frozen AI rule on the old names (sanity check only)
            m_old = (trend & (vx > 20) & (r2 < 15)).values
            old_sig += run_sim("AI replica", t, d, m_old, 0.001, 1, group=reg.get(t))
    S = pd.DataFrame(sig)
    pnl, occ, taken = sleeve(S[S.signal >= "1999-06-01"], 20, 0.05, group_cap=4)
    unit = pnl - occ * RF
    new = FUND - H.c_AI + H.w_AI * unit                            # swap: same engine weight, wider universe
    extra = []
    if old_sig:
        O = pd.DataFrame(old_sig); p2, o2, _ = sleeve(O[O.signal >= "1999-06-01"], 10, 0.10)
        rep = p2 - o2 * RF; ai_unit = (H.c_AI / H.w_AI.replace(0, np.nan)).fillna(0)
        extra.append(dict(check="AI replica vs engine AI unit (daily correlation)", value=rep.corr(ai_unit),
                          old_names_found=O.ticker.nunique()))
    by = S[S.filled].groupby("group").ret.agg(["count", "mean"]).reset_index()
    for r in by.itertuples():
        extra.append(dict(check=f"filled trades {r.group}", value=r.mean, old_names_found=r.count))
    log(f"global: {len(B):,} stocks with data, {len(S):,} signals, {S.filled.mean():.1%} filled, {len(taken):,} sleeve trades")
    res92 = report("global", S, ctrl, unit, new, STOCK_PERIODS, taken, extra=pd.DataFrame(extra))
    res98 = global_local(B, U, FX)
    res99 = asia_after_us(B, U, FX)
    return res92, res98, res99


# per-side cost (commission + spread, plus each market's transaction taxes split over buy and sell)
TAX = {"gb": 0.0025, "hk": 0.0010, "fr": 0.0015, "it": 0.0005, "kr": 0.0009}


def local_cost(region, dv_usd):
    return np.where(dv_usd >= 20e6, 0.0010, 0.0020) + TAX.get(region, 0.0)


def usd_frame(B, U, FX):
    cur = U.set_index("ticker").currency.to_dict(); reg = U.set_index("ticker").region.to_dict()
    out = {}
    for t, d in B.items():
        fx = FX.get(cur.get(t)); usd = 1.0 if fx is None else fx.reindex(d.index, method="ffill")
        out[t] = (reg.get(t), (d.Close * d.Volume * usd).rolling(20).mean(), d.Close * usd)
    return out


def global_local(B, U, FX):
    """Row 98: row 92 with each market's OWN fear gauge and real local costs."""
    info = usd_frame(B, U, FX)
    rets = {}
    for t, d in B.items():
        r_, dv, px = info[t]
        rets.setdefault(r_, {})[t] = d.Close.pct_change().where((dv > 5e6) & (px > 2))
    gate = {}
    for r_, dct in rets.items():
        M = pd.DataFrame(dct); ew = M.mean(axis=1).where(M.notna().sum(axis=1) >= 20)
        rv = ew.rolling(20).std()
        gate[r_] = (rv > rv.rolling(252, min_periods=126).quantile(0.75)).shift(1).fillna(False)
        log(f"  local fear gauge {r_}: on {gate[r_].loc['2000':].mean():.0%} of days")
    sig, ctrl = [], []
    for t, d in B.items():
        r_, dv, px = info[t]
        c = d.Close; trend = c > c.rolling(200).mean(); r2 = rsi(c)
        liquid = (dv > 5e6) & (px > 2)
        g = gate.get(r_, pd.Series(dtype=bool)).reindex(d.index).fillna(False)
        mask = (trend & liquid & g & (r2 < 15)).values
        rows = run_sim("global local", t, d, mask, local_cost(r_, dv.values), 1, group=r_)
        sig += rows; ctrl += control(d, [r for r in rows if r["filled"]], (trend & liquid).values, 1, zlib.crc32(t.encode()) + 3)
    S = pd.DataFrame(sig)
    pnl, occ, taken = sleeve(S[S.signal >= "1999-06-01"], 20, 0.05, group_cap=4)
    unit = pnl - occ * RF
    return report("global_local", S, ctrl, unit, FUND - H.c_AI + H.w_AI * unit, STOCK_PERIODS, taken)


ASIA = ("jp", "au", "hk", "sg", "kr")


def asia_after_us(B, U, FX, regions=None, weight=0.5, hedge=False, name="asia_after_us", clean=False):
    """Row 99: Asian stocks the morning after a big US fall — buy the open, sell the same day's close.
    Rows 103–105 reuse it: weight (fund weight), hedge (each trade minus its market's equal-weight open-to-close
    return of all liquid stocks that day, + 0.02% per side for the index hedge), regions (Europe for row 105)."""
    regions = ASIA if regions is None else regions
    import yfinance as yf
    with quiet():
        spy = yf.download("SPY", start="1998-01-01", auto_adjust=True, progress=False)["Close"].squeeze()
    spy.index = pd.to_datetime(spy.index).tz_localize(None)
    us_r = spy.pct_change()
    info = usd_frame(B, U, FX)
    mkt = {}
    if hedge:                                   # each market's equal-weight open-to-close of its liquid stocks
        for t, d in B.items():
            r_, dv, px = info[t]
            if r_ in regions:
                liq = ((dv > 5e6) & (px > 2)).shift(1).fillna(False)
                mkt.setdefault(r_, {})[t] = (d.Close / d.Open - 1).where(liq)
        mkt = {r_: (lambda M: M.mean(axis=1).where(M.notna().sum(axis=1) >= 10))(pd.DataFrame(dct)) for r_, dct in mkt.items()}
    trades, ctrl = [], []
    rng = np.random.default_rng(99)
    for t, d in B.items():
        r_, dv, px = info[t]
        if r_ not in regions:
            continue
        # last US session strictly before each local day
        k = np.searchsorted(us_r.index.values, d.index.values, side="left") - 1
        prev_us = pd.Series(np.where(k >= 0, us_r.values[np.clip(k, 0, None)], np.nan), index=d.index)
        c, o = d.Close, d.Open
        up = (c > c.rolling(200).mean()).shift(1).fillna(False)
        liquid = ((dv > 5e6) & (px > 2)).shift(1).fillna(False)
        gap = o / c.shift(1) - 1
        trig = (prev_us <= -0.02) & up & liquid & (gap <= -0.01)
        if clean:                               # rows 103–105: the open must be a real print inside the day's range
            trig = trig & (o >= d.Low) & (o <= d.High) & (d.Volume > 0) & (d.High > d.Low)
        cost = pd.Series(local_cost(r_, dv.shift(1).fillna(0).values), index=d.index)
        oc = c / o - 1
        if hedge:
            oc = (oc - mkt[r_].reindex(d.index)) - 0.0004
        calm_ok = np.flatnonzero((up & liquid & (prev_us > -0.02)).values)
        if hedge:
            trig = trig & oc.notna(); calm_ok = np.array([i for i in calm_ok if np.isfinite(oc.values[i])], int)
        for day in d.index[trig.values]:
            r = float(oc[day] - 2 * cost[day])
            trades.append(dict(ticker=t, region=r_, signal=day, gap=float(gap[day]), ret=r, filled=True, cost=float(cost[day])))
            if len(calm_ok):
                pick = calm_ok[rng.integers(len(calm_ok), size=N_CTRL)]
                ctrl.append(dict(ticker=t, signal=day, ctrl=float(np.mean(oc.values[pick] - 2 * cost[day]))))
    S = pd.DataFrame(trades)
    # each trigger day per market: the 10 biggest gaps down; the day's book splits 100% equally across all picks
    S = S.sort_values("gap").groupby(["signal", "region"]).head(10).sort_values("signal")
    n = S.groupby("signal").ticker.transform("count")
    S["w"] = 1.0 / n
    pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES))
    idx = np.searchsorted(DATES.values, S.signal.values.astype("datetime64[ns]")); keep = idx < len(DATES)
    np.add.at(pnl, idx[keep], (S.w * S.ret).values[keep]); np.add.at(occ, idx[keep], S.w.values[keep])
    unit = pd.Series(pnl, index=DATES) - pd.Series(occ, index=DATES).clip(upper=1) * RF
    S["rsi"] = np.nan; S["hold"] = 1
    log(f"{name}: {S.signal.nunique()} trigger days, {len(S):,} trades")
    det = S.groupby("region").ret.agg(["count", "mean"]).reset_index()
    return report(name, S, ctrl, unit, FUND + weight * unit, STOCK_PERIODS, S, extra=det)


EUROPE = ("gb", "de", "fr", "nl", "es", "it", "ch", "se", "dk", "no", "fi", "be")


def global_data():
    U = global_universe()
    if len(U) < 1000:
        raise SystemExit(f"global universe too small ({len(U)}): the Yahoo screener failed — no result")
    f = f"{CACHE}/global_bars.pkl"
    B = pd.read_pickle(f) if os.path.exists(f) else ydl(sorted(set(U.ticker)))
    pd.to_pickle(B, f)
    FX = fx_usd(sorted(U.currency.dropna().unique()))
    cur = U.set_index("ticker").currency.to_dict()
    B = {t: d for t, d in B.items() if isinstance(cur.get(t), str) and not isinstance(FX.get(cur.get(t)), str)}
    return B, U, FX


def stage_asia2():
    """Rows 103–105: follow-ups to row 99."""
    B, U, FX = global_data()
    log(f"asia2: {len(B):,} stocks with data")
    r103 = asia_after_us(B, U, FX, weight=0.25, name="asia_half", clean=True)
    r104 = asia_after_us(B, U, FX, weight=0.5, hedge=True, name="asia_hedged", clean=True)
    r105 = asia_after_us(B, U, FX, regions=EUROPE, weight=0.5, name="europe_after_us", clean=True)
    return r103, r104, r105


# ====================================================================================================== 93 SMALL US
def stage_small():
    from fundamentals.experiment import tiingo, clean_bars
    tickers = [t.strip() for t in open("markets/us_tickers.txt") if t.strip()]
    VX = vix_y()
    def one(t):
        df = tiingo(t)
        if df is None or len(df) <= 300:
            return None
        d, raw = clean_bars(df)
        if len(d) <= 300:
            return None
        c = d.Close; dv = (raw * d.Volume).rolling(20).mean()       # unadjusted close × volume
        band = (dv > 2e6) & (dv <= 10e6) & (raw > 5)
        if not band.any():
            return [], []
        vx = VX.reindex(d.index, method="ffill")
        trend = c > c.rolling(200).mean(); r2 = rsi(c); hu = hurst100(c)
        mask = (band & trend & (vx > 20) & (r2 < 15) & (hu < 0.5)).values
        rows = run_sim("small", t, d, mask, 0.0025, 1, group=None)
        return rows, control(d, [r for r in rows if r["filled"]], (band & trend).values, 1, zlib.crc32(t.encode()))
    sig, ctrl, miss = [], [], 0
    with ThreadPoolExecutor(4) as ex:
        for k, res in enumerate(ex.map(one, tickers)):
            if res is None:
                miss += 1
            else:
                sig += res[0]; ctrl += res[1]
            if k % 1000 == 0:
                log(f"small: {k:,}/{len(tickers):,}, {len(sig):,} signals, {miss} without data")
    from fundamentals.experiment import FETCH_FAILED
    log(f"small: {len(FETCH_FAILED)} tickers could not be fetched")
    if len(FETCH_FAILED) > 0.01 * len(tickers):
        raise SystemExit("too many fetch failures — not a valid result")
    S = pd.DataFrame(sig)
    pnl, occ, taken = sleeve(S, 20, 0.05)
    unit = pnl - occ * RF
    new = FUND + 0.5 * unit
    log(f"small: {S.ticker.nunique():,} stocks traded, {len(S):,} signals, {S.filled.mean():.1%} filled, {len(taken):,} sleeve trades")
    return report("small", S, ctrl, unit, new, STOCK_PERIODS, taken)


# ====================================================================================================== 95 FUTURES/FX
FUT = ["ES=F", "NQ=F", "RTY=F", "YM=F", "^N225", "^FTSE", "^GDAXI", "^HSI", "^AXJO", "^GSPTSE", "^STOXX50E",
       "ZB=F", "ZN=F", "ZF=F", "ZT=F", "GC=F", "SI=F", "HG=F", "PL=F", "CL=F", "HO=F", "RB=F", "NG=F",
       "ZC=F", "ZW=F", "ZS=F", "KC=F", "SB=F", "CT=F", "LE=F", "HE=F",
       "6E=F", "6J=F", "6B=F", "6A=F", "6C=F", "6S=F", "EURUSD=X", "USDJPY=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X",
       "USDCHF=X", "NZDUSD=X", "USDMXN=X", "USDSEK=X", "USDNOK=X"]


def deroll(d):
    """Damp roll jumps / bad prints as row 34: a daily close move beyond 4× the trailing 60-day σ is clipped to that size
    by rescaling every earlier bar (back-adjustment), so no trade ever gains or loses on a contract switch."""
    r = d.Close.pct_change(); cap = 4 * r.rolling(60, min_periods=20).std().shift(1)
    rc = r.clip(-cap, cap).fillna(r)
    fac = ((1 + rc) / (1 + r)).fillna(1.0)
    adj = fac[::-1].cumprod()[::-1].shift(-1).fillna(1.0)          # factor applied to all bars BEFORE each jump
    out = d.copy()
    for col in ("Open", "High", "Low", "Close"):
        out[col] = d[col] * adj
    return out, int((rc != r).sum())


def stage_futures():
    B = ydl(FUT, start="1998-01-01")
    sig, ctrl, jumps = [], [], {}
    for t, d0 in B.items():
        d, jumps[t] = deroll(d0)
        c = d.Close; r2 = rsi(c); sma = c.rolling(200).mean()
        sz = np.minimum(3.0, 0.01 / c.pct_change().rolling(20).std()).fillna(0).values
        up, dn = (c > sma), (c < sma)
        for side, trend, cond in ((1, up, r2 < 15), (-1, dn, r2 > 85)):
            mask = (trend & cond).values
            rows = run_sim("futures", t, d, mask, 0.0003, side, size=sz, group=t)
            sig += rows; ctrl += control(d, [r for r in rows if r["filled"]], trend.values, side, zlib.crc32(t.encode()) + side + 1)
    S = pd.DataFrame(sig)
    # longs: lowest RSI first; shorts: highest RSI first → rank by distance from the extreme
    S["rsi_rank"] = np.where(S.side == 1, S.rsi, 100 - S.rsi)
    S2 = S.assign(rsi=S.rsi_rank)
    pnl, occ, taken = sleeve(S2, 10, 0.10)
    unit = pnl - 0.0025 / 252 * occ          # futures: margin only, no cash used; the engine's futures drag on notional
    new = FUND + 0.5 * unit
    extra = S[S.filled].groupby(["ticker", "side"]).ret.agg(["count", "mean"]).reset_index()
    extra["roll_jumps_damped"] = extra.ticker.map(jumps)
    log(f"futures: {len(B)} markets, {len(S):,} signals, {S.filled.mean():.1%} filled, {len(taken):,} sleeve trades")
    return report("futures", S, ctrl, unit, new, STOCK_PERIODS, taken, extra=extra)


if __name__ == "__main__":
    {"crypto": stage_crypto, "crypto4h": stage_crypto4h, "global": stage_global, "small": stage_small, "asia2": stage_asia2,
     "futures": stage_futures}[sys.argv[1]]()
