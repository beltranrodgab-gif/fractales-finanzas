"""Hourly market & strategy report for the paper-trading website (index.html). OBSERVATION ONLY: reads the paper account
files, places no orders and changes nothing in the frozen system.

Writes
  logs/market_report.json   the latest snapshot: market watch, sectors, SPY intraday, market condition, live P&L of every
                            open position and futures contract, today's order status, and a plain-English summary
  logs/market_reports.csv   one row per run (the website's report feed and history charts), last 600 runs kept

  python tools/market_report.py            (needs Yahoo Finance; GitHub Actions runs it hourly, see market_report.yml)

Market condition: SPY's 20-day volatility (annualized) against its own history BEFORE this year: below the 50th
percentile = CALM, 50–85th = NORMAL, above the 85th = WILD (the same cut-offs as the stress chain and market_states.py).
Direction (20-day return) is separate: a wild market can rise. A condition is a description, not a forecast.
"""
import io, os, json, contextlib, datetime as dt, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "logs")
WATCH = [("SPY", "S&P 500"), ("QQQ", "Nasdaq 100"), ("IWM", "Russell 2000"), ("DIA", "Dow 30"), ("^VIX", "VIX"),
         ("^TNX", "US 10Y yield"), ("DX-Y.NYB", "US dollar"), ("GC=F", "Gold"), ("CL=F", "Crude oil"),
         ("TLT", "20Y Treasuries"), ("HYG", "High-yield bonds"), ("BTC-USD", "Bitcoin")]
SECTORS = [("XLK", "Technology"), ("XLF", "Financials"), ("XLV", "Health care"), ("XLY", "Cons. discretionary"),
           ("XLC", "Communication"), ("XLI", "Industrials"), ("XLP", "Cons. staples"), ("XLE", "Energy"),
           ("XLU", "Utilities"), ("XLB", "Materials"), ("XLRE", "Real estate")]
FUT = {"MES": ("ES=F", 5), "MNQ": ("NQ=F", 2), "MGC": ("GC=F", 10), "ZN": ("ZN=F", 1000)}

def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return f(*a, **k)

def fetch_daily(tickers, period="2y"):
    """{ticker: DataFrame(Open, High, Low, Close, Volume)} from Yahoo (today's partial bar included while open)."""
    import yfinance as yf
    raw = _quiet(yf.download, sorted(set(tickers)), period=period, interval="1d", auto_adjust=True, progress=False,
                 group_by="ticker", threads=True)
    out = {}
    for t in set(tickers):
        try:
            df = raw[t].dropna(how="all")
        except KeyError:
            continue
        if len(df):
            df.index = pd.to_datetime(df.index).tz_localize(None)
            out[t] = df
    return out

def fetch_intraday(ticker="SPY"):
    import yfinance as yf
    df = _quiet(yf.download, ticker, period="5d", interval="30m", auto_adjust=True, progress=False)
    if df is None or not len(df):
        return []
    c = df["Close"].squeeze().dropna()
    idx = pd.to_datetime(c.index)
    idx = idx.tz_convert("America/New_York") if idx.tz is not None else idx
    return [{"t": i.strftime("%Y-%m-%d %H:%M"), "v": round(float(v), 2)} for i, v in zip(idx, c.values)]

def fetch_spy_long():
    import yfinance as yf
    df = _quiet(yf.download, "SPY", start="1993-01-01", interval="1d", auto_adjust=True, progress=False)
    return df["Close"].squeeze().dropna()

def read(path, cols=None):
    p = os.path.join(ROOT, path)
    try:
        df = pd.read_csv(p)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        df = pd.DataFrame(columns=cols or [])
    return df

def quote(df):
    """last, previous close, % changes 1d / 5d / 1m / YTD, today's high and low."""
    c = df["Close"].dropna()
    if len(c) < 2:
        return None
    last, prev = float(c.iloc[-1]), float(c.iloc[-2])
    ch = lambda n: float(last / c.iloc[-1 - n] - 1) if len(c) > n else None
    ytd = c[c.index.year == c.index[-1].year]
    first = float(c[c.index < ytd.index[0]].iloc[-1]) if len(c[c.index < ytd.index[0]]) else float(ytd.iloc[0])
    return dict(last=round(last, 4), prev=round(prev, 4), chg=round(last / prev - 1, 5), chg5=ch(5), chg21=ch(21),
                ytd=round(last / first - 1, 5), high=float(df["High"].iloc[-1]), low=float(df["Low"].iloc[-1]),
                date=str(c.index[-1].date()))

def condition(spy):
    """CALM / NORMAL / WILD from 20-day volatility vs history before this year; direction from the 20-day return."""
    r = np.log(spy).diff()
    v20 = r.rolling(20).std() * np.sqrt(252)
    year = spy.index[-1].year
    past = v20[spy.index.year < year].dropna()
    lo, hi = float(past.quantile(0.50)), float(past.quantile(0.85))
    v = float(v20.iloc[-1])
    state = "CALM" if v < lo else "NORMAL" if v < hi else "WILD"
    states = np.where(v20 < lo, 0, np.where(v20 < hi, 1, 2))
    run = 1
    for s in states[-2::-1]:
        if s != states[-1]:
            break
        run += 1
    ret20 = float(spy.iloc[-1] / spy.iloc[-21] - 1)
    v5 = float(r.iloc[-5:].std() * np.sqrt(252))
    return dict(state=state, vol20=round(v, 4), vol5=round(v5, 4), calm_below=round(lo, 4), wild_above=round(hi, 4),
                days_in_state=run, ret20=round(ret20, 4), direction="rising" if ret20 > 0.01 else "falling" if ret20 < -0.01 else "flat",
                above_200d=bool(spy.iloc[-1] > spy.rolling(200).mean().iloc[-1]),
                above_50d=bool(spy.iloc[-1] > spy.rolling(50).mean().iloc[-1]),
                vol_rising=bool(v5 > v))

def side(system):
    return -1 if str(system) == "C" else 1

def build(daily, intraday, spy_long, now_utc):
    ny = now_utc.astimezone(dt.timezone(dt.timedelta(hours=-5)))       # EST; label only
    try:
        import zoneinfo
        ny = now_utc.astimezone(zoneinfo.ZoneInfo("America/New_York"))
    except Exception:
        pass
    mins = ny.hour * 60 + ny.minute
    session = "closed (weekend)" if ny.weekday() >= 5 else "pre-market" if mins < 570 else "open" if mins < 960 else "after close"
    kind = "close" if session == "after close" else "hourly"

    watch = [dict(ticker=t, name=n, **q) for t, n in WATCH if t in daily and (q := quote(daily[t]))]
    sectors = [dict(ticker=t, name=n, **q) for t, n in SECTORS if t in daily and (q := quote(daily[t]))]
    cond = condition(spy_long)

    # ---- account
    eq = read("equity.csv", ["date", "equity"]); pos = read("positions.csv"); fut = read("futures.csv", ["contract", "qty"])
    log = read("logs/targets.csv"); trades = read("logs/trades.csv")
    last_eq = float(eq.equity.iloc[-1]) if len(eq) else float("nan")
    eq_date = str(eq.date.iloc[-1]) if len(eq) else ""
    positions, day_pl, unreal = [], 0.0, 0.0
    for _, p in pos.iterrows():
        q = quote(daily[p.ticker]) if p.ticker in daily else None
        sd, sh, fx = side(p.system), float(p.shares), float(p.get("fx", 1) or 1)
        last = q["last"] if q else float(p.get("last_px", np.nan))
        u = sd * (last - float(p.entry_price)) * sh * fx
        d = sd * (last - q["prev"]) * sh * fx if q and q["date"] != eq_date else 0.0
        unreal += u if np.isfinite(u) else 0; day_pl += d if np.isfinite(d) else 0
        positions.append(dict(ticker=p.ticker, system=p.system, shares=sh, entry=float(p.entry_price), last=last,
                              stop=float(p.stop), unreal=round(u, 2), ret=round(sd * (last / float(p.entry_price) - 1), 5),
                              day_pl=round(d, 2), day_chg=q["chg"] if q else None, to_stop=round(sd * (last / float(p.stop) - 1), 5)))
    futures = []
    for _, f in fut.iterrows():
        sym, mult = FUT.get(f.contract, (None, 0)); q = quote(daily[sym]) if sym in daily else None
        if q and int(f.qty):
            d = int(f.qty) * mult * (q["last"] - q["prev"]) if q["date"] != eq_date else 0.0
            day_pl += d; futures.append(dict(contract=f.contract, qty=int(f.qty), last=q["last"], chg=q["chg"], day_pl=round(d, 2)))
    est_eq = last_eq + day_pl if np.isfinite(last_eq) else None

    # ---- today's orders: did the price trade 0.1% through the limit?
    orders = []
    for_day = str(log.for_day.iloc[-1]) if len(log) and "for_day" in log else ""
    od = read(f"out/orders_{for_day}.csv") if for_day else pd.DataFrame()
    for _, o in od.iterrows():
        q = quote(daily[o.ticker]) if o.ticker in daily else None
        lim = pd.to_numeric(o.get("limit"), errors="coerce")
        st = None
        if q and np.isfinite(lim) and q["date"] == for_day:
            act = str(o.action).upper()
            st = ("touched" if q["low"] < lim * 0.999 else "not touched") if "BUY" in act else ("touched" if q["high"] > lim * 1.001 else "not touched") if "SHORT" in act else None
        orders.append(dict(ticker=o.ticker, system=o.system, action=o.action, limit=None if not np.isfinite(lim) else float(lim),
                           last=q["last"] if q else None, chg=q["chg"] if q else None, status=st,
                           gap=round(q["last"] / lim - 1, 5) if q and np.isfinite(lim) else None))

    # ---- strategy totals from closed trades
    tr_ret = pd.to_numeric(trades.get("ret", pd.Series(dtype=float)), errors="coerce").dropna()
    tr_pnl = pd.to_numeric(trades.get("pnl", pd.Series(dtype=float)), errors="coerce").dropna()

    # ---- plain-English summary (rules, not a forecast)
    W = {w["ticker"]: w for w in watch}
    up = sum(1 for s in sectors if s["chg"] > 0)
    pct = lambda x: f"{x:+.2%}"
    lines = []
    if "SPY" in W:
        lines.append(f"S&P 500 {pct(W['SPY']['chg'])} today (5 days {pct(W['SPY']['chg5'] or 0)}, year to date {pct(W['SPY']['ytd'])}); "
                     f"Nasdaq 100 {pct(W['QQQ']['chg']) if 'QQQ' in W else 'n/a'}, small caps {pct(W['IWM']['chg']) if 'IWM' in W else 'n/a'}.")
    if sectors:
        best, worst = max(sectors, key=lambda s: s["chg"]), min(sectors, key=lambda s: s["chg"])
        lines.append(f"{up} of {len(sectors)} sectors up; best {best['name']} {pct(best['chg'])}, worst {worst['name']} {pct(worst['chg'])}.")
    if "^VIX" in W:
        v = W["^VIX"]
        lines.append(f"VIX {v['last']:.1f} ({v['last'] - v['prev']:+.1f}): {'low fear' if v['last'] < 15 else 'normal' if v['last'] < 20 else 'elevated fear' if v['last'] < 30 else 'high fear'}.")
    lines.append(f"Market condition {cond['state']} (20-day volatility {cond['vol20']:.0%}; calm below {cond['calm_below']:.0%}, wild above {cond['wild_above']:.0%}) "
                 f"for {cond['days_in_state']} days, trend {cond['direction']} ({pct(cond['ret20'])} over 20 days), "
                 f"{'above' if cond['above_200d'] else 'below'} its 200-day average; short-term volatility {'rising' if cond['vol_rising'] else 'easing'}.")
    if "^TNX" in W and "DX-Y.NYB" in W:
        lines.append(f"10-year yield {W['^TNX']['last']:.2f}% ({(W['^TNX']['last'] - W['^TNX']['prev']) * 100:+.0f} bp), dollar {pct(W['DX-Y.NYB']['chg'])}, "
                     f"gold {pct(W['GC=F']['chg']) if 'GC=F' in W else 'n/a'}, oil {pct(W['CL=F']['chg']) if 'CL=F' in W else 'n/a'}.")
    strat = []
    if est_eq is not None:
        strat.append(f"Account ≈ ${est_eq:,.0f} ({'+' if day_pl >= 0 else '-'}${abs(day_pl):,.0f} today, {pct(est_eq / 100000 - 1)} since start).")
    if positions:
        wn = sum(1 for p in positions if p["unreal"] > 0)
        b = max(positions, key=lambda p: p["ret"]); w = min(positions, key=lambda p: p["ret"])
        near = [p["ticker"] for p in positions if p["to_stop"] is not None and 0 <= p["to_stop"] < 0.02]
        strat.append(f"{len(positions)} open positions, {wn} winning, unrealized {'+' if unreal >= 0 else '-'}${abs(unreal):,.0f}; "
                     f"best {b['ticker']} {pct(b['ret'])}, worst {w['ticker']} {pct(w['ret'])}." + (f" Within 2% of stop: {', '.join(near)}." if near else ""))
    else:
        strat.append("No open stock positions.")
    if futures:
        strat.append("Futures: " + ", ".join(f"{f['qty']} {f['contract']} ({'+' if f['day_pl'] >= 0 else '-'}${abs(f['day_pl']):,.0f})" for f in futures) + ".")
    tch = [o for o in orders if o["status"] == "touched"]
    if orders:
        strat.append(f"Orders for {for_day}: {len(orders)}; {len(tch)} limit prices reached so far today." if any(o["status"] for o in orders)
                     else f"{len(orders)} orders queued for {for_day}.")
    if len(tr_ret):
        strat.append(f"Closed trades: {len(tr_ret)}, {int((tr_ret > 0).sum())} wins ({(tr_ret > 0).mean():.0%}), average {pct(tr_ret.mean())}"
                     + (f", realized {'+' if tr_pnl.sum() >= 0 else '-'}${abs(tr_pnl.sum()):,.0f}." if len(tr_pnl) else "."))
    headline = f"SPY {pct(W['SPY']['chg']) if 'SPY' in W else 'n/a'} · VIX {W['^VIX']['last']:.1f} · {cond['state']} {cond['direction']} · " + \
               (f"account ≈ ${est_eq:,.0f} ({'+' if day_pl >= 0 else '-'}${abs(day_pl):,.0f} today)" if est_eq is not None else "")
    return dict(generated_utc=now_utc.strftime("%Y-%m-%d %H:%M"), generated_ny=ny.strftime("%Y-%m-%d %H:%M"), session=session, kind=kind,
                headline=headline, market_lines=lines, strategy_lines=strat, condition=cond, watch=watch, sectors=sectors,
                spy_intraday=intraday, positions=positions, futures=futures, orders=orders, orders_for=for_day,
                account=dict(last_close_equity=last_eq, last_close_date=eq_date, est_equity=est_eq, day_pl=round(day_pl, 2),
                             unrealized=round(unreal, 2), n_positions=len(positions), n_winning=sum(1 for p in positions if p["unreal"] > 0)),
                note="Observation only: no orders are placed. Market condition describes volatility now; it is not a forecast.")

def save(rep):
    os.makedirs(LOGS, exist_ok=True)
    clean = json.loads(json.dumps(rep, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o)).replace("NaN", "null"))
    with open(os.path.join(LOGS, "market_report.json"), "w") as f:
        json.dump(clean, f, indent=1)
    W = {w["ticker"]: w for w in rep["watch"]}; a = rep["account"]
    row = dict(time_ny=rep["generated_ny"], kind=rep["kind"], session=rep["session"], spy=W.get("SPY", {}).get("last"),
               spy_chg=W.get("SPY", {}).get("chg"), vix=W.get("^VIX", {}).get("last"), state=rep["condition"]["state"],
               vol20=rep["condition"]["vol20"], est_equity=a["est_equity"], day_pl=a["day_pl"], unrealized=a["unrealized"],
               n_positions=a["n_positions"], n_winning=a["n_winning"], headline=rep["headline"],
               summary=" ".join(rep["market_lines"] + rep["strategy_lines"]))
    p = os.path.join(LOGS, "market_reports.csv")
    old = read("logs/market_reports.csv")
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).tail(600).to_csv(p, index=False)

def main():
    tick = [t for t, _ in WATCH + SECTORS] + [s for s, _ in FUT.values()]
    pos = read("positions.csv"); log = read("logs/targets.csv")
    tick += list(pos.ticker) if "ticker" in pos else []
    if len(log) and "for_day" in log:
        od = read(f"out/orders_{log.for_day.iloc[-1]}.csv")
        tick += [t for t in od.get("ticker", []) if isinstance(t, str) and t not in FUT]
    daily = fetch_daily([t for t in tick if isinstance(t, str)])
    rep = build(daily, fetch_intraday("SPY"), fetch_spy_long(), dt.datetime.now(dt.timezone.utc))
    save(rep)
    print(rep["headline"]); print("\n".join(rep["market_lines"] + rep["strategy_lines"]))

if __name__ == "__main__":
    main()
