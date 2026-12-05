"""Daily order list for paper trading — Systems A, B and C (rules as in fund_engine.py).

Run once a day after the US close (e.g. on the rented server via cron):
    python daily_orders.py
It writes orders_YYYY-MM-DD.csv and prints a summary. It does NOT send orders to a broker:
enter them in the IBKR paper account by hand (or later through NautilusTrader / the IBKR API).

Optional files you keep up to date:
  positions.csv   ticker,system,entry_date,entry_price,shares,stop     (open positions)
  equity.csv      date,equity                                           (account value per day)

Kill switches (no new entries when any is on; exits still listed):
  * market data is stale (SPY's last bar is older than 4 calendar days) or VIX/SPY missing
  * more than 20% of the stock downloads failed
  * account fell more than 3% on the last day, or is more than 15% below its peak
"""
import os, io, contextlib, datetime as dt, urllib.request
import numpy as np, pandas as pd, yfinance as yf

CACHE = "data_cache"; os.makedirs(CACHE, exist_ok=True)
A_SLOTS, A_W, C_SLOTS, C_W, B_TOP, VOL_TARGET = 20, 0.05, 10, 0.04, 30, 0.12

def quiet():
    s = contextlib.ExitStack()
    s.enter_context(contextlib.redirect_stdout(io.StringIO())); s.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return s

def universe():
    path = f"{CACHE}/nasdaqtraded.txt"
    if not os.path.exists(path) or dt.date.today().weekday() == 0:          # refresh weekly
        urllib.request.urlretrieve("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt", path)
    df = pd.read_csv(path, sep="|", keep_default_na=False)[:-1]
    df = df[(df.ETF == "N") & (df["Test Issue"] == "N") & (df["Nasdaq Traded"] == "Y")
            & df["Listing Exchange"].isin(["Q", "N", "A"])]
    name = df["Security Name"].str.lower()
    keep = (name.str.contains("common stock|ordinary shares|class a|class b|common shares")
            & ~name.str.contains("warrant|right|unit|preferred|depositary|notes|debenture|%"))
    return sorted(s.replace(".", "-") for s in df[keep].Symbol if s and "$" not in s)

def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def main():
    today = dt.date.today()
    kill = []
    with quiet():
        spy = yf.download("SPY", period="2y", auto_adjust=True, progress=False)
        vix = yf.download("^VIX", period="3mo", auto_adjust=True, progress=False)
    if spy.empty or vix.empty:
        kill.append("SPY or VIX data missing")
    spy_c = spy.Close.squeeze(); vix_c = vix.Close.squeeze()
    if (pd.Timestamp(today) - spy_c.index[-1]).days > 4:
        kill.append(f"stale data: last SPY bar {spy_c.index[-1].date()}")
    vix_now = float(vix_c.iloc[-1])                       # becomes "yesterday's VIX" for tomorrow
    spy_up = bool(spy_c.iloc[-1] > spy_c.rolling(200).mean().iloc[-1])
    crash = (not spy_up) and vix_now > 25

    # account kill switches + volatility scale
    scale = 1.0
    if os.path.exists("equity.csv"):
        eq = pd.read_csv("equity.csv", parse_dates=["date"]).set_index("date").equity
        if len(eq) > 1 and eq.iloc[-1] / eq.iloc[-2] - 1 < -0.03:
            kill.append("account lost more than 3% on the last day")
        if eq.iloc[-1] / eq.cummax().iloc[-1] - 1 < -0.15:
            kill.append("account more than 15% below its peak")
        r = eq.pct_change().dropna()
        if len(r) >= 60:
            scale = float(np.clip(VOL_TARGET / (r.tail(60).std() * np.sqrt(252)), 0.25, 1.0))

    pos = pd.read_csv("positions.csv", parse_dates=["entry_date"]) if os.path.exists("positions.csv") else \
        pd.DataFrame(columns=["ticker", "system", "entry_date", "entry_price", "shares", "stop"])

    syms = universe()
    data, failed = {}, 0
    day_cache = f"{CACHE}/daily_{today.isoformat()}.pkl"
    if os.path.exists(day_cache):
        data, failed = pd.read_pickle(day_cache)
    for s in range(0, len(syms) if not data else 0, 200):
        part = syms[s:s + 200]
        with quiet():
            raw = yf.download(part, period="14mo", auto_adjust=True, progress=False, group_by="ticker", threads=True)
        for t in part:
            try:
                df = raw[t].dropna()
            except KeyError:
                failed += 1; continue
            if len(df) >= 220:
                data[t] = df
            else:
                failed += 1
    pd.to_pickle((data, failed), day_cache)
    if failed / len(syms) > 0.2:
        kill.append(f"{failed} of {len(syms)} downloads failed")

    orders = []
    feats = {}
    for t, df in data.items():
        c, h, l, v = df.Close, df.High, df.Low, df.Volume
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        feats[t] = dict(close=c.iloc[-1], atr=tr.rolling(10).mean().iloc[-1], rsi=rsi(c).iloc[-1],
                        sma200=c.rolling(200).mean().iloc[-1], dv=(c * v).rolling(20).mean().iloc[-1],
                        mom=c.iloc[-22] / c.iloc[-253] - 1 if len(c) > 253 else np.nan)
    F = pd.DataFrame(feats).T.astype(float)

    # exits for open positions
    for _, p in pos.iterrows():
        f = feats.get(p.ticker)
        if f is None:
            orders.append(dict(system=p.system, ticker=p.ticker, action="CHECK", note="no data today")); continue
        held = int(np.busday_count(p.entry_date.date(), today)) + 1
        if p.system == "A" and (f["rsi"] > 65 or held >= 10):
            orders.append(dict(system="A", ticker=p.ticker, action="SELL at open", shares=p.shares,
                               note=f"RSI {f['rsi']:.0f}, held {held}d"))
        if p.system == "C" and (f["rsi"] < 35 or held >= 10):
            orders.append(dict(system="C", ticker=p.ticker, action="COVER at open", shares=p.shares,
                               note=f"RSI {f['rsi']:.0f}, held {held}d"))

    # System A new entries
    if not kill and vix_now > 20:
        free = A_SLOTS - int((pos.system == "A").sum())
        cand = F[(F.close > F.sma200) & (F.close > 5) & (F.dv > 10e6) & (F.rsi < 15)].sort_values("rsi")
        for t, f in cand.head(max(free, 0)).iterrows():
            orders.append(dict(system="A", ticker=t, action="BUY limit (tomorrow only)",
                               limit=round(f.close - 0.5 * f.atr, 2), weight=round(A_W * scale, 4),
                               stop=round(f.close - 0.5 * f.atr - 3 * f.atr, 2), note=f"RSI {f.rsi:.1f}"))

    # System C new entries (crash regime only)
    if not kill and crash:
        free = C_SLOTS - int((pos.system == "C").sum())
        cand = F[(F.close < F.sma200) & (F.close > 5) & (F.dv > 20e6) & (F.rsi > 85)].sort_values("rsi", ascending=False)
        for t, f in cand.head(max(free, 0)).iterrows():
            orders.append(dict(system="C", ticker=t, action="SHORT limit (tomorrow only)",
                               limit=round(f.close + 0.5 * f.atr, 2), weight=round(C_W * scale, 4),
                               stop=round(f.close + 0.5 * f.atr + 3 * f.atr, 2), note=f"RSI {f.rsi:.1f}"))

    # System B: month-end rebalance target list
    next_bd = (pd.Timestamp(today) + pd.offsets.BDay(1))
    if next_bd.month != today.month:
        if spy_up and not kill:
            top = F[(F.close > 5) & (F.dv > 20e6) & (F.close > F.sma200)].mom.dropna().nlargest(B_TOP)
            for t, m in top.items():
                orders.append(dict(system="B", ticker=t, action="HOLD target (rebalance)",
                                   weight="equal share of money not used by A", note=f"12-1m return {m:.0%}"))
        else:
            orders.append(dict(system="B", ticker="ALL", action="SELL all B holdings", note="SPY below 200-day avg or kill switch"))

    out = pd.DataFrame(orders)
    fn = f"orders_{today.isoformat()}.csv"
    out.to_csv(fn, index=False)
    print(f"{today}: SPY uptrend={spy_up}, VIX={vix_now:.1f}, crash regime={crash}, vol scale={scale:.2f}")
    print("KILL SWITCH ON: " + "; ".join(kill) if kill else "kill switches: all clear")
    print(f"{len(out)} orders → {fn}")
    if len(out):
        print(out.to_string(index=False))

if __name__ == "__main__":
    main()
