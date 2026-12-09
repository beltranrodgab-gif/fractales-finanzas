"""Daily paper-trading program for the FROZEN system (FROZEN_SYSTEM.md).

Run once a day after the US close (server cron ~22:30 CET):
    python paper_daily.py [--equity 100000]
Writes, for the next trading day:
    out/orders_YYYY-MM-DD.csv     every order: stocks (A, C, abroad), futures contract changes, exits
    out/report_YYYY-MM-DD.md      the day's awareness report (+ PNG charts in out/charts/)
    logs/targets.csv              one row per day: state, weights, caps (paper-vs-backtest log)
It does NOT send orders: enter them in the IBKR paper account (phase 1) until the IBKR link is built.

Files you keep up to date (or the IBKR link will):
    positions.csv  ticker,system,entry_date,entry_price,shares,stop,sector     (system: A, C, AI)
    futures.csv    contract,qty                                                (MES, MNQ, MGC, ZN …)
    equity.csv     date,equity
Engine numbers come from models/frozen_model.pkl (export_model.py; refresh every January).
"""
import os, io, sys, argparse, contextlib, datetime as dt, urllib.request
import numpy as np, pandas as pd, yfinance as yf
import exchange_calendars as xc
import fund_core as FC, awareness_data as AD, fractal_layer as FL, awareness_engine as AE

OUT, LOGS, CACHE = "out", "logs", "data_cache"
for d in (OUT, f"{OUT}/charts", LOGS, CACHE):
    os.makedirs(d, exist_ok=True)
NYSE = xc.get_calendar("XNYS")
A_SLOTS, A_W, C_SLOTS, C_W, AI_SLOTS, AI_W, SECTOR_MAX = 20, 0.05, 10, 0.04, 10, 0.10, 5
FUNDS = ["SPY", "QQQ", "VGTSX", "VEIEX", "VGSIX", "VUSTX", "VFITX"]; FUTS = ["GC=F", "^SPGSCI", "DX-Y.NYB"]
# Below this equity, whole micro-futures contracts round most targets to 0, so the four futures targets are held as
# exact-dollar ETF positions instead (same weights; paper_sim charges the T-bill rate on them so they earn what futures
# would). Rule change log: PAPER_TRADING.md "ETF mode" (2026-12-07).
ETF_MODE_BELOW = 250_000
ETF_FOR = {"MES": "SPY", "MNQ": "QQQ", "MGC": "GLD", "ZN": "IEF"}
M_INSTR = {"SPY": "MES", "QQQ": "MNQ", "GC=F": "MGC", "VUSTX": "ZN", "VFITX": "ZN",
           "VGTSX": "UCITS world ex-US (e.g. MSCI World ex-USA)", "VEIEX": "UCITS emerging markets",
           "VGSIX": "UCITS developed REITs", "^SPGSCI": "UCITS broad commodities", "DX-Y.NYB": "USD index future / FX"}

def quiet():
    s = contextlib.ExitStack()
    s.enter_context(contextlib.redirect_stdout(io.StringIO())); s.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return s

def dl(symbols, start="1998-01-01", tries=4, retry_missing=True):
    """Download daily bars; symbols that come back empty are retried on their own (Yahoo sometimes throttles)."""
    import time
    def get(syms):
        with quiet():
            return yf.download(syms, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
    def missing(d, syms):
        have = set(d.columns.get_level_values(0)) if d is not None and len(d) else set()
        return [x for x in syms if x not in have or d[x]["Close"].dropna().empty]
    d = None
    for k in range(tries):
        d = get(symbols)
        if d is not None and len(d):
            break
        time.sleep(10 * (k + 1))
    if d is None or not len(d):
        raise RuntimeError(f"download failed: {symbols[:5]}…")
    if retry_missing:
        for k in range(tries):
            miss = missing(d, symbols)
            if not miss:
                break
            time.sleep(5 * (k + 1))
            for x in miss:
                e = get([x])
                if e is not None and len(e) and x in e.columns.get_level_values(0) and not e[x]["Close"].dropna().empty:
                    d = pd.concat([d.drop(columns=x, level=0, errors="ignore"), e[[x]]], axis=1)
        miss = missing(d, symbols)
        if miss:
            print(f"  [data] still missing after retries: {miss}")
    return d

def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def stock_features(df):
    c, h, l, v = df.Close, df.High, df.Low, df.Volume
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    lp = np.log(c); lr = lp.diff()
    hurst = (0.5 * np.log(lp.diff(10).rolling(100).var() / (10 * lr.rolling(100).var())) / np.log(10) + 0.5).clip(0, 1)
    return dict(close=c.iloc[-1], atr=tr.rolling(10).mean().iloc[-1], rsi=rsi(c).iloc[-1],
                sma200=c.rolling(200).mean().iloc[-1], dv=(c * v).rolling(20).mean().iloc[-1], hurst=hurst.iloc[-1],
                last=c.index[-1])

def read_csv(path, cols):
    """Missing or empty file (e.g. a day with no orders) -> empty frame with `cols`."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame(columns=cols)
    try:
        return pd.read_csv(path, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=cols)

def last_closed_session(buffer_min=20):
    """Latest NYSE session whose close was at least `buffer_min` minutes ago."""
    now = pd.Timestamp.now(tz="UTC")
    s = NYSE.date_to_session(now.tz_localize(None).normalize(), "previous")
    while NYSE.session_close(s) > now - pd.Timedelta(minutes=buffer_min):
        s = NYSE.previous_session(s)
    return pd.Timestamp(s).tz_localize(None) if pd.Timestamp(s).tz is not None else pd.Timestamp(s)

def engine_inputs(mk, DATES, model):
    """HMM features and awareness z-scores, built exactly as in the backtest (also used by live_check.py)."""
    close = lambda s: mk[s].Close.dropna()
    SPY = close("SPY").reindex(DATES)
    lr = np.log(SPY).diff()
    vix_t = close("^VIX").reindex(DATES, method="ffill")
    FEAT = pd.DataFrame({"r5": lr.rolling(5).sum(), "v20": lr.rolling(20).std() * np.sqrt(252), "lvix": np.log(vix_t),
                         "d200": SPY / SPY.rolling(200).mean() - 1})
    PXall = pd.DataFrame({s: close(s) for s in ["^TNX", "^IRX", "VWEHX", "VFITX"]})
    PXd = PXall.reindex(PXall.index.union(DATES)).ffill().reindex(DATES)
    FEAT["curve"] = (PXd["^TNX"] - PXd["^IRX"]).ffill()
    FEAT["credit"] = (PXd["VWEHX"].pct_change(60) - PXd["VFITX"].pct_change(60)).ffill()
    bad = [c for c in FEAT if FEAT[c].iloc[-260:].isna().all()]
    if bad:
        raise RuntimeError(f"engine inputs missing (download failed?): {bad}")
    FEAT = FEAT.dropna()[model["feature_cols"]]
    RAW = AD.build(DATES)
    FR = FL.market_layer(lr.dropna()).reindex(DATES)
    Z = AE.stress_z(RAW.join(FR))
    COMP = pd.DataFrame({g: Z[[k for k in Z if AE.READINGS[k][1] == g]].mean(axis=1) for g in AE.GROUPS}).mean(axis=1)
    return FEAT, Z, COMP, lr

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--equity", type=float, default=None); args = ap.parse_args()
    model = FC.load_model()
    kill, notes = [], []

    # ------------------------------------------------ market data + calendar
    mk = dl(["SPY", "^VIX", "^IRX", "^TNX", "VWEHX", "VFITX", "QQQ", "^GSPC", "^NDX", "ZN=F"] +
            [s for s in FUNDS + FUTS if s not in ("SPY", "QQQ", "VFITX")])
    last = last_closed_session()                         # never use a bar of a session that is still trading
    mk = mk.loc[:last]
    spy = mk["SPY"].dropna(); DATES = spy.index
    today = DATES[-1]
    if (pd.Timestamp(dt.date.today()) - today).days > 4:
        kill.append(f"stale data: last SPY bar {today.date()}")
    nxt = NYSE.next_session(today) if NYSE.is_session(today) else NYSE.date_to_session(today, "next")
    nxt = pd.Timestamp(nxt).tz_localize(None)
    close = lambda s: mk[s].Close.dropna()
    SPY = spy.Close; VIX = close("^VIX")
    vix_today = float(VIX.reindex(DATES, method="ffill").iloc[-1])
    vix_sig = float(VIX.reindex(DATES, method="ffill").iloc[-2])   # backtest: signal day uses the PREVIOUS close's VIX

    FEAT, Z, COMP, lr = engine_inputs(mk, DATES, model)
    calm = calm_dips_shadow(today, {t: close(t).loc[:today] for t in ["SPY", "QQQ"]}, VIX)
    if calm["action"].ne("hold").any() or calm["holding_tomorrow"].any():
        notes.append("calm index-dip shadow book: " + ", ".join(f"{r.ticker} {r.action}" for r in calm.itertuples()) + " (not traded)")

    # calendar sleeves for tomorrow
    month_sessions = NYSE.sessions_in_range(nxt.replace(day=1), (nxt + pd.offsets.MonthEnd(0)))
    pos = list(month_sessions.tz_localize(None) if month_sessions.tz is not None else month_sessions).index(nxt)
    tom_tomorrow = float(pos < 3 or pos >= len(month_sessions) - 2)
    fd = AD.fomc_dates(); nd = fd[fd >= nxt]
    days_to = len(NYSE.sessions_in_range(nxt, nd[0])) - 1 if len(nd) else 99
    fomc_tomorrow = float(days_to in (0, 1))
    # System B gate (SPY 12-month return > 0 at the last month-end ≤ today)
    is_me = DATES.to_series().dt.month != DATES.to_series().shift(-1).dt.month
    is_me.iloc[-1] = nxt.month != today.month
    tsm = (SPY / SPY.shift(252) - 1 > 0).astype(float).where(is_me.values).ffill()
    b_gate_tomorrow = float(tsm.iloc[-1])
    # M: monthly multi-asset trend weights (decided at the last month-end ≤ today)
    rf_d = (close("^IRX").reindex(DATES, method="ffill").shift(1) / 100 / 252).fillna(0)
    PXm = pd.DataFrame({s: close(s) for s in FUNDS + FUTS})
    PXm = PXm.reindex(PXm.index.union(DATES)).ffill().reindex(DATES)
    R = PXm.pct_change(); EXR = R.copy(); EXR[FUNDS] = R[FUNDS].sub(rf_d, axis=0)
    mom = np.log1p(EXR).rolling(252, min_periods=252).sum(); vol = EXR.rolling(60, min_periods=60).std() * np.sqrt(252)
    w_m = (np.sign(mom) * 0.10 / vol).clip(-2, 2); w_m = w_m.div(w_m.notna().sum(axis=1).replace(0, np.nan), axis=0)
    Wm_tomorrow = w_m.loc[is_me.values].iloc[-1].fillna(0)
    m_eq = float(Wm_tomorrow[["SPY", "QQQ", "VGTSX", "VEIEX", "VGSIX"]].sum())

    # ------------------------------------------------ account
    positions = read_csv("positions.csv", ["ticker", "system", "entry_date", "entry_price", "shares", "stop", "sector"])
    futures = read_csv("futures.csv", ["contract", "qty"])
    eqf = read_csv("equity.csv", ["date", "equity"])
    equity = args.equity or (float(eqf.equity.iloc[-1]) if len(eqf) else 100_000.0)
    if len(eqf) > 1:
        e = eqf.equity.astype(float)
        if e.iloc[-1] / e.iloc[-2] - 1 < -0.03:
            kill.append("account lost more than 3% on the last day")
        if e.iloc[-1] / e.cummax().iloc[-1] - 1 < -0.15:
            kill.append("account more than 15% below its peak")

    # ------------------------------------------------ stock data (US universe + abroad)
    syms = AD_universe()
    day_cache = f"{CACHE}/paper_{today.date()}.pkl"
    if os.path.exists(day_cache):
        data, failed = pd.read_pickle(day_cache)
    else:
        data, failed = {}, 0
        for s in range(0, len(syms), 200):
            part = syms[s:s + 200]
            try:
                raw = dl(part, start=(today - pd.DateOffset(months=16)).date().isoformat(), retry_missing=False)
            except RuntimeError:
                failed += len(part); continue
            for t in part:
                try:
                    df = raw[t].dropna()
                except KeyError:
                    failed += 1; continue
                if len(df) > 300:          # backtest skips stocks with ≤ 300 days of history
                    data[t] = df
                else:
                    failed += 1
        pd.to_pickle((data, failed), day_cache)
    data = {t: df for t, df in data.items() if len(df) > 300}
    if failed / max(len(syms), 1) > 0.2:
        kill.append(f"{failed} of {len(syms)} stock downloads failed")
    F = pd.DataFrame({t: stock_features(df.loc[:today]) for t, df in data.items() if len(df.loc[:today]) > 300}).T
    F = F[F["last"] == today].drop(columns="last").astype(float)
    sectors = pd.read_csv(f"{CACHE}/sectors.csv", keep_default_na=False).set_index("ticker").sector \
        if os.path.exists(f"{CACHE}/sectors.csv") else pd.Series(dtype=str)

    # slot use exactly as the backtest: 5% per open A trade, 10% per open abroad trade, counting trades
    # that closed today too (the backtest counts the exit day as occupied)
    trades = read_csv(f"{LOGS}/trades.csv", ["system", "exit_date"])
    def n_open(sys_):
        return int((positions.system == sys_).sum() + ((trades.system == sys_) & (trades.exit_date.astype(str) == str(today.date()))).sum())
    a_occ, ai_occ = A_W * n_open("A"), AI_W * n_open("AI")

    # ------------------------------------------------ the engine
    W, info = FC.weights_for_tomorrow(model, FEAT, Z.iloc[-1].to_dict(), today, a_occ, b_gate_tomorrow, ai_occ,
                                      tom_tomorrow, fomc_tomorrow, m_eq)
    orders = []
    # exits first (always allowed)
    for _, p in positions.iterrows():
        f = F.loc[p.ticker] if p.ticker in F.index else None
        held = len(NYSE.sessions_in_range(pd.Timestamp(p.entry_date), today))
        if f is None:
            orders.append(dict(system=p.system, ticker=p.ticker, action="CHECK", note="no price today")); continue
        if p.system in ("A", "AI") and (f.rsi > 65 or held >= 10):
            orders.append(dict(system=p.system, ticker=p.ticker, action="SELL at open", shares=p.shares,
                               note=f"RSI {f.rsi:.0f}, held {held}d"))
        if p.system == "C" and (f.rsi < 35 or held >= 10):
            orders.append(dict(system="C", ticker=p.ticker, action="COVER at open", shares=p.shares,
                               note=f"RSI {f.rsi:.0f}, held {held}d"))

    us = F.loc[[t for t in F.index if "." not in t]]
    held = set(positions.ticker)                       # backtest: no new signal on a stock while its trade is open
    # System A — dip buyer (signal today needs yesterday's VIX > 20, as in the backtest)
    if not kill and vix_sig > 20:
        free = A_SLOTS - int((positions.system == "A").sum())
        held_sec = positions[positions.system == "A"].sector.value_counts().to_dict()
        cand = us[~us.index.isin(held) & (us.close > us.sma200) & (us.close > 5) & (us.dv > 10e6) & (us.rsi < 15) & (us.hurst < 0.5)].sort_values("rsi")
        for t, f in cand.iterrows():
            if free <= 0:
                break
            sec = sectors.get(t, "") or "Unknown"
            if sec != "Unknown" and held_sec.get(sec, 0) >= SECTOR_MAX:
                continue
            lim = f.close - 0.5 * f.atr; w = A_W * W.A
            orders.append(dict(system="A", ticker=t, action="BUY limit (tomorrow only)", limit=round(lim, 2),
                               shares=int(w * equity / lim), stop=round(lim - 3 * f.atr, 2), sector=sec,
                               note=f"RSI {f.rsi:.1f}, Hurst {f.hurst:.2f}"))
            free -= 1                                 # backtest: sector cap counts open trades only, not today's orders
        shadow = prob_shadow(cand, data, today, VIX, SPY, A_SLOTS - int((positions.system == "A").sum()),
                             held_sec, sectors, W.A, equity, orders)
        if shadow is not None and len(shadow):
            notes.append(f"probability shadow book: {len(shadow)} A candidates scored, {int(shadow.shadow_take.sum())} shadow picks "
                         "(see 'Probability shadow book' below; real orders unchanged)")
    # System C — crash shorts (crash regime on the signal day: SPY below its 200-day average at yesterday's close
    # AND yesterday's VIX > 25 — exactly the backtest's CRASH gate)
    crash = bool(SPY.iloc[-2] < SPY.rolling(200).mean().iloc[-2]) and vix_sig > 25
    if not kill and crash:
        free = C_SLOTS - int((positions.system == "C").sum())
        cand = us[~us.index.isin(held) & (us.close < us.sma200) & (us.close > 5) & (us.dv >= 50e6) & (us.rsi > 85)].sort_values("rsi", ascending=False)
        for t, f in cand.head(max(free, 0)).iterrows():
            lim = f.close + 0.5 * f.atr; w = C_W * W.C
            orders.append(dict(system="C", ticker=t, action="SHORT limit (tomorrow only)", limit=round(lim, 2),
                               shares=int(w * equity / lim), stop=round(lim + 3 * f.atr, 2), note=f"RSI {f.rsi:.1f}"))
    # AI — abroad (orders for each market's next session)
    if not kill and vix_sig > 20:
        ab = F.loc[[t for t in F.index if "." in t]]
        free = AI_SLOTS - int((positions.system == "AI").sum())
        cand = ab[~ab.index.isin(held) & (ab.close > ab.sma200) & (ab.rsi < 15)].sort_values("rsi")
        for t, f in cand.head(max(free, 0)).iterrows():
            lim = f.close - 0.5 * f.atr; w = AI_W * W.AI
            orders.append(dict(system="AI", ticker=t, action="BUY limit (next local session)", limit=round(lim, 2),
                               weight=round(w, 4), note=f"RSI {f.rsi:.1f}; size {w:.1%} of equity in local currency (FX-hedged)",
                               stop=round(lim - 3 * f.atr, 2)))

    # ------------------------------------------------ futures: net every sleeve into contracts
    tgt = {"MES": 0.5 * W.B * info["b_exp"] - W.H * a_occ + W.TOM * tom_tomorrow + W.FOMC * fomc_tomorrow + W.M * Wm_tomorrow["SPY"],
           "MNQ": 0.5 * W.B * info["b_exp"] + W.M * Wm_tomorrow["QQQ"],
           "MGC": 0.5 * W["T"] + W.M * Wm_tomorrow["GC=F"],
           "ZN": 0.5 * W["T"] + W.M * (Wm_tomorrow["VUSTX"] + Wm_tomorrow["VFITX"])}
    have = dict(zip(futures.contract, futures.qty.astype(int))) if len(futures) else {}
    fut_rows = []
    etf_mode = equity < ETF_MODE_BELOW
    if etf_mode:                       # hold the targets as ETF dollars; close any contracts still held
        etf_rows = [dict(market=ETF_FOR[c], instrument=f"{ETF_FOR[c]} (instead of {c})", target_weight=round(w, 3),
                         notional=round(w * equity)) for c, w in tgt.items()]
        tgt = {c: 0.0 for c in tgt}
        notes.append(f"ETF mode (equity < {ETF_MODE_BELOW:,}): futures targets held as exact-dollar ETF positions "
                     + ", ".join(f"{r['market']} {r['notional']:+,}" for r in etf_rows))
    for c, w in tgt.items():
        spec = FC.CONTRACTS[c]; px = float(close(spec["px"]).iloc[-1])
        n = FC.contracts(w * equity, px, spec["mult"]); cur = int(have.get(c, 0))
        fut_rows.append(dict(contract=c, target_weight=round(w, 3), notional=round(w * equity), contracts_target=n,
                             contracts_now=cur, change=n - cur, one_contract=round(px * spec["mult"])))
        if n != cur and not (kill and n > cur and w > 0):
            orders.append(dict(system="futures", ticker=c, action=("BUY" if n > cur else "SELL") + " at open",
                               shares=abs(n - cur), note=f"target {n} ({w:+.1%} of equity)"))
    small = [r["contract"] for r in fut_rows if r["contracts_target"] == 0 and abs(r["notional"]) > 0.25 * r["one_contract"]]
    if small and not etf_mode:
        notes.append(f"account too small for whole contracts of {', '.join(small)}: target rounds to 0 "
                     "(the backtest assumes exact sizes; this gap is tracked in the paper-vs-backtest log)")
    ucits = [dict(market=k, instrument=M_INSTR[k], target_weight=round(W.M * Wm_tomorrow[k], 3),
                  notional=round(W.M * Wm_tomorrow[k] * equity)) for k in ["VGTSX", "VEIEX", "VGSIX", "^SPGSCI", "DX-Y.NYB"]]
    if etf_mode:
        ucits += etf_rows

    # ------------------------------------------------ outputs
    O = pd.DataFrame(orders)
    O.to_csv(f"{OUT}/orders_{nxt.date()}.csv", index=False)
    pd.DataFrame(ucits).to_csv(f"{OUT}/ucits_{nxt.date()}.csv", index=False)
    log = dict(date=today.date(), for_day=nxt.date(), state=info["state"], stress_z=round(float(COMP.iloc[-1]), 2),
               **{f"w_{k}": round(v, 3) for k, v in W.items()}, gross=round(info["gross"], 2), beta=round(info["beta"], 2),
               a_occ=round(a_occ, 3), equity=equity, n_orders=len(O), kill="; ".join(kill))
    lf = f"{LOGS}/targets.csv"
    pd.concat([read_csv(lf, list(log)), pd.DataFrame([log])]).drop_duplicates("date", keep="last").to_csv(lf, index=False)
    charts = make_charts(today, W, info, COMP, SPY, data, O, eqf)
    write_report(today, nxt, W, info, Z, COMP, kill, O, pd.DataFrame(fut_rows), pd.DataFrame(ucits), equity, vix_today,
                 crash, tom_tomorrow, fomc_tomorrow, b_gate_tomorrow, charts, model, notes)
    print(f"{today.date()} → orders for {nxt.date()}: {len(O)}  ·  state {info['state']}  ·  "
          f"{'KILL: ' + '; '.join(kill) if kill else 'kill switches clear'}")
    print(f"report: {OUT}/report_{nxt.date()}.md")
    # observation-only research layer (TRIALS row 66): OFF by default; runs after every order, log and the report are
    # written, logs to logs/market_states.csv only, and catches its own errors — trading behaviour is unchanged
    import market_states as MS
    MS.run_if_enabled(mk["SPY"].loc[:today], LOGS)

def AD_universe():
    path = f"{CACHE}/nasdaqtraded.txt"
    if not os.path.exists(path) or dt.date.today().weekday() == 0:
        try:
            urllib.request.urlretrieve("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt", path)
        except Exception:
            pass
    df = pd.read_csv(path, sep="|", keep_default_na=False)[:-1]
    df = df[(df.ETF == "N") & (df["Test Issue"] == "N") & (df["Nasdaq Traded"] == "Y") & df["Listing Exchange"].isin(["Q", "N", "A"])]
    name = df["Security Name"].str.lower()
    keep = (name.str.contains("common stock|ordinary shares|class a|class b|common shares")
            & ~name.str.contains("warrant|right|unit|preferred|depositary|notes|debenture|%"))
    us = sorted(s.replace(".", "-") for s in df[keep].Symbol if s and "$" not in s)
    src = open("system_a_global_test.py").read(); G = {}
    exec(src[src.index("MARKETS = {"):src.index("# %% Data")], G)
    abroad = [f"{t}{suf}" for suf, (_, _, names) in G["MARKETS"].items() for t in names.split()]
    return us + abroad

def make_charts(today, W, info, COMP, SPY, data, O, eqf):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    files = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    W.plot.bar(ax=ax[0], color="#4a6fa5"); ax[0].set_title("Sleeve weights for tomorrow"); ax[0].axhline(0, color="k", lw=0.5)
    COMP.loc[today - pd.DateOffset(years=2):].plot(ax=ax[1], color="#a54a4a"); ax[1].axhline(2, ls="--", color="grey")
    ax[1].set_title("Composite stress (z) — 2 = extreme"); fig.tight_layout()
    files["engine"] = f"{OUT}/charts/engine_{today.date()}.png"; fig.savefig(files["engine"], dpi=110); plt.close(fig)
    if len(eqf) > 1:
        fig, ax = plt.subplots(figsize=(11, 3)); e = eqf.set_index(pd.to_datetime(eqf.date)).equity.astype(float)
        e.plot(ax=ax); ax.set_title("Account value"); fig.tight_layout()
        files["equity"] = f"{OUT}/charts/equity_{today.date()}.png"; fig.savefig(files["equity"], dpi=110); plt.close(fig)
    new = O[O.action.astype(str).str.contains("limit")] if len(O) else O
    for _, o in new.head(12).iterrows():
        df = data.get(o.ticker)
        if df is None:
            continue
        c = df.Close.iloc[-250:]
        fig, ax = plt.subplots(figsize=(6, 2.6))
        c.plot(ax=ax, lw=1); df.Close.rolling(200).mean().iloc[-250:].plot(ax=ax, lw=1, color="grey")
        ax.axhline(o.limit, color="green", ls="--", lw=0.8); ax.axhline(o.stop, color="red", ls="--", lw=0.8)
        ax.set_title(f"{o.system} {o.ticker}: {o.action} {o.limit} · stop {o.stop} · {o.note}", fontsize=8); fig.tight_layout()
        p = f"{OUT}/charts/{o.ticker}_{today.date()}.png"; fig.savefig(p, dpi=100); plt.close(fig); files[o.ticker] = p
    return files

def calm_dips_shadow(today, closes, VIX):
    """Shadow book (TRIALS row 48): index dips in calm uptrends, SPY and QQQ. Signal at the close: yesterday's VIX <= 20,
    close > 200-day average, RSI(2) < 10 -> buy at the next open; sell at the next open after a close above the 5-day
    average or after 10 days. The state is rebuilt from price history each day (same loop as fund_v17_new.py).
    Size if it were traded: 25% of equity per index (0.5 x 0.5), via MES / MNQ. Logged only; never traded."""
    rows = []
    for t, c in closes.items():
        vy = VIX.shift(1).reindex(c.index, method="ffill")
        r2 = rsi(c); sig = ((vy <= 20) & (c > c.rolling(200).mean()) & (r2 < 10)).values
        ex = (c > c.rolling(5).mean()).values
        inpos, held, now = False, 0, False
        for i in range(len(c)):
            now = inpos                                   # holding during day i (entered at its open)
            if inpos:
                held += 1
                if ex[i] or held >= 10:
                    inpos = False
            elif sig[i]:
                inpos, held = True, 0
        action = "BUY at open" if inpos and not now else ("SELL at open" if now and not inpos else "hold")
        rows.append(dict(date=today.date(), ticker=t, rsi2=round(float(r2.iloc[-1]), 1), vix_yesterday=round(float(vy.iloc[-1]), 1),
                         above_200d=bool(c.iloc[-1] > c.rolling(200).mean().iloc[-1]), holding_now=now, holding_tomorrow=inpos,
                         action=action, weight_if_traded=0.25))
    out = pd.DataFrame(rows)
    lf = f"{LOGS}/shadow_calm.csv"
    old = read_csv(lf, list(out.columns))
    old = old[old.date.astype(str) != str(today.date())]
    pd.concat([old, out]).to_csv(lf, index=False)
    return out


def prob_shadow(cand, data, today, VIX, SPY, free, held_sec, sectors, w_A, equity, orders):
    """Shadow book (TRIALS row 26): score today's A candidates with models/prob_model.pkl, add P to the real
    A orders, and log what a probability-ordered, probability-sized book would buy. Never changes real orders."""
    path = "models/prob_model.pkl"
    if not os.path.exists(path) or not len(cand):
        return None
    import pickle, prob_model as PM
    model = pickle.load(open(path, "rb"))
    mc = PM.market_clues(VIX, SPY, today)
    X = pd.DataFrame({t: {**PM.stock_clues(data[t].loc[:today]), **mc} for t in cand.index}).T
    X["rsi"] = cand.rsi                                     # exactly the signal's RSI
    X["p"] = PM.predict(model, X)
    X = X.assign(real_rank=np.arange(1, len(X) + 1)).sort_values("p", ascending=False)
    take, sec_n = [], dict(held_sec)
    for t in X.index:
        sec = sectors.get(t, "") or "Unknown"
        ok = free > 0 and not (sec != "Unknown" and sec_n.get(sec, 0) >= SECTOR_MAX)
        take.append(ok); free -= ok
    X["shadow_take"] = take
    X["shadow_weight"] = np.where(X.shadow_take, PM.size(X.p) * w_A, 0.0)
    real = {o["ticker"] for o in orders if o["system"] == "A" and o["action"].startswith("BUY")}
    X["real_take"] = X.index.isin(list(real))
    for o in orders:
        if o["system"] == "A" and o["ticker"] in X.index:
            o["note"] += f", P(profit) {X.p[o['ticker']]:.0%}"
    X["shadow_limit"] = (cand.close - 0.5 * cand.atr).reindex(X.index).round(2)
    X["shadow_shares"] = (X.shadow_weight * equity / X.shadow_limit).fillna(0).astype(int)
    log = X.reset_index(names="ticker").assign(date=today.date(), model=model.get("trained_on", ""))
    cols = ["date", "ticker", "p", "real_rank", "real_take", "shadow_take", "shadow_weight", "shadow_limit", "shadow_shares",
            *PM.FEATS, "model"]
    lf = f"{LOGS}/shadow_prob.csv"
    old = read_csv(lf, cols)
    old = old[old.date.astype(str) != str(today.date())]
    pd.concat([old, log[cols]]).to_csv(lf, index=False)
    return X


def write_report(today, nxt, W, info, Z, COMP, kill, O, FUT, UC, equity, vix, crash, tom, fomc, bgate, charts, model, notes=()):
    L = [f"# Daily report — {today.date()} close → orders for {nxt.date()}", ""]
    L += [f"**Kill switches:** {'ON — ' + '; '.join(kill) if kill else 'all clear'}", "",
          f"**Market state:** {info['state']} of 0–5 (calm → wild) · probabilities {', '.join(f'{x:.2f}' for x in info['state_probs'])}",
          f"**Stress:** composite z {COMP.iloc[-1]:+.2f} · VIX {vix:.1f} (signals use the previous close's VIX) · crash regime tomorrow: {crash} · "
          f"System B {'on' if bgate else 'off'} · turn-of-month tomorrow: {bool(tom)} · Fed drift tomorrow: {bool(fomc)}",
          f"**Caps:** gross {info['gross']:.2f} (≤ {model['gross_cap']}) · stock exposure {info['beta']:.2f} (≤ {model['beta_cap']}) "
          f"→ 1987-style day ≈ {info['worst_1987_day']:.0%} · scale {info['scale']:.2f}", "",
          *[f"> note: {n}" for n in notes], "",
          "## Sleeve weights for tomorrow", "", W.round(3).to_frame("weight").T.to_markdown(), "",
          f"![engine]({os.path.relpath(charts['engine'], OUT)})", ""]
    if "equity" in charts:
        L += [f"![equity]({os.path.relpath(charts['equity'], OUT)})", ""]
    L += ["## Awareness readings (z, higher = more stress)", "", Z.iloc[-1].round(2).to_frame("z").T.to_markdown(), "",
          "## Futures (equity €/$ {:,.0f})".format(equity), "", FUT.to_markdown(index=False), "",
          "## Trend sleeve markets without a micro future (use UCITS ETFs)", "", UC.to_markdown(index=False), "",
          "## Orders", "", O.to_markdown(index=False) if len(O) else "_no orders_", ""]
    sc = f"{LOGS}/shadow_calm.csv"
    if os.path.exists(sc):
        S = pd.read_csv(sc); S = S[S.date.astype(str) == str(today.date())]
        if len(S):
            L += ["## Calm index-dip shadow book (not traded — TRIALS row 48)", "",
                  "Buy SPY/QQQ dips (RSI(2) < 10) in calm uptrends (yesterday's VIX ≤ 20, above the 200-day average); "
                  "sell after a close above the 5-day average or 10 days.", "",
                  S.drop(columns="date").to_markdown(index=False), ""]
    sp = f"{LOGS}/shadow_prob.csv"
    if os.path.exists(sp):
        S = pd.read_csv(sp); S = S[S.date.astype(str) == str(today.date())]
        if len(S):
            S = S.assign(p=S.p.map("{:.0%}".format), shadow_weight=S.shadow_weight.map("{:.1%}".format))
            L += ["## Probability shadow book (not traded — tracked until paper trading ends)", "",
                  "Same A candidates, taken in order of P(profit) and sized 2.5–7.5% by it (TRIALS row 26).", "",
                  S[["ticker", "p", "real_rank", "real_take", "shadow_take", "shadow_weight", "shadow_limit", "shadow_shares"]]
                  .to_markdown(index=False), ""]
    for t, p in charts.items():
        if t not in ("engine", "equity"):
            L += [f"![{t}]({os.path.relpath(p, OUT)})"]
    open(f"{OUT}/report_{nxt.date()}.md", "w").write("\n".join(L))

if __name__ == "__main__":
    main()
