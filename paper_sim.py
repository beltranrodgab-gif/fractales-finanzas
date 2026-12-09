"""Simulated paper account: acts as the broker, so paper trading needs no brokerage account.

Every evening after the US close:
    python paper_sim.py                  # settle every session since the last run, then make tomorrow's orders
    python paper_sim.py --start 100000   # first time only: open the account with $100,000 (fake money)

For each session it settles, in this order (the same rules the backtest uses):
  1. at the open: exits ordered the day before (SELL/COVER at open) and futures contract changes
  2. during the day: new limit orders fill only if the price trades 0.1% through the limit
     (buy: low < limit × 0.999, filled at the lower of open and limit; short: mirror image);
     stops: entry − 3×ATR (long) / entry + 3×ATR (short), checked every day incl. the entry day
  3. at the close: everything marked to market; trend-sleeve ETF targets (UCITS markets) earn that day's return
  4. costs: stock commission max($1, $0.005/share) + 0.05% slippage per side; micro futures $0.62 and
     10-year note $2.00 per contract per side; ETF trades 0.05%; interest: cash earns T-bill − 0.5%,
     borrowed cash pays T-bill + 1.5%, shorts pay 5%/yr borrow fee
Foreign stocks are sized in dollars at the entry exchange rate and treated as currency-hedged (as tested).
Then it runs paper_daily.py, which reads the updated account and writes tomorrow's orders and report.

Files (all created automatically): positions.csv, futures.csv, equity.csv,
logs/fills.csv (every execution), logs/trades.csv (closed trades; pnl = $ after slippage and exit commission), logs/orders_log.csv (filled or not),
logs/ucits.csv (trend-sleeve ETF holdings).
"""
import os, sys, argparse, subprocess, numpy as np, pandas as pd
import paper_daily as PD

LOGS = PD.LOGS
POS_COLS = ["ticker", "system", "entry_date", "entry_price", "shares", "stop", "sector", "last_px", "fx"]
FUT = {"MES": ("ES=F", 5, 0.62), "MNQ": ("NQ=F", 2, 0.62), "MGC": ("GC=F", 10, 0.62), "ZN": ("ZN=F", 1000, 2.00)}
UCITS_PROXY = ["VGTSX", "VEIEX", "VGSIX", "^SPGSCI", "DX-Y.NYB"]
CCY = {".DE": "EUR", ".PA": "EUR", ".AS": "EUR", ".MC": "EUR", ".MI": "EUR", ".L": "GBP", ".SW": "CHF",
       ".T": "JPY", ".HK": "HKD", ".KS": "KRW", ".AX": "AUD"}
SLIP, FILL_PEN, BORROW = 0.0005, 0.001, 0.05
NUMERIC = {"limit", "shares", "stop", "weight", "qty", "equity", "entry_price", "last_px", "fx", "notional", "ret"}

def side_of(system):
    return -1 if system == "C" else 1

def fx_symbol(ticker):
    for suf, c in CCY.items():
        if ticker.endswith(suf):
            return f"{c}USD=X", (0.01 if suf == ".L" else 1.0)     # London quotes are in pence
    return None, 1.0

def commission(shares, price, fx):
    return max(1.0, 0.005 * shares) if fx == 1.0 else max(3.0, 0.0005 * shares * price * fx)

def load(path, cols):
    df = PD.read_csv(path, cols)
    for c in cols:
        if c not in df:
            df[c] = np.nan
    for c in NUMERIC & set(df.columns):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def append(path, rows):
    if rows:
        new = pd.DataFrame(rows)
        new.to_csv(path, mode="a", index=False, header=not os.path.exists(path))

def catch_up_exits(pos, mk, d):
    """No order file for day d (a missed run): apply the exit rules ourselves from the previous close —
    A/AI sell when RSI(2) > 65 or held 10 days, C covers when RSI(2) < 35 or held 10 days."""
    rows, prev = [], PD.NYSE.previous_session(d)
    prev = pd.Timestamp(prev).tz_localize(None) if pd.Timestamp(prev).tz is not None else pd.Timestamp(prev)
    for p in pos.itertuples():
        try:
            c = mk[p.ticker].Close.dropna().loc[:prev]
        except KeyError:
            continue
        if len(c) < 20:
            continue
        r = float(PD.rsi(c).iloc[-1]); held = len(PD.NYSE.sessions_in_range(pd.Timestamp(p.entry_date), prev))
        if (r > 65 if p.system != "C" else r < 35) or held >= 10:
            rows.append(dict(system=p.system, ticker=p.ticker, action="SELL at open" if p.system != "C" else "COVER at open",
                             shares=p.shares, note=f"catch-up exit (missed run): RSI {r:.0f}, held {held}d"))
    return pd.DataFrame(rows, columns=["system", "ticker", "action", "shares", "note"])

def settle():
    eq = load("equity.csv", ["date", "equity"])
    if eq.empty:
        sys.exit("no account yet: run  python paper_sim.py --start 100000")
    last_date = pd.Timestamp(eq.date.iloc[-1]); equity = float(eq.equity.iloc[-1])
    end = PD.last_closed_session()
    sessions = PD.NYSE.sessions_in_range(last_date + pd.Timedelta(days=1), end)
    sessions = [pd.Timestamp(s).tz_localize(None) if pd.Timestamp(s).tz is not None else pd.Timestamp(s) for s in sessions]
    if not sessions:
        print(f"account already settled up to {last_date.date()}"); return
    if len(sessions) > 1:
        print(f"note: {len(sessions)} sessions to settle; exits on days without an order file are applied by rule")

    pos = load("positions.csv", POS_COLS)
    fut = load("futures.csv", ["contract", "qty"])
    uc_held = load(f"{LOGS}/ucits.csv", ["date", "market", "notional"])
    orders = {d: load(f"{PD.OUT}/orders_{d.date()}.csv", ["system", "ticker", "action", "limit", "shares", "stop", "sector", "note", "weight"])
              for d in sessions}
    tick = set(pos.ticker) | {t for o in orders.values() for t, sy in zip(o.ticker, o.system) if sy != "futures"}
    fxs = {fx_symbol(t)[0] for t in tick} - {None}
    syms = sorted(tick | fxs | {v[0] for v in FUT.values()} | set(UCITS_PROXY) | set(PD.ETF_FOR.values()) | {"^IRX", "SPY"})
    mk = PD.dl(syms, start=(last_date - pd.Timedelta(days=90)).date().isoformat())   # 90 days: RSI history for catch-up exits

    def bar(t, d):
        try:
            df = mk[t].dropna(how="all")
        except KeyError:
            return None
        return df.loc[d] if d in df.index and np.isfinite(df.loc[d].Close) else None

    def prev_close(t, d):
        try:
            c = mk[t].Close.dropna()
        except KeyError:
            return np.nan
        c = c[c.index < d]
        return float(c.iloc[-1]) if len(c) else np.nan

    for d in sessions:
        fills, trades, olog = [], [], []
        pnl = costs = 0.0
        o = orders[d]
        if not os.path.exists(f"{PD.OUT}/orders_{d.date()}.csv"):
            o = pd.concat([o, catch_up_exits(pos, mk, d)], ignore_index=True)
        # ---- 1. exits at the open
        for r in o[o.action.astype(str).str.contains("at open") & (o.system != "futures")].itertuples():
            k = pos.index[(pos.ticker == r.ticker) & (pos.system == r.system)]
            b = bar(r.ticker, d)
            if len(k) == 0 or b is None:
                continue
            p = pos.loc[k[0]]; sd = side_of(p.system); fx = float(p.fx); sh = float(p.shares)
            px = float(b.Open) * (1 - sd * SLIP)
            pnl += sd * sh * (px - float(p.last_px)) * fx; c = commission(sh, px, fx); costs += c
            fills.append(dict(date=d.date(), system=p.system, ticker=p.ticker, action="exit at open", shares=sh, price=round(px, 4), cost=round(c, 2), reason=r.note))
            trades.append(dict(system=p.system, ticker=p.ticker, entry_date=p.entry_date, entry=p.entry_price, exit_date=d.date(),
                               exit=round(px, 4), ret=round(sd * (px / float(p.entry_price) - 1), 5), reason="rule exit",
                               shares=sh, pnl=round(sd * sh * (px - float(p.entry_price)) * fx - c, 2)))
            pos = pos.drop(k[0])
        # ---- futures: change contracts at the open, P&L on yesterday's holding close-to-close
        have = dict(zip(fut.contract, fut.qty.astype(int))) if len(fut) else {}
        for c_, (sym, mult, fee) in FUT.items():
            b = bar(sym, d); pc = prev_close(sym, d); q0 = int(have.get(c_, 0))
            if b is None:
                continue
            if q0 and np.isfinite(pc):
                pnl += q0 * mult * (float(b.Close) - pc)
            chg = o[(o.system == "futures") & (o.ticker == c_)]
            if len(chg):
                n = int(chg.shares.iloc[0]) * (1 if str(chg.action.iloc[0]).startswith("BUY") else -1)
                px = float(b.Open) + np.sign(n) * float(b.Open) * 0.0001          # ~1 tick slippage
                pnl += n * mult * (float(b.Close) - px); c = abs(n) * fee; costs += c
                have[c_] = q0 + n
                fills.append(dict(date=d.date(), system="futures", ticker=c_, action="buy" if n > 0 else "sell", shares=abs(n),
                                  price=round(px, 2), cost=round(c, 2), reason=chg.note.iloc[0]))
        fut = pd.DataFrame([dict(contract=k, qty=v) for k, v in have.items() if v != 0], columns=["contract", "qty"])
        # ---- 2. new limit orders
        for r in o[o.action.astype(str).str.contains("limit")].itertuples():
            b = bar(r.ticker, d); sd = side_of(r.system); lim = float(r.limit)
            fxsym, unit = fx_symbol(r.ticker)
            fx = unit * (float(bar(fxsym, d).Close) if fxsym and bar(fxsym, d) is not None else (np.nan if fxsym else 1.0))
            filled = b is not None and np.isfinite(fx) and (
                float(b.Low) < lim * (1 - FILL_PEN) if sd == 1 else float(b.High) > lim * (1 + FILL_PEN))
            olog.append(dict(date=d.date(), system=r.system, ticker=r.ticker, limit=lim, filled=bool(filled)))
            if not filled:
                continue
            en = min(float(b.Open), lim) if sd == 1 else max(float(b.Open), lim)
            sh = float(r.shares) if pd.notna(r.shares) and r.system != "AI" else np.floor(float(r.weight) * equity / (en * fx))
            if sh < 1:
                continue
            st = en - (lim - float(r.stop)) if sd == 1 else en + (float(r.stop) - lim)
            c = commission(sh, en, fx) + SLIP * sh * en * fx; costs += c
            fills.append(dict(date=d.date(), system=r.system, ticker=r.ticker, action="buy" if sd == 1 else "short", shares=sh,
                              price=round(en, 4), cost=round(c, 2), reason=r.note))
            pos = pd.concat([pos, pd.DataFrame([dict(ticker=r.ticker, system=r.system, entry_date=d.date(), entry_price=round(en, 4),
                                                     shares=sh, stop=round(st, 4), sector=r.sector, last_px=en, fx=fx)])], ignore_index=True)
        # ---- stops (every held position, incl. today's entries) and the close mark
        drop = []
        for k, p in pos.iterrows():
            b = bar(p.ticker, d)
            if b is None:
                continue
            sd = side_of(p.system); fx = float(p.fx); sh = float(p.shares); st = float(p.stop)
            new = str(p.entry_date) == str(d.date())
            hit = float(b.Low) <= st if sd == 1 else float(b.High) >= st
            if hit:
                px = st if new else (min(float(b.Open), st) if sd == 1 else max(float(b.Open), st))
                px *= (1 - sd * SLIP)
                pnl += sd * sh * (px - float(p.last_px)) * fx; c = commission(sh, px, fx); costs += c
                fills.append(dict(date=d.date(), system=p.system, ticker=p.ticker, action="stop", shares=sh, price=round(px, 4), cost=round(c, 2), reason="stop hit"))
                trades.append(dict(system=p.system, ticker=p.ticker, entry_date=p.entry_date, entry=p.entry_price, exit_date=d.date(),
                                   exit=round(px, 4), ret=round(sd * (px / float(p.entry_price) - 1), 5), reason="stop",
                                   shares=sh, pnl=round(sd * sh * (px - float(p.entry_price)) * fx - c, 2)))
                drop.append(k)
            else:
                pnl += sd * sh * (float(b.Close) - float(p.last_px)) * fx
                pos.loc[k, "last_px"] = float(b.Close)
        pos = pos.drop(drop)
        # ---- 3. trend-sleeve ETF markets (held at the target notional set for today)
        ut = load(f"{PD.OUT}/ucits_{d.date()}.csv", ["market", "notional"])
        prev = dict(zip(uc_held.market, uc_held.notional.astype(float))) if len(uc_held) else {}
        rows = []
        for r in ut.itertuples():
            b = bar(r.market, d); pc = prev_close(r.market, d); n = float(r.notional)
            costs += 0.0005 * abs(n - prev.get(r.market, 0.0))
            if b is not None and np.isfinite(pc):
                pnl += n * (float(b.Close) / pc - 1)
            rows.append(dict(date=d.date(), market=r.market, notional=n))
        uc_held = pd.DataFrame(rows, columns=["date", "market", "notional"])
        # ---- interest and borrow
        b = bar("^IRX", d); rf = (float(b.Close) / 100 if b is not None else prev_close("^IRX", d) / 100) / 252
        long_mv = float(sum(float(p.shares) * float(p.last_px) * float(p.fx) for _, p in pos.iterrows() if side_of(p.system) == 1))
        short_mv = float(sum(float(p.shares) * float(p.last_px) * float(p.fx) for _, p in pos.iterrows() if side_of(p.system) == -1))
        cash = equity - long_mv
        interest = cash * (max(rf - 0.005 / 252, 0) if cash > 0 else rf + 0.015 / 252) - short_mv * BORROW / 252
        # ETF mode: SPY/QQQ/GLD/IEF stand in for futures, which earn the excess return → pay the T-bill rate on them
        etf_fin = sum(float(r.notional) for r in uc_held.itertuples() if r.market in set(PD.ETF_FOR.values()))
        interest -= etf_fin * rf
        day_pnl = pnl + interest - costs
        equity += day_pnl
        # ---- save
        pos.to_csv("positions.csv", index=False); fut.to_csv("futures.csv", index=False)
        uc_held.to_csv(f"{LOGS}/ucits.csv", index=False)
        append(f"{LOGS}/fills.csv", fills); append(f"{LOGS}/trades.csv", trades); append(f"{LOGS}/orders_log.csv", olog)
        eq = pd.concat([eq, pd.DataFrame([dict(date=d.date(), equity=round(equity, 2))])], ignore_index=True)
        eq.to_csv("equity.csv", index=False)
        print(f"{d.date()}: P&L {day_pnl:+,.0f} (trading {pnl:+,.0f}, interest {interest:+,.0f}, costs {-costs:,.0f}) → "
              f"equity {equity:,.0f} · {len(fills)} fills · {len(pos)} stock positions · futures {dict(zip(fut.contract, fut.qty))}")

def summary():
    eq = load("equity.csv", ["date", "equity"]); tr = load(f"{LOGS}/trades.csv", ["system", "ret"])
    ol = load(f"{LOGS}/orders_log.csv", ["system", "filled"])
    e = eq.equity.astype(float)
    lines = [f"Paper account since {eq.date.iloc[0]}: {e.iloc[0]:,.0f} → {e.iloc[-1]:,.0f} ({e.iloc[-1] / e.iloc[0] - 1:+.2%}), "
             f"worst drop {(e / e.cummax() - 1).min():.2%}"]
    for s in ["A", "C", "AI"]:
        t = tr[tr.system == s].ret.astype(float); f = ol[ol.system == s].filled.astype(str) == "True"
        if len(f):
            lines.append(f"  {s}: {len(f)} limit orders, fill rate {f.mean():.0%} (backtest ≈ 38%) · {len(t)} closed trades"
                         + (f", average {t.mean():+.2%}, win rate {(t > 0).mean():.0%}" if len(t) else ""))
    return "\n".join(lines)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--start", type=float); ap.add_argument("--no-orders", action="store_true")
    a = ap.parse_args()
    if a.start:
        if os.path.exists("equity.csv"):
            sys.exit("equity.csv already exists — delete positions.csv, futures.csv, equity.csv and logs/ to restart")
        d = PD.last_closed_session()
        pd.DataFrame([dict(date=d.date(), equity=a.start)]).to_csv("equity.csv", index=False)
        pd.DataFrame(columns=POS_COLS).to_csv("positions.csv", index=False)
        pd.DataFrame(columns=["contract", "qty"]).to_csv("futures.csv", index=False)
        print(f"paper account opened on {d.date()} with {a.start:,.0f}")
    else:
        settle()
    print(summary())
    if not a.no_orders:
        subprocess.run([sys.executable, "paper_daily.py"], check=True)
