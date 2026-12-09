"""Capitulation research, step 1 (MEASUREMENT only: no trading rule is adopted here, nothing counted as a trial).

  PYTHONPATH=. python -m capitulation.study us      # US market + 11 US sectors + US stocks (Tiingo, delisted included)
  PYTHONPATH=. python -m capitulation.study world   # ~30 country stock indexes (Yahoo; GitHub Actions)
Writes out/cap_*.csv (results only, never prices). Report: capitulation/REPORT.md.

Definitions (fixed before looking at any result):
  * capitulation day for an index = its close ≥ 30% below its running high (history from the first available day);
  * episode = a run of capitulation days; runs less than 126 trading days apart are merged; entry day = first day;
  * forward returns from the close of day t to t + h (21, 63, 126, 252 trading days);
  * stocks: liquid = unadjusted close > $5 and 20-day average $ volume > $10M (System A's universe); a stock that
    stops trading keeps its last price (Tiingo keeps bankrupt names' OTC history, so failures show as losses);
  * daily stock returns outside −90%…+300% are treated as bad data (NaN).
Statistics are clustered by EPISODE (each episode counts once) because days inside one episode are not independent.
"""
import os, sys, time
import numpy as np, pandas as pd

T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
os.makedirs("out", exist_ok=True)
H = [21, 63, 126, 252]
DD_CAP = -0.30


# ------------------------------------------------------------------------------------------------ building blocks
def drawdown(level):
    return level / level.cummax() - 1


def episodes(level, thr=DD_CAP, merge=126):
    """List of (start, end, bottom) for runs of days with drawdown ≤ thr (runs < merge days apart merged)."""
    dd = drawdown(level); on = (dd <= thr).values; idx = level.index
    runs, i, n = [], 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            runs.append([i, j]); i = j + 1
        else:
            i += 1
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < merge:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        seg = level.iloc[a:b + 1]
        out.append((idx[a], idx[b], seg.idxmin()))
    return out


def fwd(level, h):
    return level.shift(-h) / level - 1


def ep_mean(df, col, ep_col="episode"):
    """Mean of per-episode means (each episode counts once) and number of episodes."""
    g = df.groupby(ep_col)[col].mean().dropna()
    return g.mean(), len(g), (g > 0).mean() if len(g) else np.nan


def signals(level, breadth=None):
    """Exhaustion signals on an index (all known at the day's close)."""
    r = level.pct_change(); vol = r.rolling(20).std() * np.sqrt(252) * 100
    S = pd.DataFrame(index=level.index)
    S["vol_turn"] = (vol.rolling(20).max() > 40) & (vol < 0.75 * vol.rolling(20).max())
    S["no_new_low_15d"] = level.rolling(15).min() > level.rolling(60).min()
    S["above_10d_avg"] = level > level.rolling(10).mean()
    S["up_5pct_from_low"] = level > 1.05 * level.rolling(20).min()
    if breadth is not None:
        S["breadth_washout"] = breadth < 0.10
        S["breadth_thrust"] = (breadth.rolling(10).min() < 0.10) & (breadth > 0.30)
    return S.fillna(False)


# ------------------------------------------------------------------------------------------------ TEST 1 + 2 + 5 + 6 (index level)
def index_tests(levels, breadths, tag):
    ep_rows, sig_rows, ladder_rows, trend_rows = [], [], [], []
    for name, lv in levels.items():
        lv = lv.dropna()
        if len(lv) < 600:
            continue
        eps = episodes(lv)
        F = {h: fwd(lv, h) for h in H}
        S = signals(lv, breadths.get(name))
        dd = drawdown(lv)
        cap_days = []
        for k, (a, b, bot) in enumerate(eps):
            eid = f"{name} {a.year}"
            i0 = lv.index.get_loc(a)
            after = lv.iloc[i0:]
            low_after = after.iloc[:504].min() / lv.loc[a] - 1
            rec = after[after >= lv.loc[a]]
            ep_rows.append(dict(index=name, episode=eid, start=a.date(), bottom=bot.date(), end=b.date(),
                                max_drawdown=dd.loc[a:b].min(), drawdown_at_start=dd.loc[a],
                                further_fall_after_start=low_after, days_start_to_bottom=lv.index.get_loc(bot) - i0,
                                **{f"ret_{h}d_from_start": F[h].loc[a] for h in H},
                                **{f"ret_{h}d_from_bottom": F[h].loc[bot] for h in H}))
            days = lv.loc[a:b].index
            d = pd.DataFrame({f"r{h}": F[h].reindex(days) for h in H}, index=days)
            d["episode"] = eid
            for s in S.columns:
                d[s] = S[s].reindex(days).values
            d["dd"] = dd.reindex(days).values
            cap_days.append(d)
            # TEST 5: entry methods, judged 252 and 504 days after the episode start
            for horizon in (252, 504):
                j_end = min(i0 + horizon, len(lv) - 1)
                path = lv.iloc[i0:j_end + 1]
                def run(buys):          # buys: list of (day index into path, fraction of capital)
                    units = np.zeros(len(path)); cash = 1.0
                    for di, frac in buys:
                        units[di:] += frac / path.iloc[di]; cash -= frac
                    val = units * path.values + cash
                    peak = np.maximum.accumulate(np.where(val > 0, val, np.nan))
                    return val[-1] - 1, np.nanmin(val / peak - 1), 1 - cash
                lump = run([(0, 1.0)])
                levels_ = [(-0.30, 0), (-0.40, None), (-0.50, None), (-0.60, None)]
                ddp = drawdown(lv).iloc[i0:j_end + 1].values
                lb = []
                for thr, _ in levels_:
                    hit = np.flatnonzero(ddp <= thr)
                    if len(hit):
                        lb.append((hit[0], 0.25))
                price_ladder = run(lb)
                time_ladder = run([(min(t, len(path) - 1), 0.25) for t in (0, 21, 42, 63)])
                sig_any = S[[c for c in ("vol_turn", "breadth_thrust") if c in S]].iloc[i0:j_end + 1].any(axis=1).values
                hit = np.flatnonzero(sig_any)
                sig_entry = run([(hit[0], 1.0)]) if len(hit) else (0.0, 0.0, 0.0)
                for m, (ret, mdd, inv) in (("lump at -30%", lump), ("price ladder -30/-40/-50/-60%", price_ladder),
                                           ("time ladder 4 x 21 days", time_ladder), ("first exhaustion signal", sig_entry)):
                    ladder_rows.append(dict(index=name, episode=eid, horizon_days=horizon, method=m, return_on_capital=ret,
                                            worst_drop=mdd, share_invested=inv))
            # TEST 6: trend signals during the episode and the following year
            seg = lv.iloc[max(0, i0 - 260):min(len(lv), lv.index.get_loc(b) + 253)]
            rr = seg.pct_change()
            for lbk, nm in ((252, "12-month trend"), (63, "3-month trend"), (21, "1-month trend")):
                sgn = np.sign(seg / seg.shift(lbk) - 1).shift(1)
                strat = (sgn * rr).loc[a:]
                trend_rows.append(dict(index=name, episode=eid, signal=nm, total_return=(1 + strat.fillna(0)).prod() - 1,
                                       share_long=(sgn.loc[a:] > 0).mean()))
            bh = rr.loc[a:]
            trend_rows.append(dict(index=name, episode=eid, signal="buy and hold", total_return=(1 + bh.fillna(0)).prod() - 1, share_long=1.0))
        if cap_days:
            D = pd.concat(cap_days); D["index"] = name
            sig_rows.append(D)
    E = pd.DataFrame(ep_rows); L = pd.DataFrame(ladder_rows); TR = pd.DataFrame(trend_rows)
    D = pd.concat(sig_rows) if sig_rows else pd.DataFrame()
    # signal table: per-episode mean forward return on signal days vs all capitulation days
    rows = []
    for s in ["all capitulation days"] + [c for c in ("breadth_washout", "breadth_thrust", "vol_turn", "no_new_low_15d", "above_10d_avg", "up_5pct_from_low") if c in D]:
        sub = D if s == "all capitulation days" else D[D[s]]
        row = dict(signal=s, days=len(sub))
        for h in H:
            m, n, pos = ep_mean(sub.dropna(subset=[f"r{h}"]), f"r{h}")
            row[f"r{h}_episode_mean"] = m; row[f"pos{h}_share_of_episodes"] = pos
        row["episodes"] = sub.episode.nunique()
        rows.append(row)
    # first signal in each episode: how early/late vs the bottom
    first = []
    for eid, g in D.groupby("episode"):
        bot = E.set_index("episode").loc[eid, "bottom"]
        for s in [c for c in ("breadth_thrust", "vol_turn", "breadth_washout") if c in g]:
            on = g.index[g[s].values]
            if len(on):
                first.append(dict(episode=eid, signal=s, first_signal=on[0].date(),
                                  trading_days_vs_bottom=int(np.busday_count(pd.Timestamp(bot).date(), on[0].date())),
                                  ret_252d=g.loc[on[0], "r252"]))
    SG = pd.DataFrame(rows); FS = pd.DataFrame(first)
    E.to_csv(f"out/cap_{tag}_episodes.csv", index=False); SG.to_csv(f"out/cap_{tag}_signals.csv", index=False)
    FS.to_csv(f"out/cap_{tag}_first_signal.csv", index=False); L.to_csv(f"out/cap_{tag}_entry_methods.csv", index=False)
    TR.to_csv(f"out/cap_{tag}_trend.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    print(f"\n==== TEST 1 ({tag}): {len(E)} capitulation episodes in {E['index'].nunique()} indexes")
    print(E[["episode", "start", "bottom", "max_drawdown", "further_fall_after_start", "days_start_to_bottom",
             "ret_63d_from_start", "ret_252d_from_start", "ret_252d_from_bottom"]].round(3).to_string(index=False))
    print("\nAverages (each episode once):", E[["further_fall_after_start", "days_start_to_bottom", "ret_21d_from_start", "ret_63d_from_start",
          "ret_126d_from_start", "ret_252d_from_start"]].mean().round(3).to_dict())
    print(f"share of episodes up 252 days after the start: {(E.ret_252d_from_start > 0).mean():.0%}")
    print(f"\n==== TEST 2 ({tag}): exhaustion signals (forward index return, mean of episode means)")
    print(SG.round(3).to_string(index=False))
    if len(FS):
        print(FS.groupby("signal").agg(episodes=("episode", "count"), median_days_vs_bottom=("trading_days_vs_bottom", "median"),
                                      mean_ret_252d=("ret_252d", "mean")).round(3).to_string())
    print(f"\n==== TEST 5 ({tag}): entry methods (mean over episodes)")
    print(L.groupby(["horizon_days", "method"])[["return_on_capital", "worst_drop", "share_invested"]].mean().round(3).to_string())
    print(f"\n==== TEST 6 ({tag}): trend signals from the episode start to one year after its end (mean over episodes)")
    print(TR.groupby("signal").agg(mean_total=("total_return", "mean"), median_total=("total_return", "median"),
                                    share_long=("share_long", "mean")).round(3).to_string())
    return E, SG, L, TR


# ------------------------------------------------------------------------------------------------ US stocks (TESTS 3, 4)
def load_us():
    p = os.environ.get("WIDE", "data_cache/cap_wide.pkl")
    if os.path.exists(p):
        return pd.read_pickle(p)
    import glob
    A, R, V = {}, {}, {}
    for f in sorted(glob.glob("data_cache/tiingo/part_*.pkl")):
        for k, d in pd.read_pickle(f).items():
            A[k] = d.adj; R[k] = d.raw; V[k] = d.dv
    out = (pd.DataFrame(A).astype("float32"), pd.DataFrame(R).astype("float32"), pd.DataFrame(V).astype("float32"))
    pd.to_pickle(out, p)
    return out


def rsi2(c):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def stage_us():
    adj, raw, dv = load_us()
    adj = adj.sort_index(); raw = raw.reindex(adj.index); dv = dv.reindex(adj.index)
    log(f"US stocks: {adj.shape[1]:,} tickers, {adj.index[0].date()} → {adj.index[-1].date()}")
    r = adj.pct_change(fill_method=None)
    r = r.where((r > -0.9) & (r < 3.0))
    liquid = (raw > 5) & (dv > 10e6)
    ffill = adj.ffill()                                      # delisted: keep the last price
    spy = pd.read_pickle("data_cache/tiingo/spy.pkl").adj.reindex(adj.index).ffill()
    sect = pd.read_csv("data_cache/sectors.csv", keep_default_na=False).set_index("ticker").sector
    sect = sect[sect != ""]
    above50 = (adj > adj.rolling(50, min_periods=40).mean())
    levels, breadths = {"US market (SPY)": spy}, {}
    breadths["US market (SPY)"] = (above50 & liquid).sum(axis=1) / liquid.sum(axis=1).replace(0, np.nan)
    for s in sorted(sect.unique()):
        cols = [t for t in sect.index[sect == s] if t in r.columns]
        rr = r[cols].where(liquid[cols].shift(1).fillna(False))
        n = rr.notna().sum(axis=1)
        ew = rr.mean(axis=1).where(n >= 15).fillna(0)
        levels[f"US {s}"] = (1 + ew).cumprod().where(n.cumsum() > 0)
        lq = liquid[cols]
        breadths[f"US {s}"] = (above50[cols] & lq).sum(axis=1) / lq.sum(axis=1).replace(0, np.nan)
    log(f"built {len(levels)} US indexes")
    E, SG, L, TR = index_tests(levels, breadths, "us")

    # capitulation days per stock: the market's OR the stock's own sector's
    cap_mkt = drawdown(spy) <= DD_CAP
    cap_sec = {s: drawdown(levels[f"US {s}"].dropna()).reindex(adj.index) <= DD_CAP for s in sect.unique()}
    ep_of = {}
    for name, lv in levels.items():
        for a, b, _ in episodes(lv.dropna()):
            ep_of.setdefault(name, []).append((a, b, f"{name} {a.year}"))
    def episode_id(name, day):
        for a, b, e in ep_of.get(name, []):
            if a <= day <= b:
                return e
        return None

    # ---------------- TEST 3: dip trades during capitulation — how long to hold?
    log("TEST 3: dip signals (RSI(2) < 15) in liquid stocks, entry at the next close, hold 5…120 days, 0.2% round trip")
    R2 = rsi2(adj)
    sma200 = adj.rolling(200, min_periods=150).mean()
    HOLD = [5, 10, 20, 60, 120]
    # forward returns capped at −100% / +300% (a few bad prints in 7,000 series otherwise dominate the means)
    FW = {h: (ffill.shift(-1 - h) / ffill.shift(-1) - 1).clip(-1, 3) - 0.002 for h in HOLD}
    sig = (R2 < 15) & liquid
    rows = []
    days = adj.index
    sec_of = sect.to_dict()
    for i in range(250, len(days) - 2, 2):                       # every 2nd day (keeps it fast; nearly the same sample)
        d = days[i]
        tick = sig.columns[sig.iloc[i].values]
        if not len(tick):
            continue
        m_on = bool(cap_mkt.iloc[i])
        for t in tick:
            s = sec_of.get(t)
            s_on = bool(cap_sec[s].iloc[i]) if s in cap_sec and pd.notna(cap_sec[s].iloc[i]) else False
            state = "market capitulation" if m_on else ("sector capitulation" if s_on else "normal")
            if state == "normal" and (i % 10):                   # thin out normal days (baseline only)
                continue
            ep = episode_id("US market (SPY)", d) if m_on else (episode_id(f"US {s}", d) if s_on else f"normal {d.year}")
            row = dict(day=d, ticker=t, state=state, episode=ep, above200=bool(adj.iat[i, adj.columns.get_loc(t)] > sma200.iat[i, adj.columns.get_loc(t)]))
            for h in HOLD:
                row[f"h{h}"] = FW[h].iat[i, adj.columns.get_loc(t)]
            rows.append(row)
    T3 = pd.DataFrame(rows)
    out3 = []
    for (st, ab), g in T3.groupby(["state", "above200"]):
        row = dict(state=st, stock_above_its_200d=ab, trades=len(g), episodes=g.episode.nunique())
        for h in HOLD:
            m, n, pos = ep_mean(g.dropna(subset=[f"h{h}"]), f"h{h}")
            row[f"hold_{h}d"] = m
        row["win_20d"] = (g.h20 > 0).mean()
        for h in (20, 60):
            row[f"median_{h}d"] = g[f"h{h}"].median()
        out3.append(row)
    O3 = pd.DataFrame(out3)
    O3.to_csv("out/cap_us_test3_holding.csv", index=False)
    print("\n==== TEST 3 (US): dip-buying during capitulation — average return by holding period (mean of episode means)")
    print(O3.round(4).to_string(index=False))

    # ---------------- TEST 4: which beaten-down stocks rebound? (month-ends during market or sector capitulation)
    log("TEST 4: beaten-down stocks at month-ends during capitulation")
    me = adj.index[adj.index.to_series().dt.month != adj.index.to_series().shift(-1).dt.month]
    hi252 = adj.rolling(252, min_periods=200).max()
    vol60 = r.rolling(60, min_periods=40).std() * np.sqrt(252)
    F4 = {h: (ffill.shift(-h) / ffill - 1).clip(-1, 3) for h in (63, 126, 252)}
    last_valid = adj.apply(lambda c: c.last_valid_index())
    last_raw = raw.ffill().iloc[-1]
    rows = []
    for d in me:
        i = adj.index.get_loc(d)
        if i < 260:
            continue
        m_on = bool(cap_mkt.loc[d])
        for t in adj.columns[liquid.loc[d].values]:
            s = sec_of.get(t)
            s_on = bool(cap_sec[s].loc[d]) if s in cap_sec and pd.notna(cap_sec[s].loc[d]) else False
            if not (m_on or s_on):
                continue
            ep = episode_id("US market (SPY)", d) if m_on else episode_id(f"US {s}", d)
            lvd = last_valid.get(t)
            rows.append(dict(day=d, ticker=t, episode=ep, state="market" if m_on else "sector",
                             dd52=adj.at[d, t] / hi252.at[d, t] - 1, vol60=vol60.at[d, t], dv=dv.at[d, t],
                             died_within_1y=bool(lvd is not None and lvd < d + pd.Timedelta(days=365) and last_raw[t] < 3),
                             **{f"f{h}": F4[h].at[d, t] for h in (63, 126, 252)}))
    T4 = pd.DataFrame(rows).dropna(subset=["dd52", "vol60"])
    T4["dd_q"] = T4.groupby("day").dd52.transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False)) + 1   # 1 = most beaten down
    T4["vol_half"] = T4.groupby("day").vol60.transform(lambda x: np.where(x <= x.median(), "calmer half", "wilder half"))
    T4["size_half"] = T4.groupby("day").dv.transform(lambda x: np.where(x >= x.median(), "bigger half", "smaller half"))
    out4 = []
    for keys, g in list(T4.groupby("dd_q")) + list(T4[T4.dd_q == 1].groupby(["vol_half"])) + list(T4[T4.dd_q == 1].groupby(["size_half"])):
        lab = f"drawdown quintile {keys} (1 = most beaten down)" if isinstance(keys, (int, np.integer)) else f"most beaten down & {keys[0]}"
        row = dict(group=lab, stock_months=len(g), episodes=g.episode.nunique(), avg_drawdown=g.dd52.mean(),
                   died_within_1y=g.died_within_1y.mean())
        for h in (63, 126, 252):
            m, n, pos = ep_mean(g.dropna(subset=[f"f{h}"]), f"f{h}")
            row[f"ret_{h}d"] = m
        row["median_252d"] = g.f252.median(); row["share_lost_half_252d"] = (g.f252 < -0.5).mean()
        out4.append(row)
    O4 = pd.DataFrame(out4)
    O4.to_csv("out/cap_us_test4_beaten_down.csv", index=False)
    print("\n==== TEST 4 (US): which stocks rebound after capitulation (mean of episode means; failures included)")
    print(O4.round(4).to_string(index=False))
    log("done")


# ------------------------------------------------------------------------------------------------ world (Yahoo)
WORLD = {"S&P 500": "^GSPC", "Nasdaq": "^IXIC", "Russell 2000": "^RUT", "Canada": "^GSPTSE", "Brazil": "^BVSP",
         "Mexico": "^MXX", "Argentina": "^MERV", "UK": "^FTSE", "Germany": "^GDAXI", "France": "^FCHI",
         "Netherlands": "^AEX", "Spain": "^IBEX", "Italy": "FTSEMIB.MI", "Switzerland": "^SSMI", "Sweden": "^OMX",
         "Euro Stoxx 50": "^STOXX50E", "Japan": "^N225", "Hong Kong": "^HSI", "China": "000001.SS", "Korea": "^KS11",
         "Taiwan": "^TWII", "Australia": "^AXJO", "New Zealand": "^NZ50", "India": "^BSESN", "Indonesia": "^JKSE",
         "Malaysia": "^KLSE", "Singapore": "^STI", "Thailand": "^SET.BK", "Israel": "^TA125.TA", "Turkey": "XU100.IS"}


def stage_world():
    import yfinance as yf, io, contextlib
    levels = {}
    for name, t in WORLD.items():
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            d = yf.download(t, start="1970-01-01", auto_adjust=True, progress=False)
        if not len(d):
            log(f"  {name}: no data"); continue
        c = d["Close"]
        c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
        c.index = pd.to_datetime(c.index).tz_localize(None)
        c = c[c > 0].dropna()
        # bad prints: a one-day move > 25% that reverses the next day is removed
        rr = np.log(c).diff(); bad = (rr.abs() > np.log(1.25)) & ((rr + rr.shift(-1)).abs() < np.log(1.05))
        levels[name] = c[~bad]
        log(f"  {name}: {c.index[0].date()} → {c.index[-1].date()}")
    index_tests(levels, {}, "world")


if __name__ == "__main__":
    {"us": stage_us, "world": stage_world}[sys.argv[1]]()
