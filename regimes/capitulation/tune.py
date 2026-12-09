"""Capitulation tuning harness (regimes project, step 2) — pre-registered as TRIALS.md row 106.

  PYTHONPATH=. WIDE=<wide.pkl> python -m regimes.capitulation.tune design    # grid + leave-one-crisis-out (≤ 2019 only)
  PYTHONPATH=. WIDE=<wide.pkl> python -m regimes.capitulation.tune holdout   # ONE run on 2020+ with regimes/capitulation/chosen.json

Question: if the market were in capitulation every day, what is the best way to trade it?
We only trade on capitulation days (stitched timeline) and tune the rules there.

Contexts: the US market (SPY) and 11 equal-weight US sector indexes built from liquid members (as capitulation/study.py).
A context is ON when its drawdown from the running high ≤ T and stays on until the drawdown is back above T/2.
A liquid stock (close > $5, 20-day $vol > $10M) is ELIGIBLE while the market is on, or while its own sector is on.

Account (non-compounding sleeve, capital = 1): signal at the close of day t-1 → buy at the close of day t;
position value moves with the stock's daily return; 0.15% cost per side (0.3% round trip); one position per stock;
slot weight = scale / slots; scale = 1/3 (starter) until the context's trigger has fired in this episode, then 1
(open starter positions are topped up to full size at that close). Daily returns outside −90%…+300% = bad data (0).

Grid (every combination counted as a trial):
  T        −25% / −30%
  trigger  none / breadth washout (< 15% of members above their 50-day average) / volatility turn (study.py)
  mode     dip (RSI(2) < 15, lowest first) / beaten (bottom 20% by 52-week drawdown among eligible, most beaten first) / both
  r200     require close > 200-day average / not
  size     all / bigger half by 20-day $vol (among eligible that day)
  calm     all / calmer half by 60-day volatility
  hold     20 / 60 / 120 days / until the context recovers (off; cap 250 days)
  slots    20 / 40
  stop     none / −30% from entry price

Target (fixed in advance): Sharpe of the stitched active days (a context on, or money invested), daily P&L minus
rf × money invested, × √252. Constraints: worst drop of the stitched equity ≥ −25%; ≥ 70% of crisis clusters (with ≥ 20
active days) profitable. Selection = plateau score (mean target of the combination and its one-step neighbours) among
combinations that pass the constraints. Honest estimate = leave-one-cluster-out: pick on 6 clusters, score on the 7th.
Holdout (2020-01-01 →) is locked: evaluated once, later, with the frozen choice.
"""
import os, sys, json, time, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool

T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
os.makedirs("out", exist_ok=True)

DESIGN_END = pd.Timestamp("2019-12-31")
HOLDOUT_START = pd.Timestamp("2020-01-01")
CLUSTERS = [("1998-99", "1998-01-01", "1999-12-31"), ("2000-03", "2000-01-01", "2003-12-31"),
            ("2004-06", "2004-01-01", "2006-12-31"), ("2007-09", "2007-01-01", "2009-12-31"),
            ("2010-13", "2010-01-01", "2013-12-31"), ("2014-16", "2014-01-01", "2016-12-31"),
            ("2017-19", "2017-01-01", "2019-12-31")]
COST = 0.0015
GRID = dict(T=[-0.25, -0.30], trigger=["none", "washout", "volturn"], mode=["dip", "beaten", "both"],
            r200=[True, False], size=["all", "big"], calm=["all", "calm"], hold=[20, 60, 120, "recover"],
            slots=[20, 40], stop=[0.0, -0.30])            # stop 0.0 = no stop
ORDERED = {"T", "hold", "slots"}          # one-step neighbours = adjacent values; other parameters: any other value
MAXDD, MINPROF = -0.25, 0.70
D = {}                                     # shared data (filled before forking)


# ------------------------------------------------------------------------------------------------ data
def rsi2(c):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build(end=None):
    adj, raw, dv = pd.read_pickle(os.environ.get("WIDE", "data_cache/cap_wide.pkl"))
    adj = adj.sort_index()
    if end is not None:
        adj = adj.loc[:end]                                           # tuning never sees a price after `end`
    raw = raw.reindex(adj.index); dv = dv.reindex(adj.index)
    log(f"stocks {adj.shape[1]:,}, {adj.index[0].date()} → {adj.index[-1].date()}")
    r = adj.pct_change(fill_method=None)
    r = r.where((r > -0.9) & (r < 3.0)).fillna(0.0).astype("float32")
    liquid = ((raw > 5) & (dv > 10e6))
    spy = pd.read_pickle("data_cache/tiingo/spy.pkl").adj.reindex(adj.index).ffill()
    sect = pd.read_csv("data_cache/sectors.csv", keep_default_na=False).set_index("ticker").sector
    sect = sect[(sect != "") & sect.index.isin(adj.columns)]
    secs = sorted(sect.unique())
    above50 = adj > adj.rolling(50, min_periods=40).mean()
    levels = {"market": spy}
    breadth = {"market": (above50 & liquid).sum(axis=1) / liquid.sum(axis=1).replace(0, np.nan)}
    for s in secs:
        cols = list(sect.index[sect == s])
        rr = adj[cols].pct_change(fill_method=None).where(liquid[cols].shift(1, fill_value=False))
        rr = rr.where((rr > -0.9) & (rr < 3.0))
        n = rr.notna().sum(axis=1)
        ew = rr.mean(axis=1).where(n >= 15).fillna(0)
        levels[s] = (1 + ew).cumprod().where(n.cumsum() > 0)
        lq = liquid[cols]
        breadth[s] = (above50[cols] & lq).sum(axis=1) / lq.sum(axis=1).replace(0, np.nan)
    ctxs = ["market"] + secs
    # context-level signals (known at each close)
    volturn = {}
    for c in ctxs:
        lv = levels[c]; rv = lv.pct_change().rolling(20).std() * np.sqrt(252) * 100
        volturn[c] = ((rv.rolling(20).max() > 40) & (rv < 0.75 * rv.rolling(20).max())).fillna(False).values
    washout = {c: (breadth[c] < 0.15).fillna(False).values for c in ctxs}
    dd = {c: (levels[c] / levels[c].cummax() - 1).values for c in ctxs}
    stock_sec = np.array([secs.index(sect[t]) + 1 if t in sect.index else -1 for t in adj.columns])
    stock_feats = dict(
        rsi=rsi2(adj).values.astype("float32"),
        above200=(adj > adj.rolling(200, min_periods=150).mean()).values,
        dd52=(adj / adj.rolling(252, min_periods=200).max() - 1).values.astype("float32"),
        vol60=r.rolling(60, min_periods=40).std().values.astype("float32"),
        dv=dv.values.astype("float32"), liquid=liquid.values)
    rf = pd.read_csv("history/daily.csv", parse_dates=["date"], index_col="date").rf.reindex(adj.index).ffill().fillna(0.05 / 252).values
    D.update(days=adj.index, tick=np.array(adj.columns), r=r.values, ctxs=ctxs, dd=dd, volturn=volturn, washout=washout,
             stock_sec=stock_sec, rf=rf, spy=spy.values, **stock_feats)
    log(f"contexts: {len(ctxs)} ({', '.join(ctxs)})")


def context_state(T):
    """on[c, t] with hysteresis; trig[kind][c, t] = trigger has fired in the current episode (latched)."""
    n = len(D["days"]); C = len(D["ctxs"])
    on = np.zeros((C, n), bool); trig = {k: np.zeros((C, n), bool) for k in ("washout", "volturn")}
    for ci, c in enumerate(D["ctxs"]):
        dd = D["dd"][c]; state = False; lat = {"washout": False, "volturn": False}
        for t in range(n):
            x = dd[t]
            if np.isnan(x):
                state = False
            elif not state and x <= T:
                state = True; lat = {"washout": False, "volturn": False}
            elif state and x > T / 2:
                state = False
            on[ci, t] = state
            if state:
                for k in lat:
                    lat[k] = lat[k] or bool(D[k][c][t])
                    trig[k][ci, t] = lat[k]
    trig["none"] = on.copy()
    return on, trig


def stock_context(on):
    """ctx[t, j] = context index that makes stock j eligible on day t (market first), −1 if none."""
    n = len(D["days"]); m = len(D["tick"])
    ctx = np.full((n, m), -1, np.int8)
    sec = D["stock_sec"]
    for ci in range(1, len(D["ctxs"])):
        cols = np.where(sec == ci)[0]
        ctx[np.ix_(on[ci], cols)] = ci
    ctx[on[0], :] = 0
    return ctx


def xrank(x, mask):
    """Percentile rank across stocks where mask is true (NaN elsewhere), per day."""
    return pd.DataFrame(np.where(mask, x, np.nan)).rank(axis=1, pct=True).values


# ------------------------------------------------------------------------------------------------ simulation
def candidates(T, mode, r200, size, calm, S):
    elig = S["elig"]
    m = elig.copy()
    if mode in ("dip", "both"):
        m &= D["rsi"] < 15
    if mode in ("beaten", "both"):
        m &= S["rk_dd"] <= 0.20
    if r200:
        m &= D["above200"]
    if size == "big":
        m &= S["rk_dv"] > 0.5
    if calm == "calm":
        m &= S["rk_vol"] <= 0.5
    score = D["rsi"] if mode == "dip" else D["dd52"]
    out = []
    for t in range(m.shape[0]):
        cols = np.nonzero(m[t])[0]
        if len(cols):
            cols = cols[np.argsort(score[t, cols], kind="stable")]
        out.append(cols)
    return out


def simulate(cand, S, trigger, hold, slots, stop, start=0, end=None):
    r = D["r"]; on = S["on"]; trig = S["trig"][trigger]; ctx = S["ctx"]
    n = len(D["days"]) if end is None else end
    pnl = np.zeros(n); inv = np.zeros(n)
    pos = {}                      # col -> [value, invested, ctx, days, price ratio since first entry, starter, pnl]
    trades = []
    maxh = 250 if hold == "recover" else hold
    for t in range(max(start, 1), n):
        rt = r[t]
        day = 0.0
        for j, p in pos.items():
            g = float(rt[j]); day += p[0] * g; p[6] += p[0] * g
            p[0] *= 1 + g; p[4] *= 1 + g; p[3] += 1
        # exits at today's close
        for j in list(pos):
            p = pos[j]
            if p[3] >= maxh or (hold == "recover" and not on[p[2], t]) or (stop < 0 and p[4] - 1 <= stop) or t == n - 1:
                day -= COST * p[0]; p[6] -= COST * p[0]
                trades.append((t, p[6] / p[1], p[2]))
                del pos[j]
        # top-ups: trigger fired (known at yesterday's close) → starter positions to full size
        if trigger != "none":
            for j, p in pos.items():
                if p[5] and trig[p[2], t - 1]:
                    add = (1 - 1 / 3) / slots
                    p[0] += add; p[1] += add; p[5] = False
                    day -= COST * add; p[6] -= COST * add
        # entries: signals at yesterday's close, bought at today's close
        if t < n - 1:
            free = slots - len(pos)
            if free > 0:
                for j in cand[t - 1]:
                    if free == 0:
                        break
                    if j in pos:
                        continue
                    c = int(ctx[t - 1, j])
                    if c < 0:
                        continue
                    full = bool(trig[c, t - 1])
                    w = (1.0 if full else 1 / 3) / slots
                    pos[j] = [w, w, c, 0, 1.0, not full, -COST * w]
                    day -= COST * w; free -= 1
        pnl[t] = day
        inv[t] = sum(p[0] for p in pos.values())
    return pnl, inv, trades


def metrics(pnl, inv, active, days_mask):
    a = active & days_mask
    if a.sum() < 20:
        return dict(days=int(a.sum()), sharpe=np.nan, total=0.0, maxdd=0.0)
    x = pnl[a] - D["rf"][a] * np.r_[0, inv[:-1]][a]
    eq = 1 + np.cumsum(x)
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return dict(days=int(a.sum()), sharpe=float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else np.nan,
                total=float(x.sum()), maxdd=float((eq / peak - 1).min()))


# ------------------------------------------------------------------------------------------------ design stage
STATE = {}

def run_set(args):
    T, mode, r200, size, calm = args
    S = STATE[T]
    cand = candidates(T, mode, r200, size, calm, S)
    rows = []
    for trigger, hold, slots, stop in itertools.product(GRID["trigger"], GRID["hold"], GRID["slots"], GRID["stop"]):
        pnl, inv, tr = simulate(cand, S, trigger, hold, slots, stop)
        active = S["on"].any(axis=0) | (np.r_[0, inv[:-1]] > 0) | (inv > 0)
        rows.append(dict(T=T, trigger=trigger, mode=mode, r200=r200, size=size, calm=calm, hold=hold, slots=slots, stop=stop,
                         pnl=pnl.astype("float32"), inv=inv.astype("float32"), active=active,
                         trades=len(tr), avg_trade=float(np.mean([x[1] for x in tr])) if tr else np.nan,
                         win=float(np.mean([x[1] > 0 for x in tr])) if tr else np.nan))
    return rows


def prepare_states():
    for T in GRID["T"]:
        on, trig = context_state(T)
        ctx = stock_context(on)
        elig = (ctx >= 0) & D["liquid"]
        STATE[T] = dict(on=on, trig=trig, ctx=ctx, elig=elig,
                        rk_dd=xrank(D["dd52"], elig), rk_dv=xrank(D["dv"], elig), rk_vol=xrank(D["vol60"], elig))
        log(f"T={T:.0%}: market on {on[0].sum()} days, any context on {on.any(axis=0).sum()} days, "
            f"eligible stock-days {elig.sum():,}")


def key_of(row):
    return tuple(row[k] for k in GRID)


def score_table(rows, day_mask):
    """Target + constraints for every combination on the days in day_mask."""
    days = D["days"]
    cl_masks = [(name, (days >= a) & (days <= b)) for name, a, b in CLUSTERS]
    out = []
    for row in rows:
        m = metrics(row["pnl"], row["inv"], row["active"], day_mask)
        prof, used = 0, 0
        for name, cm in cl_masks:
            cmask = cm & day_mask
            a = row["active"] & cmask
            if a.sum() >= 20:
                used += 1; prof += row["pnl"][a].sum() > 0
        m["prof_share"] = prof / used if used else np.nan
        m["ok"] = bool(m["maxdd"] >= MAXDD and used and m["prof_share"] >= MINPROF and np.isfinite(m["sharpe"]))
        out.append(m)
    df = pd.DataFrame(out)
    for k in GRID:
        df[k] = [r[k] for r in rows]
    return df


def plateau(df):
    """Mean Sharpe of each combination and its one-step neighbours (NaN Sharpe counts as 0)."""
    idx = {tuple(r): i for i, r in enumerate(df[list(GRID)].itertuples(index=False, name=None))}
    sh = df.sharpe.fillna(0).values
    keys = list(GRID)
    pl = np.zeros(len(df))
    for kt, i in idx.items():
        vals = [sh[i]]
        for p, k in enumerate(keys):
            opts = GRID[k]; cur = opts.index(kt[p])
            nb = [cur - 1, cur + 1] if k in ORDERED else [q for q in range(len(opts)) if q != cur]
            for q in nb:
                if 0 <= q < len(opts):
                    kk = list(kt); kk[p] = opts[q]
                    vals.append(sh[idx[tuple(kk)]])
        pl[i] = np.mean(vals)
    return pl


def pick(df):
    d = df.copy(); d["plateau"] = plateau(d)
    ok = d[d.ok]
    if not len(ok):
        return None, d
    return ok.plateau.idxmax(), d


def stage_design():
    build(end=DESIGN_END)
    prepare_states()
    sets = list(itertools.product(GRID["T"], GRID["mode"], GRID["r200"], GRID["size"], GRID["calm"]))
    log(f"simulating {len(sets)} candidate sets × {len(GRID['trigger']) * len(GRID['hold']) * len(GRID['slots']) * len(GRID['stop'])} "
        f"= {len(sets) * 48} combinations on 4 cores")
    with Pool(4) as P:
        rows = [x for part in P.imap(run_set, sets) for x in part]
    log(f"done: {len(rows)} combinations")
    days = D["days"]; design = days <= DESIGN_END

    full = score_table(rows, design)
    best, full = pick(full)
    full["trades"] = [r["trades"] for r in rows]; full["avg_trade"] = [r["avg_trade"] for r in rows]; full["win"] = [r["win"] for r in rows]
    full.to_csv("out/regimes_cap_grid.csv", index=False)

    # leave-one-cluster-out
    loco, oof_pnl, oof_inv, oof_act = [], np.zeros(len(days)), np.zeros(len(days)), np.zeros(len(days), bool)
    for name, a, b in CLUSTERS:
        cm = (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))
        tr_df = score_table(rows, design & ~cm)
        i, tr_df = pick(tr_df)
        if i is None:
            loco.append(dict(cluster=name, choice="none passes")); continue
        r = rows[i]
        te = metrics(r["pnl"], r["inv"], r["active"], cm)
        oof_pnl[cm] = r["pnl"][cm]; oof_inv[cm] = r["inv"][cm]; oof_act[cm] = r["active"][cm]
        loco.append(dict(cluster=name, choice=" ".join(f"{k}={r[k]}" for k in GRID), train_sharpe=tr_df.sharpe[i],
                         train_plateau=tr_df.plateau[i], test_days=te["days"], test_sharpe=te["sharpe"],
                         test_total=te["total"], test_maxdd=te["maxdd"]))
        log(f"LOCO {name}: picked {loco[-1]['choice']} → test Sharpe {te['sharpe']:.2f}, total {te['total']:+.1%}")
    L = pd.DataFrame(loco); L.to_csv("out/regimes_cap_loco.csv", index=False)
    oof = metrics(oof_pnl, oof_inv, oof_act, design)

    # references on the same stitched days
    def ref(cond):
        sel = full[cond]
        return sel.sharpe.median(), len(sel)
    spy_r = np.r_[0, np.diff(D["spy"]) / D["spy"][:-1]]
    anyon = STATE[-0.30]["on"].any(axis=0) & design
    spy_x = spy_r[anyon] - D["rf"][anyon]
    lines = []
    def P(s=""):
        print(s); lines.append(s)
    P("==== Capitulation tuning (row 106) — DESIGN period ≤ 2019 only; holdout 2020+ untouched")
    P(f"combinations: {len(full)}; passing constraints (worst drop ≥ {MAXDD:.0%}, ≥ {MINPROF:.0%} clusters profitable): {int(full.ok.sum())}")
    P(f"Sharpe across all combinations: median {full.sharpe.median():.2f}, 90th pct {full.sharpe.quantile(.9):.2f}, max {full.sharpe.max():.2f}")
    if best is not None:
        b = full.loc[best]
        P(f"chosen (plateau): " + " ".join(f"{k}={b[k]}" for k in GRID))
        P(f"   in-sample Sharpe {b.sharpe:.2f}, plateau {b.plateau:.2f}, total {b.total:+.1%}, worst drop {b.maxdd:.1%}, "
          f"clusters profitable {b.prof_share:.0%}, trades {b.trades}, avg trade {b.avg_trade:+.2%}, win {b.win:.0%}")
    P(f"OUT-OF-FOLD (leave-one-cluster-out, the honest number): Sharpe {oof['sharpe']:.2f}, total {oof['total']:+.1%}, "
      f"worst drop {oof['maxdd']:.1%}, days {oof['days']}")
    P(f"SPY on the same capitulation days (T −30%, any context on): Sharpe {spy_x.mean() / spy_x.std() * np.sqrt(252):.2f}")
    P("\n-- what each choice does (median Sharpe over all combinations with that value; passing share)")
    for k in GRID:
        g = full.groupby(full[k].astype(str)).agg(median_sharpe=("sharpe", "median"), best=("sharpe", "max"),
                                                   pass_share=("ok", "mean"), avg_trade=("avg_trade", "median"),
                                                   maxdd=("maxdd", "median"))
        P(f"{k}:\n{g.round(3).to_string()}")
    P("\n-- leave-one-cluster-out")
    P(L.round(3).to_string(index=False))
    P("\n-- top 15 by plateau (passing)")
    cols = list(GRID) + ["sharpe", "plateau", "total", "maxdd", "prof_share", "trades", "avg_trade"]
    P(full[full.ok].sort_values("plateau", ascending=False)[cols].head(15).round(3).to_string(index=False))

    # stress: chosen combination per cluster + random-entry control
    if best is not None:
        r = rows[best]
        P("\n-- chosen combination, per cluster")
        for name, a, bb in CLUSTERS:
            cm = (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(bb))
            m = metrics(r["pnl"], r["inv"], r["active"], cm)
            P(f"  {name}: active days {m['days']}, Sharpe {m['sharpe']:.2f}, total {m['total']:+.1%}, worst drop {m['maxdd']:.1%}")
        S = STATE[r["T"]]
        rng = np.random.default_rng(106)
        ctl = []
        for _ in range(20):
            base = candidates(r["T"], "beaten", False, "all", "all", dict(S, rk_dd=np.ones_like(S["rk_dd"]) * 0.0))
            cand = [rng.permutation(c) for c in base]                 # random order among all eligible stocks
            pnl, inv, _ = simulate(cand, S, r["trigger"], r["hold"], r["slots"], r["stop"])
            act = S["on"].any(axis=0) | (inv > 0) | (np.r_[0, inv[:-1]] > 0)
            ctl.append(metrics(pnl, inv, act, design)["sharpe"])
        P(f"\nrandom-entry control (any eligible liquid stock, same trigger/hold/slots/stop; 20 draws): "
          f"Sharpe median {np.median(ctl):.2f}, 90th pct {np.quantile(ctl, .9):.2f}  vs chosen {full.loc[best].sharpe:.2f}")
        json.dump({k: (None if (isinstance(b[k], float) and np.isnan(b[k])) else (b[k].item() if hasattr(b[k], "item") else b[k]))
                   for k in GRID}, open("regimes/capitulation/chosen.json", "w"), indent=1)
    open("out/regimes_cap_summary.txt", "w").write("\n".join(lines) + "\n")
    log("written out/regimes_cap_grid.csv, out/regimes_cap_loco.csv, out/regimes_cap_summary.txt, regimes/capitulation/chosen.json")


def stage_holdout():
    cfg = json.load(open("regimes/capitulation/chosen.json"))
    log(f"HOLDOUT (one run) with {cfg}")
    build(end=None)
    T = cfg["T"]; GRID["T"] = [T]
    prepare_states()
    S = STATE[T]
    cand = candidates(T, cfg["mode"], cfg["r200"], cfg["size"], cfg["calm"], S)
    pnl, inv, tr = simulate(cand, S, cfg["trigger"], cfg["hold"], cfg["slots"], cfg["stop"])
    act = S["on"].any(axis=0) | (inv > 0) | (np.r_[0, inv[:-1]] > 0)
    days = D["days"]
    m = metrics(pnl, inv, act, days >= HOLDOUT_START)
    ht = [x for x in tr if days[x[0]] >= HOLDOUT_START]
    s = (f"HOLDOUT 2020+: active days {m['days']}, Sharpe {m['sharpe']:.2f}, total {m['total']:+.1%}, worst drop {m['maxdd']:.1%}, "
         f"trades {len(ht)}, avg trade {np.mean([x[1] for x in ht]):+.2%}")
    print(s); open("out/regimes_cap_holdout.txt", "w").write(s + "\n")


if __name__ == "__main__":
    {"design": stage_design, "holdout": stage_holdout}[sys.argv[1]]()
