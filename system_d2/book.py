"""System D v2 book (TRIALS.md row 84): monthly sector-neutral quintile book, dollar-neutral legs, SPY beta hedge,
volatility target, brief's costs, delisting rule. Daily simulation with drifting weights."""
import numpy as np, pandas as pd
from . import signals as S

LEG = 0.5                 # long leg +50%, short leg -50% (gross 100% before scaling)
TARGET_VOL, VOL_DAYS, K_CAP = 0.10, 126, 2.0
BORROW = 0.015            # shorts, per year
HEDGE_COST = 0.0001       # SPY, per side
FAIL_EXTRA = -0.30        # Shumway (1997) failure-delisting return for longs


def cost_rate(dv):
    """Brief's costs per side, by the stock's 20-day $volume on the trade day (unknown → small-stock cost)."""
    dv = np.nan_to_num(dv, nan=0.0)
    return np.where(dv >= 50e6, 0.0001 + 0.0003, np.where(dv >= 20e6, 0.0001 + 0.0007 + 0.0002, 0.0001 + 0.0025 + 0.0010))


def daily_returns(C):
    """Simple daily returns; 0 on a day whose price or the previous day's price is missing (gap returns skipped)."""
    A = C.values if hasattr(C, "values") else C
    with np.errstate(invalid="ignore", divide="ignore"):
        R = A[1:] / A[:-1] - 1
    R = np.where(np.isfinite(R), R, 0.0)
    return np.vstack([np.zeros((1, A.shape[1])), R])


def delisting(C, P, tail=5, lookback=60):
    """(last valid day per stock or -1 if it trades to the data end, failure flag) — row 84's rule."""
    A = C.values; T = A.shape[0]
    fin = np.isfinite(A)
    last = np.where(fin.any(0), T - 1 - np.argmax(fin[::-1], axis=0), -1)
    gone = (last >= 0) & (last < T - 1 - tail)
    Af = pd.DataFrame(A).ffill().values; Pv = P.values
    fail = np.zeros(A.shape[1], bool)
    for j in np.where(gone)[0]:
        d = last[j]; p0 = Af[max(0, d - lookback), j]
        r60 = A[d, j] / p0 - 1 if np.isfinite(p0) and p0 > 0 else np.nan
        fail[j] = (np.isfinite(Pv[d, j]) and Pv[d, j] < 3) or (np.isfinite(r60) and r60 < -0.5)
    return np.where(gone, last, -1), fail


def scores(C, DV, P, spy, groups, cfg=None, start_year=2004, log=print):
    """Composite percentile (and SPY betas) at each month-end from start_year. Returns list of dicts."""
    dates = C.index
    me = S.month_end_index(dates); me = me[me < len(dates) - 1]                 # need a next day to trade
    rm = S.period_returns(C, me).values
    mk = spy.ffill(limit=5).iloc[me].pct_change(fill_method=None).values
    we = S.week_end_index(dates)
    rw = S.period_returns(C, we).values
    wpos = np.searchsorted(we, me, side="right") - 1                            # latest week ending on/before t
    Rd = C.pct_change(fill_method=None).values; Rs = spy.pct_change(fill_method=None).values
    out = []
    for m, t in enumerate(me):
        if dates[t].year < start_year:
            continue
        uni = (P.values[t] > 5) & (DV.values[t] >= 20e6)
        rmo = S.resmom(rm, mk, m)
        st = -rm[m]
        lv = S.lowvol(rw, wpos[m])
        sig = [np.where(uni, x, np.nan) for x in (rmo, st, lv)]
        pct = S.composite(sig, groups)
        b = S.betas(Rd[max(1, t - 251):t + 1], Rs[max(1, t - 251):t + 1])
        out.append(dict(t=t, date=dates[t], pct=pct, beta=b, groups=groups, n=int(np.isfinite(pct).sum())))
    log(f"scores: {len(out)} month-ends, median {int(np.median([o['n'] for o in out])):,} ranked stocks")
    return out


def targets(sc, C, rng=None, seed=None):
    """Long/short weights (N,) and hedge for one month-end score dict. rng given → placebo: random scores, same
    universe and sector quintiles (the real pct's NaN pattern and groups are kept via sc['groups'])."""
    pct = sc["pct"]
    if rng is not None:
        ok = np.isfinite(pct)
        x = np.full(len(pct), np.nan); x[ok] = rng.random(ok.sum())
        pct = S.sector_pct(x, sc["groups"])
    e = sc["t"] + 1
    tradable = np.isfinite(C.values[e])
    L = np.where((pct >= 0.8) & tradable)[0]; Sh = np.where((pct <= 0.2) & tradable)[0]
    w = np.zeros(len(pct))
    if len(L) and len(Sh):
        w[L] = LEG / len(L); w[Sh] = -LEG / len(Sh)
    b = np.nan_to_num(sc["beta"], nan=1.0)
    return w, -float((w * b).sum())


def simulate(C, DV, R, Rspy, dl_last, dl_fail, books, k_sched=None):
    """Daily net returns. books: list of (exec_day, w_target, hedge_target). k_sched: multiplier per book (None → 1).
    Trades happen at the close of exec_day, after that day's return on the old weights."""
    T, N = R.shape
    w = np.zeros(N); h = 0.0
    first = books[0][0]
    ret = np.zeros(T); bk = {e: (i, wt, ht) for i, (e, wt, ht) in enumerate(books)}
    gone_on = {}
    for j in np.where(dl_last >= 0)[0]:
        gone_on.setdefault(dl_last[j], []).append(j)
    DVv = DV.values
    for d in range(first, T):
        pnl = 0.0
        if d > first:
            pnl = float(w @ R[d]) + h * Rspy[d] - BORROW / 252 * float(-w[w < 0].sum())
            for j in gone_on.get(d, ()):                       # delisted at today's close
                if w[j] > 0 and dl_fail[j]:
                    pnl += w[j] * (1 + R[d, j]) * FAIL_EXTRA
            w = w * (1 + R[d]); h = h * (1 + Rspy[d])
            for j in gone_on.get(d, ()):
                w[j] = 0.0                                     # becomes cash
            w = w / (1 + pnl); h = h / (1 + pnl)
        if d in bk:
            i, wt, ht = bk[d]
            k = 1.0 if k_sched is None else k_sched[i]
            wt = wt * k; ht = ht * k
            cost = float((np.abs(wt - w) * cost_rate(DVv[d])).sum()) + abs(ht - h) * HEDGE_COST
            pnl -= cost                                        # traded at the close, charged to today
            w, h = wt.copy(), ht
        ret[d] = pnl
    return pd.Series(ret[first:], index=C.index[first:])


def vol_schedule(books, unscaled):
    """k per book from the unscaled book's past 126 daily net returns (before the trade day)."""
    u = unscaled.values
    out = []
    for e, _, _ in books:
        # position of exec day e in the unscaled series; use returns strictly before it
        p = e - books[0][0]
        past = u[max(0, p - VOL_DAYS):p] if p > 0 else u[:0]
        if len(past) < VOL_DAYS:
            out.append(1.0)
        else:
            sd = past.std(ddof=1) * np.sqrt(252)
            out.append(float(min(K_CAP, TARGET_VOL / sd)) if sd > 0 else K_CAP)
    return out


def run_book(C, DV, P, spy, sc, R=None, Rspy=None, dl=None, rng=None):
    """Two passes: unscaled book → vol schedule → scaled book. Returns (scaled, unscaled, k list)."""
    R = daily_returns(C) if R is None else R
    Rspy = daily_returns(spy.to_frame()).ravel() if Rspy is None else Rspy
    dl_last, dl_fail = delisting(C, P) if dl is None else dl
    books = []
    for s in sc:
        w, h = targets(s, C, rng=rng)
        books.append((s["t"] + 1, w, h))
    un = simulate(C, DV, R, Rspy, dl_last, dl_fail, books)
    ks = vol_schedule(books, un)
    sc_ = simulate(C, DV, R, Rspy, dl_last, dl_fail, books, k_sched=ks)
    return sc_, un, ks
