"""Reliability filter for the discovery panel (TRIALS.md row 107). Rules fixed before any data was loaded.

Every series passes the same checks; nothing is silently changed — every removed or filled value is counted in
out/regimes_data_cleaning.csv. Removed values become NaN (never invented).

R1 Impossible values: prices ≤ 0; volatility indexes outside 5…200; rates outside −5…60 (%); breadth outside 0…1.
R2 Bad prints (spike and revert): a daily move > 10% (prices) that reverses ≥ 80% the next day AND is either not
   confirmed by a second source (when one exists) or, with no second source, is > 8 robust standard deviations
   (median absolute deviation of that series' past 2 years). AMENDMENT 2026-12-09 (phase 1, after the first quality
   report and before any discovery result): the first version removed real crash days (12 Mar 2020, 20 Oct 1987 —
   a −10% day followed by a big rebound looks like a bad print). A move is now CONFIRMED (kept) when ≥ 3 other price
   series moved ≥ half as much in the same direction that day: real events hit many series, bad prints are lonely.
   Also kept when a series of the SAME market moved ≥ half as much the same way (index, currency, its country ETF):
   e.g. the Turkish lira crisis of 13 Aug 2018 hit one market only.
   Market-wide stock aggregates (stocks:*, breadth, dispersion) skip R2 (they are built from cleaned stocks). For level series (rates, spreads): a daily change
   > 8 robust SDs that reverts ≥ 80% next day. Uses the next day only to identify an error in HISTORY; live, the
   same day is checked against the second source instead.
   AMENDMENT E (2026-12-09, after the global quality report, before any discovery result): volatility indexes (VIX,
   VIX3M, VVIX, SKEW, MOVE, local VIX), interest rates and credit spreads skip R2 — they jump and fall back by nature
   (v1 removed 45 real VIX days). R1 bounds widened: rates −10…1000% (Turkey > 60% in the 1990s/2001), volatility
   indexes 1…500; oil may be negative (−$37, 20 Apr 2020).
R3 Cross-source check: where two sources measure the same thing (S&P 500 index vs SPY vs the S&P fund; dollar index
   vs dollar ETF; gold ETF vs gold futures; oil FRED vs oil futures), a day on which a source's return differs from
   the median of the others by > 3 percentage points is removed from that source — only when ≥ 3 sources exist;
   with 2 sources the disagreement is flagged (counted) but nothing is removed, since we cannot tell which is wrong.
R4 Stale data: a price unchanged for ≥ 5 business days in a row → the repeated values after the first are removed
   (holidays excepted: a day the series has no row is not 'unchanged').
R5 Alignment: the common calendar is business days; gaps of ≤ 3 days are forward-filled (counted); longer gaps and values removed
   by R1–R4 stay NaN.
R6 Warm-up and coverage: a series is usable on a date only after 3 years of history and if ≤ 5% of the trailing
   year's business days are missing.
R7 Stock aggregates count only with enough stocks: ≥ 200 liquid US stocks, ≥ 30 per non-US market.
R8 Reliability grade per series: A = official / two sources agree on ≥ 99% of days; B = single clean source;
   C = known bias (non-US stock lists are today's survivors; fund mandate changes; monthly macro). Phase 2 is run
   with all grades AND with A+B only; a condition that needs grade-C inputs to exist is reported as such.
"""
import numpy as np, pandas as pd

CROSS = {   # same thing, different sources (columns of the panel)
    "S&P 500": ["asset:spy", "asset:vfinx", "world:US:index"],
    "Dollar": ["macro:DTWEXBGS", "asset:uup"],
    "Gold": ["asset:gld", "macro:GC=F"],
    "Oil": ["macro:DCOILWTICO", "macro:CL=F"],
}
GRADE_C_PREFIX = ("world:", "industry:fsvlx")      # non-US stock aggregates (survivors) and a fund whose mandate changed
LEVEL_BOUNDS = {"vol_index": (1, 500), "rate": (-10, 1000), "breadth": (0, 1)}   # amendment E: EM rates, VVIX
CAN_BE_NEGATIVE = ("DCOILWTICO", "CL=F")          # oil really traded at −$37 on 20 Apr 2020
NO_SPIKE_RULE = ("vol_index", "^VIX", "^VIX3M", "^VVIX", "^SKEW", "^MOVE", "rate", "DFF", "DGS", "10Y", "T10YIE", "BAML")


def robust_sd(x, window=504):
    med = x.rolling(window, min_periods=60).median()
    return 1.4826 * (x - med).abs().rolling(window, min_periods=60).median()


def impossible(s, name, kind):
    bad = pd.Series(False, index=s.index)
    if kind == "price" and not name.endswith(CAN_BE_NEGATIVE):
        bad |= s <= 0
    if "vol_index" in name or name.endswith(("VIX", "VIX3M", "VVIX", "^SKEW", "^MOVE")):
        lo, hi = LEVEL_BOUNDS["vol_index"]; bad |= (s < lo) | (s > hi)
    if "rate" in name or name.startswith("macro:DGS") or name == "macro:DFF":
        lo, hi = LEVEL_BOUNDS["rate"]; bad |= (s < lo) | (s > hi)
    if "breadth" in name or "advance_share" in name:
        lo, hi = LEVEL_BOUNDS["breadth"]; bad |= (s < lo) | (s > hi)
    return bad


def spikes(s, kind, confirmed=None):
    """Spike-and-revert days. confirmed: boolean Series, True where a second source shows the same move."""
    if kind == "price":
        x = np.log(s).diff(); big = x.abs() > np.log(1.10)
    else:
        x = s.diff(); big = pd.Series(True, index=s.index)
    rev = (np.sign(x) != np.sign(x.shift(-1))) & ((x + x.shift(-1)).abs() <= 0.2 * x.abs())
    z = x.abs() / robust_sd(x).replace(0, np.nan)
    cand = big & rev
    if confirmed is not None:
        return cand & ~confirmed.reindex(s.index).fillna(False).astype(bool)
    return cand & (z > 8)


def stale(s, run=5):
    same = s.diff() == 0
    grp = (~same).cumsum()
    return same & (same.groupby(grp).transform("sum") >= run - 1)


FLAGGED = {}


def market_confirmed(P, kinds, related=None):
    """confirm[t, c] = True if ≥ 3 OTHER price series — or ≥ 1 series of the SAME market (related[c]) — moved ≥ half of
    c's move in the same direction on day t (a currency counts if it moved the same way; local crises hit one market)."""
    cols = [c for c in P if kinds.get(c, "price") == "price"]
    R = np.log(P[cols]).diff()
    out = {}
    for c in cols:
        x = R[c]; big = x.abs() > np.log(1.10)
        if not big.any():
            out[c] = pd.Series(False, index=P.index); continue
        O = R.drop(columns=c).loc[big]
        same = (np.sign(O).eq(np.sign(x[big]), axis=0)) & (O.abs().ge(0.5 * x[big].abs(), axis=0))
        ok = same.sum(axis=1) >= 3
        rel = [r for r in (related or {}).get(c, []) if r in same]
        if rel:
            ok |= same[rel].any(axis=1)
        out[c] = ok.reindex(P.index).fillna(False)
    return out


def cross_source(P):
    """Returns {column: bool Series of days removed} and {column: share of days agreeing with the others}."""
    removed, agree = {}, {}
    for _, cols in CROSS.items():
        cols = [c for c in cols if c in P]
        if len(cols) < 2:
            continue
        R = P[cols].pct_change(fill_method=None)
        for c in cols:
            others = R.drop(columns=c).median(axis=1)
            n_src = R.notna().sum(axis=1)
            both = R[c].notna() & others.notna()
            diff = (R[c] - others).abs()
            removed[c] = both & (diff > 0.03) & (n_src >= 3)
            FLAGGED[c] = int((both & (diff > 0.03) & (n_src < 3)).sum())
            agree[c] = float((diff[both] <= 0.03).mean()) if both.any() else np.nan
    return removed, agree


def clean_panel(P, kinds, related=None):
    """P: raw panel (calendar index). kinds: {column: 'price' | 'level'}. Returns cleaned panel, usable mask, log."""
    P = P.copy().sort_index()
    rows = []; removed_mask = pd.DataFrame(False, index=P.index, columns=P.columns)
    xs_removed, xs_agree = cross_source(P)
    confirm = market_confirmed(P, kinds, related)
    for _, cols in CROSS.items():                     # a move seen by ≥ 2 sources is confirmed for each of them
        cols = [c for c in cols if c in P]
        if len(cols) >= 2:
            R = P[cols].pct_change(fill_method=None)
            for c in cols:
                o = R.drop(columns=c)
                confirm[c] = confirm.get(c, False) | (((o.sub(R[c], axis=0)).abs() <= 0.03).any(axis=1) & (R[c].abs() > 0.10))
    for c in P:
        s = P[c]; k = kinds.get(c, "price"); n0 = int(s.notna().sum())
        b1 = impossible(s, c, k).fillna(False).astype(bool); s = s.mask(b1)
        if (c.startswith("stocks:") or c.split(":")[-1] in ("breadth_50d", "breadth_200d", "new_high_minus_low", "dispersion", "n_stocks")
                or any(t in c for t in NO_SPIKE_RULE)):
            b2 = pd.Series(False, index=s.index)
        else:
            b2 = spikes(s.dropna(), k, confirm.get(c)).reindex(s.index).fillna(False).astype(bool)
        s = s.mask(b2)
        b3 = xs_removed.get(c, pd.Series(False, index=s.index)).reindex(s.index).fillna(False).astype(bool); s = s.mask(b3)
        b4 = stale(s.dropna()).reindex(s.index).fillna(False).astype(bool) if k == "price" else pd.Series(False, index=s.index)
        s = s.mask(b4)
        P[c] = s; removed_mask[c] = b1 | b2 | b3 | b4
        grade = "C" if c.startswith(GRADE_C_PREFIX) and not c.endswith((":index", ":fx_usd", ":vol_index")) else (
            "A" if xs_agree.get(c, 0) >= 0.99 or c.startswith("macro:DGS") else "B")
        if c.endswith(("long_rate", "short_rate")):
            grade = "C"                                                     # monthly
        rows.append(dict(series=c, values=n0, impossible=int(b1.sum()), spikes=int(b2.sum()), cross_source=int(b3.sum()), cross_source_flagged_only=FLAGGED.get(c, 0),
                         stale=int(b4.sum()), agree_with_other_sources=xs_agree.get(c), grade=grade))
    # R5 business-day calendar, fill gaps ≤ 3 days
    bd = pd.bdate_range(P.index.min(), P.index.max())
    P = P.reindex(P.index.union(bd)).loc[bd] if len(P) else P
    removed_mask = removed_mask.reindex(P.index).fillna(False).astype(bool)
    filled = P.isna() & P.ffill(limit=3).notna() & ~removed_mask         # removed values stay empty (never filled)
    P = P.ffill(limit=3).mask(removed_mask)
    for row in rows:
        row["filled_gaps"] = int(filled[row["series"]].sum())
    # R6 usable mask: ≥ 3 years since the first value and ≤ 5% missing over the trailing year
    first = P.apply(lambda x: x.first_valid_index())
    age_ok = pd.DataFrame({c: (P.index >= first[c] + pd.DateOffset(years=3)) if first[c] is not None else False for c in P},
                          index=P.index)
    cover = P.notna().rolling(261, min_periods=1).mean() >= 0.95
    usable = age_ok & cover & P.notna()
    # R7 stock aggregates need enough stocks
    for c in P:
        if c.startswith("stocks:") and "stocks:n_liquid" in P:
            usable[c] &= P["stocks:n_liquid"] >= 200
        elif c.startswith("world:") and c.split(":")[2] in ("breadth_50d", "breadth_200d", "new_high_minus_low", "dispersion"):
            nc = f"world:{c.split(':')[1]}:n_stocks"
            if nc in P:
                usable[c] &= P[nc] >= 30
    L = pd.DataFrame(rows)
    L["usable_days"] = [int(usable[c].sum()) for c in L.series]
    return P, usable, L
