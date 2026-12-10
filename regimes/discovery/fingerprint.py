"""Phase 2 of regimes discovery (TRIALS row 107): the DAILY FINGERPRINT of every market. Measurement only.

  python -m regimes.discovery.fingerprint [panel.pkl usable.pkl out.pkl]

Every value on day t uses data up to and including the close of day t (FRED already lagged a day, OECD two months in
phase 1), so the fingerprint never sees the future. Units:
  US      matrix = 38 Fidelity industry funds + 13 cross-assets; levels from SPY, VIX, rates, credit, dollar, oil, gold
          and the survivorship-free breadth of all US stocks
  GLOBAL  matrix = 34 iShares country ETFs + 10 global sector ETFs (all USD, all traded in New York → synchronous)
  <mkt>   one per market: matrix = its sector indexes + index + currency; levels from its own index, rates, breadth

Blocks (per unit, per window W = 20 / 60 / 120 days, exponential weights with half-life W/2 over the last W days):
  MATRIX     raw correlation → random-matrix cleaning (eigenvalues inside the Marchenko–Pastur noise band, q = N / T_eff,
             replaced by their average) and, separately, Ledoit–Wolf shrinkage toward the identity.
             avg_corr (raw, off-diagonal), eig1_share (λ1 / N), absorption (variance of the top ⌈N/5⌉ cleaned factors),
             n_signal (raw eigenvalues above the noise edge), entropy (normalised eigenvalue entropy, cleaned),
             rotation (1 − |cos| between today's first eigenvector and the one 20 days ago), mst (mean edge of the
             minimum spanning tree on d = √(2(1 − ρ)), cleaned), lw_shrink (Ledoit–Wolf intensity)
  LEVEL      trend (log price / 200-day average), returns 20/60/250 days, drawdown from the 250-day high, volatility
             20/60 days, downside volatility 60, volatility ratio 20/250, skew 60, currency 60-day change, long rate,
             curve, rate change 60, breadth 50/200, new highs − lows, dispersion, volatility index; US extras below
  BEHAVIOUR  lag-1 autocorrelation (60 days), Hurst exponent (250 days, aggregated-variance), variance ratio VR(5) 120
A unit's matrix needs ≥ 5 usable series on that day; a series counts only if R6 marks it usable and it has no gap in
the window. Output: dict unit → DataFrame (dates × features), plus out/regimes_fingerprint_*.
"""
import os, sys, math, time
import numpy as np, pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree

WINDOWS = (20, 60, 120)
US_ASSETS = ["asset:spy", "asset:iwm", "asset:qqq", "asset:vustx", "asset:vfitx", "asset:vfisx", "asset:vwesx",
             "asset:vwehx", "asset:gld", "asset:uup", "asset:dbc", "asset:efa", "asset:eem"]
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


# ---------------------------------------------------------------- matrix block
def _weights(n, w):
    x = 0.5 ** (np.arange(n)[::-1] / (w / 2))
    return x / x.sum()


def matrix_stats(R, W):
    """R: returns DataFrame (dates × series). Returns DataFrame of matrix summaries for window W."""
    full = R.index; R = R.dropna(how="all")   # unit closed that day: skipped, not a gap
    X = R.to_numpy(float); dates = R.index; n_d = len(dates)
    wts = _weights(W, W); t_eff = 1 / (wts ** 2).sum()
    out = np.full((n_d, 8), np.nan); v_hist = {}
    for i in range(W - 1, n_d):
        blk = X[i - W + 1:i + 1]
        ok = ~np.isnan(blk).any(0) & (np.nanstd(blk, 0) > 0)
        if ok.sum() < 5:
            continue
        cols = np.flatnonzero(ok); Y = blk[:, cols]; N = len(cols)
        mu = wts @ Y; Z = Y - mu
        cov = (Z * wts[:, None]).T @ Z
        sd = np.sqrt(np.diag(cov)); C = cov / np.outer(sd, sd); np.fill_diagonal(C, 1.0)
        ev, V = np.linalg.eigh(C); ev = ev[::-1]; V = V[:, ::-1]
        q = N / t_eff; edge = (1 + math.sqrt(q)) ** 2
        noise = ev <= edge
        evc = ev.copy()
        if noise.any():
            evc[noise] = ev[noise].mean()
        Cc = (V * evc) @ V.T; dd = np.sqrt(np.diag(Cc)); Cc = Cc / np.outer(dd, dd)
        k = math.ceil(N / 5)
        p = np.clip(evc, 1e-12, None) / evc.sum()
        # Ledoit–Wolf intensity toward identity on standardised returns
        S = Z / sd; S2 = S * np.sqrt(wts[:, None] * W)
        phi = ((S2[:, :, None] * S2[:, None, :] - C) ** 2).mean(0).sum() / W
        gamma = ((C - np.eye(N)) ** 2).sum()
        lw = float(np.clip(phi / gamma, 0, 1)) if gamma > 0 else 1.0
        D = np.sqrt(np.clip(2 * (1 - Cc), 0, None)); np.fill_diagonal(D, 0)
        mst = minimum_spanning_tree(D + 1e-12 * (D == 0) * (1 - np.eye(N))).sum() / (N - 1)
        v1 = V[:, 0] * np.sign(V[:, 0].sum() or 1)
        rot = np.nan
        prev = v_hist.get(i - 20)
        if prev is not None:
            common, a, b = np.intersect1d(cols, prev[0], return_indices=True)
            if len(common) >= 5:
                x, y = v1[a], prev[1][b]
                rot = 1 - abs(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
        v_hist[i] = (cols, v1); v_hist.pop(i - 21, None)
        out[i] = [C[np.triu_indices(N, 1)].mean(), ev[0] / N, evc[:k].sum() / evc.sum(), int((~noise).sum()),
                  -(p * np.log(p)).sum() / math.log(N), rot, mst, lw]
    return pd.DataFrame(out, index=dates, columns=[f"m{W}_{c}" for c in
                        ("avg_corr", "eig1_share", "absorption", "n_signal", "entropy", "rotation", "mst", "lw_shrink")]).reindex(full)


# ---------------------------------------------------------------- level + behaviour blocks
def hurst(r, n=250):
    """Aggregated-variance Hurst exponent over the past n days (scales 1, 2, 4, 8, 16)."""
    sc = np.array([1, 2, 4, 8, 16]); lk = np.log(sc)

    def h(x):
        if np.isnan(x).any():
            return np.nan
        s = [np.std(x[len(x) % k:].reshape(-1, k).sum(1)) for k in sc]
        return np.polyfit(lk, np.log(s), 1)[0] if min(s) > 0 else np.nan
    return r.rolling(n, min_periods=n).apply(h, raw=True)


def price_block(p, pre):
    full = p.index; p = p.where(p > 0).dropna(); r = np.log(p).diff(); f = {}   # closed days skipped
    f["trend"] = np.log(p / p.rolling(200, min_periods=150).mean())
    for n in (20, 60, 250):
        f[f"ret{n}"] = np.log(p / p.shift(n))
    f["drawdown"] = p / p.rolling(250, min_periods=150).max() - 1
    f["vol20"] = r.rolling(20, min_periods=15).std() * math.sqrt(252)
    f["vol60"] = r.rolling(60, min_periods=45).std() * math.sqrt(252)
    f["downvol60"] = r.clip(upper=0).pow(2).rolling(60, min_periods=45).mean().pow(0.5) * math.sqrt(252)
    f["vol_ratio"] = f["vol20"] / (r.rolling(250, min_periods=150).std() * math.sqrt(252))
    f["skew60"] = r.rolling(60, min_periods=45).skew()
    f["autocorr60"] = r.rolling(60, min_periods=45).corr(r.shift(1))
    f["hurst250"] = hurst(r)
    r5 = np.log(p / p.shift(5))
    f["vr5"] = r5.rolling(120, min_periods=90).var() / (5 * r.rolling(120, min_periods=90).var())
    return pd.DataFrame({f"{pre}{k}": v for k, v in f.items()}).reindex(full)


def returns(P, cols):
    L = P[cols].where(P[cols] > 0)
    L = L.dropna(how="all")          # days with no data for the whole unit (e.g. 11–14 Sep 2001) are skipped, not gaps
    return np.log(L).diff().reindex(P.index)


def chg(s, n):
    return s - s.shift(n)


def unit_us(P):
    R = returns(P, [c for c in P.columns if c.startswith("industry:")] + US_ASSETS)
    blocks = [matrix_stats(R, W) for W in WINDOWS]
    spy = P["asset:spy"].combine_first(P["asset:vfinx"]) if "asset:vfinx" in P else P["asset:spy"]
    lv = price_block(spy, "")
    m = lambda c: P[c] if c in P else pd.Series(np.nan, index=P.index)
    x = pd.DataFrame(index=P.index)
    x["vix"] = m("macro:^VIX"); x["vix_chg20"] = chg(x.vix, 20)
    x["vix_term"] = m("macro:^VIX") / m("macro:^VIX3M"); x["vvix"] = m("macro:^VVIX")
    x["credit_baa"] = m("macro:BAA10Y"); x["credit_chg60"] = chg(x.credit_baa, 60)
    x["curve_10_2"] = m("macro:DGS10") - m("macro:DGS2"); x["curve_10_3m"] = m("macro:DGS10") - m("macro:DGS3MO")
    x["long_rate"] = m("macro:DGS10"); x["rate_chg60"] = chg(x.long_rate, 60); x["fed_funds"] = m("macro:DFF")
    x["breakeven"] = m("macro:T10YIE")
    usd = m("macro:DTWEXBGS").combine_first(m("macro:DTWEXM"))
    x["dollar60"] = np.log(usd / usd.shift(60))
    oil = m("macro:DCOILWTICO").where(m("macro:DCOILWTICO") > 0)
    x["oil60"] = np.log(oil / oil.shift(60))
    gold = m("asset:gld").combine_first(m("macro:GC=F"))
    x["gold60"] = np.log(gold / gold.shift(60))
    rs, rb = np.log(spy).diff(), np.log(m("asset:vustx")).diff()
    x["stock_bond60"] = rs.rolling(60, min_periods=45).corr(rb)
    for c in ("breadth_50d", "breadth_200d", "new_high_minus_low", "dispersion", "advance_share"):
        x[c] = m(f"stocks:{c}")
    # breadth of the 38 industry funds (from the 1980s; amendment L): the stock breadth above starts only in 1998
    ind = P[[c for c in P.columns if c.startswith("industry:")]]
    have = ind.notna() & ind.rolling(200, min_periods=150).mean().notna()
    share = lambda b: (b & have).sum(1) / have.sum(1).where(have.sum(1) >= 10)
    x["ind_breadth_50d"] = share(ind > ind.rolling(50, min_periods=40).mean())
    x["ind_breadth_200d"] = share(ind > ind.rolling(200, min_periods=150).mean())
    x["ind_high_minus_low"] = share(ind >= ind.rolling(250, min_periods=150).max()) - share(ind <= ind.rolling(250, min_periods=150).min())
    x["ind_dispersion20"] = np.log(ind).diff().std(1).rolling(20, min_periods=15).mean()
    x["small_vs_large60"] = np.log(m("asset:iwm").combine_first(m("asset:naesx"))).diff(60) - np.log(spy).diff(60)
    x["hy_vs_treasury60"] = np.log(m("asset:vwehx")).diff(60) - np.log(m("asset:vfitx")).diff(60)
    return pd.concat(blocks + [lv, x], axis=1)


def unit_global(P):
    cols = [c for c in P.columns if c.startswith("country_etf:") or c.startswith("global_sector:")]
    R = returns(P, cols)
    blocks = [matrix_stats(R, W) for W in WINDOWS]
    x = pd.DataFrame(index=P.index)
    spy = np.log(P["asset:spy"])
    for c, nm in (("asset:efa", "developed_vs_us60"), ("asset:eem", "emerging_vs_us60")):
        if c in P:
            x[nm] = np.log(P[c]).diff(60) - spy.diff(60)
    ew = R.mean(1).fillna(0).cumsum()
    lv = price_block(np.exp(ew), "world_")
    x["country_dispersion20"] = R[[c for c in cols if c.startswith("country_etf:")]].std(1).rolling(20, min_periods=15).mean()
    return pd.concat(blocks + [lv, x], axis=1)


def unit_market(P, mk):
    pre = f"world:{mk}:"
    mc = [c for c in P.columns if c.startswith(pre)]
    sect = [c for c in mc if ":sector:" in c or ":industry:" in c]
    if f"{pre}index" not in P or P[f"{pre}index"].notna().sum() < 500:
        return None
    mat = sect + [f"{pre}index"] + ([f"{pre}fx_usd"] if f"{pre}fx_usd" in P else [])
    R = returns(P, mat)
    blocks = [matrix_stats(R, W) for W in WINDOWS] if len(sect) >= 4 else []
    lv = price_block(P[f"{pre}index"], "")
    x = pd.DataFrame(index=P.index)
    g = lambda k: P[pre + k] if pre + k in P else pd.Series(np.nan, index=P.index)
    fx = g("fx_usd").where(g("fx_usd") > 0)
    x["fx60"] = np.log(fx / fx.shift(60))
    x["long_rate"] = g("long_rate"); x["curve"] = g("long_rate") - g("short_rate"); x["rate_chg60"] = chg(g("long_rate"), 60)
    for k in ("breadth_50d", "breadth_200d", "new_high_minus_low", "dispersion"):
        x[k] = g(k)
    x["vol_index"] = g("vol_index")
    if "asset:spy" in P:
        x["vs_us60"] = np.log(P[f"{pre}index"]).diff(60) - np.log(P["asset:spy"]).diff(60)
    return pd.concat(blocks + [lv, x], axis=1)


def build(P, U):
    P = P.where(U.reindex_like(P).fillna(False).astype(bool)) if U is not None else P
    P = P.loc[:, P.notna().any()]
    units = {"US": unit_us(P)}; log("US done")
    units["GLOBAL"] = unit_global(P); log("GLOBAL done")
    for mk in sorted({c.split(":")[1] for c in P.columns if c.startswith("world:")}):
        u = unit_market(P, mk)
        if u is not None:
            key = "US_market" if mk == "US" else mk   # never overwrite the rich US unit (bug fixed in amendment J1)
            units[key] = u.dropna(how="all"); log(f"{key}: {u.shape[1]} features")
    return {k: v.dropna(how="all").astype("float32") for k, v in units.items()}


SANITY = {"2000-03-24": "dot-com top", "2001-09-21": "after 9/11", "2002-10-09": "2002 bottom",
          "2007-02-27": "calm before 2008", "2008-10-10": "Lehman crash", "2009-03-09": "2009 bottom",
          "2011-08-08": "US downgrade", "2015-08-24": "China devaluation", "2017-11-01": "low-volatility boom",
          "2018-12-24": "2018 selloff"}  # nothing after 2019: the 2020 → now period stays locked


def report(units):
    os.makedirs("out", exist_ok=True)
    cov = pd.DataFrame([dict(unit=k, features=v.shape[1], first=v.index.min().date(), last=v.index.max().date(),
                             median_feature_coverage_pct=round(100 * v.loc["2000":"2019"].notna().mean().median(), 1)) for k, v in units.items()])
    cov.to_csv("out/regimes_fingerprint_coverage.csv", index=False)
    keys = ["m60_avg_corr", "m60_absorption", "m60_n_signal", "m60_rotation", "m60_mst", "trend", "drawdown",
            "vol20", "vix", "credit_baa", "curve_10_2", "breadth_200d", "stock_bond60", "hurst250"]
    us = units["US"]
    rows = []
    for d, nm in SANITY.items():
        ix = us.index[us.index <= pd.Timestamp(d)]
        if len(ix):
            rows.append(dict(date=d, event=nm, **{k: round(float(us.at[ix[-1], k]), 3) for k in keys if k in us}))
    san = pd.DataFrame(rows); san.to_csv("out/regimes_fingerprint_sanity_us.csv", index=False)
    pct = us.loc[:"2019-12-31"].rank(pct=True)
    prow = [dict(date=d, event=nm, **{k: round(float(pct.at[pct.index[pct.index <= pd.Timestamp(d)][-1], k]), 2)
                                       for k in keys if k in pct}) for d, nm in SANITY.items()]
    with open("out/regimes_fingerprint.md", "w") as f:
        f.write("# Regimes phase 2 — daily fingerprint (TRIALS row 107)\n\nMeasurement only; past-only values; "
                "nothing after 2019 is shown (2020 → now stays locked).\n\n## Units\n\n")
        f.write(cov.to_markdown(index=False))
        f.write("\n\n## US sanity check: values on known days\n\n" + san.to_markdown(index=False))
        f.write("\n\n## Same days as percentiles of 1998–2019 (0 = lowest, 1 = highest)\n\n" +
                pd.DataFrame(prow).to_markdown(index=False) + "\n")
    print(cov.to_string(index=False)); print(san.to_string(index=False))


def main():
    a = sys.argv[1:]
    pin = a[0] if a else "data_cache/regimes/panel.pkl"
    uin = a[1] if len(a) > 1 else "data_cache/regimes/usable.pkl"
    pout = a[2] if len(a) > 2 else "data_cache/regimes/fingerprint.pkl"
    P = pd.read_pickle(pin); U = pd.read_pickle(uin) if os.path.exists(uin) else None
    log(f"panel {P.shape}")
    units = build(P, U)
    pd.to_pickle(units, pout); log(f"saved {pout}")
    report(units)


if __name__ == "__main__":
    main()
