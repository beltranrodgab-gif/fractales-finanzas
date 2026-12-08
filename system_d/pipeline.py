"""System D end to end on one price set (real data or a shuffled control).

features (5 techniques) → walk-forward model per horizon → EV after costs → walk-forward horizon choice
→ portfolio backtest with caps → trade log + daily P&L.
"""
import time
import numpy as np, pandas as pd
from .data import universe
from .hurst import rolling_hurst, classify
from .markov import discretize, markov_feature
from .leadlag import fit_leaders, leadlag_feature
from .correlation import corr_matrix, clusters, market_corr
from .patterns import pattern_vectors, PatternBook
from .ev import WinLossModel, round_trip_cost, expected_values
from .backtest import run_backtest
from .pca import residuals, residual_features, idio_share, market_mode_filter

PCA_FEATS = ["res1z", "res5z", "res20z", "s_score", "idio"]
BASE = ["hurst", "regime", "trend_sig", "revert_sig", "ret1z", "ret5z", "ret20z", "dist20z", "leadlag", "mkt_corr", "logvol", "logdv"]

def _shift(a, k=1):
    out = np.full_like(a, np.nan); out[k:] = a[:-k]; return out

def run(C, DV, cfg, log=print, label="real"):
    t0 = time.time()
    say = lambda m: log(f"[{label} {time.time() - t0:5.0f}s] {m}")
    dates = C.index; T, N = C.shape; years = dates.year.values
    H_LIST = cfg["model"]["horizons"]; costs = cfg["costs"]
    lc = np.log(C); R = lc.diff(); Rv = R.values; lcv = lc.values
    uni = universe(C, DV, cfg).values
    Hst = rolling_hurst(lc, cfg["hurst"]["window"], cfg["hurst"]["lag"]).values
    reg = classify(Hst, cfg["hurst"]["random_band"])
    vol20 = R.rolling(20, min_periods=15).std().values
    vol60 = R.rolling(cfg["markov"]["vol_window"], min_periods=40).std().values
    Z = Rv / _shift(vol60)                                                   # return ÷ PAST volatility
    S = discretize(Rv, _shift(vol60), cfg["markov"]["flat_band_sigma"])
    MK = markov_feature(S, years, cfg["markov"]["lookback_days"], H_LIST)
    say("hurst + markov done")

    LL = np.full((T, N), np.nan, np.float32); CLUS = {}; ll_cfg = cfg["leadlag"]
    for y in np.unique(years):
        rows = np.where(years == y)[0]; s = rows[0]
        if s < 300:
            continue
        lead, lag, cor = fit_leaders(Z[max(0, s - ll_cfg["lookback_days"]):s], DV.values[max(0, s - ll_cfg["lookback_days"]):s],
                                     ll_cfg["n_leaders"], ll_cfg["lags"], ll_cfg["min_abs_corr"])
        LL[rows] = leadlag_feature(Z, rows, lead, lag, cor)
        CLUS[y] = clusters(corr_matrix(Rv[max(0, s - cfg["correlation"]["window"]):s]), cfg["correlation"]["n_clusters"])
    MC = market_corr(R, cfg["correlation"]["mkt_corr_window"]).values
    PCA = cfg.get("pca", {}).get("enabled", False); PCAINFO = None
    if PCA:
        pc_ = cfg["pca"]
        E, PCAINFO = residuals(Rv, years, pc_["window"], pc_["min_obs"], pc_["max_factors"])
        RFE = residual_features(E); RFE["idio"] = idio_share(E, Rv)
        BLOCK, RHO = market_mode_filter(MC, pc_["mode_quantile"])
        LE = np.where(np.isfinite(E), E, 0.0).cumsum(0)                   # hedged "price" path (log)
        say(f"PCA done: factors per year {PCAINFO.factors.astype(int).to_dict()}; market-mode days blocked {BLOCK.mean():.0%}")
    say("lead-lag + correlation done")

    sq = lambda k: vol20 * np.sqrt(k)
    feats = {"hurst": Hst, "regime": reg.astype(float),
             "ret1z": Rv / vol20, "ret5z": lc.diff(5).values / sq(5), "ret20z": lc.diff(20).values / sq(20),
             "dist20z": (lc - lc.rolling(20).mean()).values / vol20, "leadlag": LL, "mkt_corr": MC,
             "logvol": np.log(vol20), "logdv": np.log(np.maximum(DV.values, 1.0))}
    feats["trend_sig"] = np.where(reg == 1, feats["ret20z"], 0.0)
    feats["revert_sig"] = np.where(reg == -1, -feats["ret5z"], 0.0)
    FEATS = BASE + (PCA_FEATS if PCA else [])
    if PCA:
        feats.update(RFE)
    T_MIN = 260
    mask = uni & (reg != 0) & np.isfinite(Hst) & np.isfinite(vol20) & np.isfinite(vol60) & (vol20 > 0)
    if PCA:
        mask &= np.isfinite(E)                                               # only stocks that can be hedged
    mask[:T_MIN] = False; mask[T - 2:] = False
    rt, ri = np.nonzero(mask)
    X0 = np.column_stack([feats[k][rt, ri] for k in FEATS]).astype(np.float32)
    del feats
    ryear = years[rt]; sigma = vol20[rt, ri]; dv = DV.values[rt, ri]
    cost_rt = round_trip_cost(dv, costs)
    if PCA:
        cost_rt = cost_rt + 2 * cfg["pca"]["hedge_cost"]
    lp_trade = LE if PCA else lcv                                            # trade P&L: hedged residual or raw price
    FWD = {}
    for h in H_LIST:
        tgt = rt + 1 + h
        f = np.full(len(rt), np.nan)
        ok = tgt < T
        f[ok] = np.expm1(lp_trade[tgt[ok], ri[ok]] - lp_trade[rt[ok] + 1, ri[ok]])
        FWD[h] = f
    NEU = cfg.get("neutral", {}); NEUTRAL = bool(NEU.get("enabled"))
    if NEUTRAL:                                   # TRIALS row 67: target = return minus the same day's candidate average
        for h in H_LIST:
            FWD[h] = FWD[h] - pd.Series(FWD[h]).groupby(rt).transform("mean").values
    say(f"{len(rt):,} candidate stock-days (liquid, not random by Hurst)")

    # repeating patterns: codebook refit each January on past patterns with complete outcomes
    pc = cfg["patterns"]; rng = np.random.default_rng(cfg["validation"]["seed"])
    PAT = {h: np.full(len(rt), np.nan, np.float32) for h in H_LIST}
    res_X, res_F, res_t = [], {h: [] for h in H_LIST}, []
    per_year = max(pc["fit_sample"] // 20, 1000)
    for y in np.unique(ryear):
        idx = np.where(ryear == y)[0]
        Xp = pattern_vectors(lcv, Rv, rt[idx], ri[idx], pc["length"])
        start = np.where(years == y)[0][0]
        if res_X:
            RX = np.vstack(res_X); Rt = np.concatenate(res_t)
            keep = Rt + 1 + max(H_LIST) < start
            if keep.sum() >= 5000:
                book = PatternBook(pc["n_clusters"], pc["min_cluster_rows"], cfg["validation"]["seed"]).fit(
                    RX[keep], {h: np.concatenate(res_F[h])[keep] for h in H_LIST})
                for h in H_LIST:
                    PAT[h][idx] = book.feature(Xp, h)
        take = rng.choice(len(idx), min(per_year, len(idx)), replace=False)
        res_X.append(Xp[take]); res_t.append(rt[idx[take]])
        for h in H_LIST:
            res_F[h].append(FWD[h][idx[take]])
    say("patterns done")
    if NEUTRAL:
        return neutral_book(C, DV, cfg, say, dates, years, rt, ri, ryear, X0, MK, PAT, FWD, cost_rt, NEU)

    # walk-forward model per horizon
    mc = cfg["model"]; EVL, EVS = {}, {}
    first = mc["first_test_year"]
    for h in H_LIST:
        X = np.column_stack([X0, MK[h][rt, ri], PAT[h]])
        evl = np.full(len(rt), np.nan); evs = np.full(len(rt), np.nan)
        for y in range(first, years[-1] + 1):
            te = ryear == y
            if not te.any():
                continue
            start = np.where(years == y)[0][0]
            tr = (rt + 1 + h < start) & np.isfinite(FWD[h])
            if tr.sum() < 20000:
                continue
            m = WinLossModel(mc["C"], mc["train_sample"], cfg["validation"]["seed"] + y).fit(X[tr], FWD[h][tr])
            p, W, L = m.predict(X[te])
            evl[te], evs[te] = expected_values(p, W, L, cost_rt[te], costs["borrow_annual"], h)
        EVL[h], EVS[h] = evl, evs
        say(f"model h={h} done")

    # out-of-sample net EV per candidate trade, by horizon and year → walk-forward horizon choice
    thr = cfg["trading"]["ev_threshold"]; oos = []
    for h in H_LIST:
        side = np.where(EVL[h] >= EVS[h], 1, -1); ev = np.fmax(EVL[h], EVS[h])
        real = side * FWD[h] - cost_rt - np.where(side < 0, costs["borrow_annual"] * h / 252, 0.0)
        go = (ev > thr) & np.isfinite(real)
        df = pd.DataFrame({"year": ryear[go], "real": real[go], "t": rt[go]})
        for y, g in df.groupby("year"):
            oos.append(dict(h=h, year=y, n=len(g), net_ev=g.real.mean(), exit_t_max=g.t.max() + 1 + h))
    OOS = pd.DataFrame(oos)
    choice = {}
    for y in range(first, years[-1] + 1):
        start = np.where(years == y)[0][0]
        past = OOS[OOS.year < y - 1] if len(OOS) else OOS               # year y−1's last trades end after Jan 1 → excluded
        yrs = past.year.nunique()
        if yrs >= mc["min_oos_years_for_choice"] and len(past):
            w = past.groupby("h").apply(lambda d: np.average(d.net_ev, weights=d.n))
            choice[y] = int(w.idxmax())
        else:
            choice[y] = mc["default_horizon"]
    say(f"horizon by year: {choice}")

    def cands_for(hfun):
        parts = []
        for y in sorted(set(choice)):
            h = hfun(y); m = (ryear == y)
            ev = np.fmax(EVL[h][m], EVS[h][m]); side = np.where(EVL[h][m] >= EVS[h][m], 1, -1)
            ok = ev > thr
            if PCA:
                ok &= ~BLOCK[rt[m]]                                          # eigenvalue regime filter
            parts.append(pd.DataFrame({"t": rt[m][ok], "i": ri[m][ok], "side": side[ok], "ev": ev[ok], "sigma": sigma[m][ok],
                                       "cost_side": cost_rt[m][ok] / 2}))
        out = pd.concat(parts, ignore_index=True).sort_values(["t", "ev"], ascending=[True, False])
        return out.groupby("t", sort=False).head(300)                  # 300 best per day is plenty to fill 60 slots

    corr_cache = {}
    def corr_of_year(y):
        if y not in corr_cache:
            corr_cache.clear(); s = np.where(years == y)[0][0]
            corr_cache[y] = corr_matrix(Rv[max(0, s - cfg["correlation"]["window"]):s]).astype(np.float32)
        return corr_cache[y]
    results = {}
    for name, hfun in [("chosen", lambda y: choice[y])] + [(f"fixed h={h}", (lambda hh: (lambda y: hh))(h)) for h in H_LIST]:
        cd = cands_for(hfun)
        tr_log, pnl = run_backtest(cd, np.exp(LE) if PCA else C.values, dates, hfun, lambda y: CLUS.get(y, np.full(N, -1)), corr_of_year, cfg,
                                   names=np.array(C.columns))
        results[name] = (tr_log, pnl)
        say(f"backtest {name}: {len(tr_log):,} trades")
    return dict(results=results, oos=OOS, choice=choice, n_candidates=len(rt), pca=PCAINFO)


def neutral_book(C, DV, cfg, say, dates, years, rt, ri, ryear, X0, MK, PAT, FWD, cost_rt, NEU):
    """TRIALS rows 67–71: market-neutral daily book. Rank candidates (20-day $volume ≥ $20M) by the walk-forward model's
    P(5-day return beats the day's candidate average) or by one technique; long the top 10%, short the bottom 10%,
    15% + 15% of equity per daily slice, held 5 days (entry close t+1, exit close t+6), row 58 costs + borrow."""
    h, T, N = NEU.get("horizon", 5), *C.shape
    costs = cfg["costs"]; mc = cfg["model"]
    X = np.column_stack([X0, MK[h][rt, ri], PAT[h]])
    single = NEU.get("single")
    if single:
        col = {"hurst": None, "leadlag": BASE.index("leadlag"), "markov": X0.shape[1], "pattern": X0.shape[1] + 1}[single]
        score = (X0[:, BASE.index("trend_sig")] + X0[:, BASE.index("revert_sig")]) if single == "hurst" else X[:, col].astype(float)
        say(f"single technique: {single}")
    else:
        score = np.full(len(rt), np.nan)
        for y in range(mc["first_test_year"], years[-1] + 1):
            te = ryear == y
            if not te.any() or not (years == y).any():
                continue
            start = np.where(years == y)[0][0]
            tr = (rt + 1 + h < start) & np.isfinite(FWD[h])
            if tr.sum() < 20000:
                continue
            m = WinLossModel(mc["C"], mc["train_sample"], cfg["validation"]["seed"] + y).fit(X[tr], FWD[h][tr])
            score[te] = m.predict(X[te])[0]
        say(f"model h={h} done")
    dv = DV.values[rt, ri]
    ok = np.isfinite(score) & (dv >= NEU.get("min_dollar_volume", 20e6)) & (dv < NEU.get("max_dollar_volume", np.inf)) & (rt + 1 + h < T)
    every = NEU.get("rebalance", 1)                       # rows 75–76: a new book only every `every` days
    if every > 1:
        days = np.unique(rt[ok]); keep_days = days[::every]
        ok &= np.isin(rt, keep_days)
    df = pd.DataFrame({"t": rt[ok], "i": ri[ok], "s": score[ok], "fwd": FWD[h][ok], "cost": cost_rt[ok]})
    Rd = np.nan_to_num(np.expm1(np.log(C.values[1:] / C.values[:-1])), nan=0.0, posinf=0.0, neginf=0.0)
    Rd = np.vstack([np.zeros((1, N)), Rd]).astype(np.float32)
    W = np.zeros((T, N), np.float32); pnl = np.zeros(T)
    side_w, q, min_n = NEU.get("slice_weight", 0.15), NEU.get("quantile", 0.10), NEU.get("min_candidates", 50)
    bor = costs["borrow_annual"] / 252
    trades = []
    for t, g in df.groupby("t", sort=True):
        if len(g) < min_n:
            continue
        k = max(int(len(g) * q), 1)
        g = g.sort_values("s")
        for side, part in ((1, g.iloc[-k:]), (-1, g.iloc[:k])):
            w = side_w / k; i = part.i.values; c = part.cost.values
            W[t + 2:t + 2 + h, i] += side * w
            pnl[t + 1] -= (w * c / 2).sum(); pnl[min(t + 1 + h, T - 1)] -= (w * c / 2).sum()
            if side < 0:
                pnl[t + 2:t + 2 + h] -= w * bor * len(i)
            net = side * part.fwd.values - c - (costs["borrow_annual"] * h / 252 if side < 0 else 0.0)
            trades.append(pd.DataFrame({"signal": dates[t], "ticker": np.array(C.columns)[i],
                                        "side": "long" if side > 0 else "short", "net": net}))
    pnl += (W * Rd).sum(axis=1)
    tr = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(columns=["signal", "ticker", "side", "net"])
    say(f"neutral book: {len(tr):,} positions on {tr.signal.nunique() if len(tr) else 0:,} days")
    return dict(results={"chosen": (tr, pd.Series(pnl, index=dates))}, oos=pd.DataFrame(), choice={"neutral": h},
                n_candidates=len(rt), pca=None)
