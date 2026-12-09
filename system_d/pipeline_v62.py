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
from .neutral import market_return, yearly_betas, hedged, relative, awareness_columns, AW_FEATS

PCA_FEATS = ["res1z", "res5z", "res20z", "s_score", "idio"]
BASE = ["hurst", "regime", "trend_sig", "revert_sig", "ret1z", "ret5z", "ret20z", "dist20z", "leadlag", "mkt_corr", "logvol", "logdv"]

def _shift(a, k=1):
    out = np.full_like(a, np.nan); out[k:] = a[:-k]; return out

def feature_matrix(make, FEATS, rt, ri, aw=None):
    """Candidate-row feature matrix (float32). make: name -> function returning the (T x N) array;
    aw: (comp, vixz) daily arrays for the awareness columns. Equal to stacking the full arrays, then indexing."""
    cache = {}
    def col(k):
        if k not in cache:
            cache[k] = make[k]()[rt, ri]
        return cache[k]
    extra = awareness_columns(col, aw[0], aw[1], rt) if aw is not None else {}
    return np.column_stack([extra[k] if k in extra else col(k) for k in FEATS]).astype(np.float32)

def run(C, DV, cfg, log=print, label="real", aw=None, P=None):
    """aw: DataFrame (comp, vixz, protect) on C's dates, already lagged — needed when cfg awareness is on.
    P: prices for the universe's $ filter (row 67: real unadjusted closes, also for the controls); default C."""
    t0 = time.time()
    say = lambda m: log(f"[{label} {time.time() - t0:5.0f}s] {m}")
    dates = C.index; T, N = C.shape; years = dates.year.values
    H_LIST = cfg["model"]["horizons"]; costs = cfg["costs"]
    lc = np.log(C); R = lc.diff(); Rv = R.values; lcv = lc.values
    uni = universe(C, DV, cfg, P).values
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
    NEU = cfg.get("neutral", {}).get("enabled", False); AWR = cfg.get("awareness", {}).get("enabled", False)
    assert not (NEU and PCA), "row 62 (neutral) and row 59 (PCA) are separate trials"
    if NEU:
        nc = cfg["neutral"]
        MKT = market_return(Rv, uni)
        BETA = yearly_betas(Rv, MKT, years, nc["beta_window"], nc["beta_min_obs"], tuple(nc["beta_clip"]))
        E, LE = hedged(Rv, MKT, BETA)
        say(f"market hedge done: median beta {np.nanmedian(BETA):.2f}, stock-days with a beta {np.isfinite(BETA).mean():.0%}")
    if AWR:
        assert aw is not None and aw.index.equals(dates), "awareness series must be on the price dates"
        PROT = aw["protect"].values.astype(bool)
        say(f"awareness: protection on {PROT.mean():.1%} of days")
    say("lead-lag + correlation done")

    sq = lambda k: vol20 * np.sqrt(k)
    ret5z = lambda: lc.diff(5).values / sq(5)
    ret20z = lambda: lc.diff(20).values / sq(20)
    make = {"hurst": lambda: Hst, "regime": lambda: reg.astype(float),
            "ret1z": lambda: Rv / vol20, "ret5z": ret5z, "ret20z": ret20z,
            "dist20z": lambda: (lc - lc.rolling(20).mean()).values / vol20, "leadlag": lambda: LL, "mkt_corr": lambda: MC,
            "logvol": lambda: np.log(vol20), "logdv": lambda: np.log(np.maximum(DV.values, 1.0)),
            "trend_sig": lambda: np.where(reg == 1, ret20z(), 0.0),
            "revert_sig": lambda: np.where(reg == -1, -ret5z(), 0.0)}
    FEATS = BASE + (PCA_FEATS if PCA else [])
    if PCA:
        make.update({k: (lambda v=v: v) for k, v in RFE.items()})
    if AWR:
        FEATS = FEATS + AW_FEATS
    T_MIN = 260
    mask = uni & (reg != 0) & np.isfinite(Hst) & np.isfinite(vol20) & np.isfinite(vol60) & (vol20 > 0)
    if PCA or NEU:
        mask &= np.isfinite(E)                                               # only stocks that can be hedged
    mask[:T_MIN] = False; mask[T - 2:] = False
    rt, ri = np.nonzero(mask)
    # build one (T x N) feature at a time and keep only the candidate stock-days: same numbers, far less memory
    X0 = feature_matrix(make, FEATS, rt, ri, (aw["comp"].values, aw["vixz"].values) if AWR else None)
    ryear = years[rt]; sigma = vol20[rt, ri]; dv = DV.values[rt, ri]
    cost_rt = round_trip_cost(dv, costs)
    if PCA:
        cost_rt = cost_rt + 2 * cfg["pca"]["hedge_cost"]
    if NEU:
        cost_rt = cost_rt + 2 * cfg["neutral"]["hedge_cost"]
    lp_trade = LE if (PCA or NEU) else lcv                                            # trade P&L: hedged residual or raw price
    FWD = {}
    for h in H_LIST:
        tgt = rt + 1 + h
        f = np.full(len(rt), np.nan)
        ok = tgt < T
        f[ok] = np.expm1(lp_trade[tgt[ok], ri[ok]] - lp_trade[rt[ok] + 1, ri[ok]])
        FWD[h] = f
    TGT = {h: relative(FWD[h], rt) for h in H_LIST} if NEU else FWD     # row 62: beat the day's median candidate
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
            tr = (rt + 1 + h < start) & np.isfinite(TGT[h])
            if tr.sum() < 20000:
                continue
            m = WinLossModel(mc["C"], mc["train_sample"], cfg["validation"]["seed"] + y).fit(X[tr], TGT[h][tr])
            p, W, L = m.predict(X[te])
            evl[te], evs[te] = expected_values(p, W, L, cost_rt[te], costs["borrow_annual"], h)
        EVL[h], EVS[h] = evl, evs
        say(f"model h={h} done")

    # out-of-sample net EV per candidate trade, by horizon and year → walk-forward horizon choice
    thr = cfg["trading"]["ev_threshold"]; oos = []
    for h in H_LIST:
        side = np.where(EVL[h] >= EVS[h], 1, -1); ev = np.fmax(EVL[h], EVS[h])
        real = side * TGT[h] - cost_rt - np.where(side < 0, costs["borrow_annual"] * h / 252, 0.0)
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
            if AWR:
                ok &= ~PROT[rt[m]]                                           # awareness protection switch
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
        tr_log, pnl = run_backtest(cd, np.exp(LE) if (PCA or NEU) else C.values, dates, hfun, lambda y: CLUS.get(y, np.full(N, -1)), corr_of_year, cfg,
                                   names=np.array(C.columns))
        results[name] = (tr_log, pnl)
        say(f"backtest {name}: {len(tr_log):,} trades")
    return dict(results=results, oos=OOS, choice=choice, n_candidates=len(rt), pca=PCAINFO)
