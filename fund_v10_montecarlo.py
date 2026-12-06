"""Shadow test (TRIALS.md row 31, 1 trial): Markov-switching fractal Monte Carlo of every System A trade.

For each A signal, 2,000 possible futures, each traded with the exact A rules:
  * market state: starts from the engine's filtered 6-state probabilities on the signal day and jumps every day
    by the engine's own transition table (walk-forward: the HMM fitted before that year)
  * kicks: fat-tailed (Student-t, 4 degrees of freedom, unit variance), size = stock 60-day σ × (state's SPY
    volatility ÷ SPY 60-day volatility, clipped 0.3–3) — wild states shake the stock harder
  * drift: the state's average SPY day + the stock's spring pull (κ) toward its 20-day average
  * trade: limit close − 0.5 ATR (must trade 0.1% through), stop 3 ATR below entry, sell at the next open when
    RSI(2) > 65 or after 10 days, round-trip costs as the backtest
Clues (filled paths only): mc_p chance of profit, mc_ret average return, mc_stop chance of being stopped.
Adopt rule (written before results): fund return AND Sharpe above the probability model without these clues
(pick + size) in BOTH 2000-12 and 2013-now.
Run: python fund_v10_montecarlo.py   (~20 min; needs tools/fetch_ohlcv.py first)
"""
import io, glob, time, contextlib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from prob_model import FEATS
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"]
SECT, hu, HPS, BASE = g["SECT"], g["hu"], NS["HPS"], NS["BASE"]
SC = pd.read_pickle("data_cache/v7_scores.pkl")
SA = g["SA"].merge(SC[["ticker", "signal", "ou", "frac", "kappa", "age"]], on=["ticker", "signal"], how="left").reset_index(drop=True)
_, spy, _ = pd.read_pickle(sorted(glob.glob("data_cache/market_*.pkl"))[-1])
SPYC = spy.Close.squeeze(); LR = np.log(SPYC).diff(); VOL60 = LR.rolling(60).std()
log(f"{len(SA):,} A signals")

# ---------------------------------------------------------------- per-signal stock inputs (at the signal day's close)
N = len(SA)
KEYS = ["C", "atr", "up", "dn", "sig", "ma20", "cost"]
IN = {k: np.full(N, np.nan) for k in KEYS}
BY_T = SA.groupby("ticker").indices
for f in sorted(glob.glob("data_cache/ohlcv_*.pkl")):
    for t, df in pd.read_pickle(f).items():
        if t not in BY_T or df is None or len(df) < 300:
            continue
        df = df.astype(float).dropna(); df = df[(df.Open > 0) & (df.High >= df.Low)]
        c, h, l, v = df.Close, df.High, df.Low, df.Volume
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        d = c.diff()
        S = dict(C=c.values, atr=tr.rolling(10).mean().values, up=d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean().values,
                 dn=(-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean().values, sig=np.log(c).diff().rolling(60).std().values,
                 ma20=c.rolling(20).mean().values, cost=np.where((c * v).rolling(20).mean() >= 50e6, 0.0005, 0.001))
        ix = BY_T[t]; pos = df.index.get_indexer(SA.signal.values[ix]); ok = pos >= 0
        for k in KEYS:
            IN[k][ix[ok]] = S[k][pos[ok]]
KAP = np.nan_to_num(SA.kappa.values, nan=0.0)
log(f"stock inputs for {np.isfinite(IN['sig']).mean():.0%} of signals")

# ---------------------------------------------------------------- Markov state parameters per year (walk-forward)
HP = HPS[(BASE["n"], BASE["feat"])]
PAR = {}
for y, (pr, A) in HP.items():
    st = pr.values.argmax(1); idx = pr.index; trn = idx < pd.Timestamp(f"{y}-01-01")
    r = LR.reindex(idx).values
    if trn.sum() < 60:
        continue
    allv, allm = np.nanstd(r[trn]), np.nanmean(r[trn])
    vk = np.array([np.nanstd(r[trn & (st == k)]) if (trn & (st == k)).sum() >= 20 else allv for k in range(A.shape[0])])
    mk = np.array([np.nanmean(r[trn & (st == k)]) if (trn & (st == k)).sum() >= 20 else allm for k in range(A.shape[0])])
    PAR[y] = (pr, A, vk, mk)

# ---------------------------------------------------------------- Monte Carlo
NP, BATCH, NU = 2000, 200, 4
rng = np.random.default_rng(20261206)
MC = {k: np.full(N, np.nan) for k in ["mc_p", "mc_ret", "mc_stop", "mc_fill"]}
ok_all = np.isfinite(IN["sig"]) & np.isfinite(IN["atr"]) & np.isfinite(IN["ma20"]) & np.isfinite(IN["up"]) & (IN["sig"] > 0)
yrs = SA.signal.dt.year.values

def simulate(ix, pr, A, vk, mk):
    n = len(ix); dates = SA.signal.values[ix]
    p0 = pr.reindex(dates, method="ffill").values @ A                     # tomorrow's state probabilities
    vnow = VOL60.reindex(dates, method="ffill").values
    mult = np.clip(vk[None, :] / vnow[:, None], 0.3, 3.0)                 # (n, states)
    C, atr, sig, cost = IN["C"][ix], IN["atr"][ix], IN["sig"][ix], IN["cost"][ix]
    m, kap = np.log(IN["ma20"][ix])[:, None], KAP[ix][:, None]
    up = np.repeat(IN["up"][ix][:, None], NP, 1); dn = np.repeat(IN["dn"][ix][:, None], NP, 1)
    cumA = A.cumsum(1); rows = np.arange(n)[:, None]
    s = (rng.random((n, NP))[..., None] > np.cumsum(p0, 1)[:, None, :]).sum(-1).clip(max=A.shape[0] - 1)
    x = np.repeat(np.log(C)[:, None], NP, 1)
    lim = C - 0.5 * atr; en = lim[:, None]; stop = (lim - 3 * atr)[:, None]
    filled = np.zeros((n, NP), bool); active = np.zeros((n, NP), bool); pending = np.zeros((n, NP), bool)
    ret = np.full((n, NP), np.nan); stopped = np.zeros((n, NP), bool)
    for day in range(1, 12):
        if day > 1:
            s = (rng.random((n, NP))[..., None] > cumA[s]).sum(-1).clip(max=A.shape[0] - 1)
        vol = sig[:, None] * mult[rows, s]
        z = rng.standard_t(NU, (n, NP)) / np.sqrt(NU / (NU - 2))
        xn = x + mk[s] + kap * (m - x) + vol * z
        lo = np.minimum(x, xn) - 0.4 * vol * np.abs(rng.standard_normal((n, NP)))
        O, Cn, L = np.exp(x), np.exp(xn), np.exp(lo)                       # open = yesterday's close
        if day == 1:
            filled = L <= (lim * (1 - 0.001))[:, None]; active = filled.copy()
            hit = active & (L <= stop)
            ret[hit] = (np.broadcast_to(stop, (n, NP))[hit] / np.broadcast_to(en, (n, NP))[hit]) - 1; stopped |= hit; active &= ~hit
        else:
            sell = active & pending
            ret[sell] = (O / en)[sell] - 1; active &= ~sell
            hit = active & (L <= stop)
            px = np.minimum(O, stop)
            ret[hit] = (px / en)[hit] - 1; stopped |= hit; active &= ~hit
        d = Cn - O
        up = 0.5 * up + 0.5 * np.maximum(d, 0); dn = 0.5 * dn + 0.5 * np.maximum(-d, 0)
        rs = 100 - 100 / (1 + up / np.where(dn > 0, dn, np.nan))
        rs = np.where(dn > 0, rs, 100.0)
        pending = active & ((rs > 65) | (day >= 10))
        x = xn
        if not active.any():
            break
    ret = ret - 2 * cost[:, None]
    nf = filled.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        MC["mc_fill"][ix] = nf / NP
        good = nf >= 20
        MC["mc_p"][ix] = np.where(good, np.nansum((ret > 0) & filled, 1) / nf, np.nan)
        MC["mc_ret"][ix] = np.where(good, np.nansum(np.where(filled, ret, 0), 1) / nf, np.nan)
        MC["mc_stop"][ix] = np.where(good, (stopped & filled).sum(1) / nf, np.nan)

done = 0
for y in sorted(PAR):
    pr, A, vk, mk = PAR[y]
    ix_y = np.where((yrs == y) & ok_all)[0]
    for b in range(0, len(ix_y), BATCH):
        simulate(ix_y[b:b + BATCH], pr, A, vk, mk)
    done += len(ix_y)
    log(f"{y}: {len(ix_y):,} signals simulated ({done:,} total)")
for k in MC:
    SA[k] = MC[k]
MCF = ["mc_p", "mc_ret", "mc_stop"]

# ---------------------------------------------------------------- the Monte Carlo on its own (filled trades, Hurst < 0.5)
F = SA[SA.filled & (SA.hurst < 0.5) & SA.mc_p.notna()].copy()
F["period"] = np.where(F.signal <= "2012-12-31", "2002-2012", "2013-2026")
F = F[F.signal >= "2002-01-01"]
F["b"] = pd.cut(F.mc_p, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1], labels=["< 40%", "40-50%", "50-60%", "60-70%", "70-80%", "> 80%"])
RAW = F.groupby(["period", "b"], observed=True).agg(trades=("ret", "size"), simulated=("mc_p", "mean"),
                                                   actual_win=("ret", lambda r: (r > 0).mean()), avg_trade=("ret", "mean"))
AUC_RAW = {per: roc_auc_score(d.ret > 0, d.mc_p) for per, d in F.groupby("period")}
COR = F[["mc_p", "mc_ret", "mc_stop", "rsi", "ou", "ret5", "vix", "spy_d200"]].corr().loc[["mc_p", "mc_ret", "mc_stop"]]

# ---------------------------------------------------------------- walk-forward probability model, without / with the Monte Carlo
def walk(feats):
    p = np.full(N, np.nan)
    for y in range(2002, DATES[-1].year + 1):
        start = pd.Timestamp(f"{y}-01-01")
        te = ((SA.signal >= start) & (SA.signal < pd.Timestamp(f"{y + 1}-01-01"))).values
        if te.sum() == 0:
            continue
        trn = SA[SA.filled & (SA.exit < start)]
        med = trn[feats].median(); lo, hi = trn[feats].quantile(0.01), trn[feats].quantile(0.99)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(trn[feats].fillna(med).clip(lo, hi, axis=1), (trn.ret > 0).astype(int))
        p[te] = m.predict_proba(SA.loc[te, feats].fillna(med).clip(lo, hi, axis=1))[:, 1]
    return p, pd.Series(m.named_steps["logisticregression"].coef_[0], index=feats)
SA["p0"], _ = walk(FEATS)
SA["p1"], COEF = walk(FEATS + MCF)
AUC = pd.DataFrame({n: {per: roc_auc_score(d.ret > 0, d[c]) for per, d in F.assign(p0=SA.p0, p1=SA.p1).groupby("period")}
                    for n, c in [("without Monte Carlo", "p0"), ("with Monte Carlo", "p1")]})
log("models done")

# ---------------------------------------------------------------- A sleeve and fund
def sleeve(order, weight, slots=20, cap=5):
    s = SA.assign(_o=order, _w=weight)
    s = s[s.signal >= "1999-06-01"]
    if hu is not None:
        s = s[s.hurst < hu[1]]
    s = s.sort_values(["signal", "_o"])
    sd = s.signal.values; sec = s.ticker.map(SECT).replace("", "Unknown").fillna("Unknown").values
    filled = s.filled.values; ex = s.exit.values; paths = s.path.values; ws = s._w.values; rets = s.ret.values
    pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES)); open_x = []; taken = []
    i, n = 0, len(s)
    while i < n:
        d = sd[i]; j = i
        while j < n and sd[j] == d:
            j += 1
        open_x = [x for x in open_x if x[0] > d]; orders = slots - len(open_x)
        for k in range(i, j):
            if orders <= 0:
                break
            if sec[k] != "Unknown" and sum(x[1] == sec[k] for x in open_x) >= cap:
                continue
            orders -= 1
            if filled[k]:
                open_x.append((ex[k], sec[k])); taken.append((d, rets[k], ws[k]))
                days, pth = paths[k]; idx = DATES.get_indexer(days); ok = idx >= 0
                np.add.at(pnl, idx[ok], ws[k] * pth[ok]); np.add.at(occ, idx[ok], ws[k])
        i = j
    return (pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.5), None), \
           pd.DataFrame(taken, columns=["signal", "ret", "w"])

TR = {}
_, TR["Frozen"] = sleeve(SA.rsi.values, np.full(N, 0.05))
for name, c in [("prob model", "p0"), ("prob + Monte Carlo", "p1")]:
    p = SA[c]
    A_VER[name], TR[name] = sleeve(np.where(p.notna(), -p, 1e9 + SA.rsi),
                                   np.where(p.notna(), 0.05 * np.clip((p - 0.50) / 0.15, 0.5, 1.5), 0.05))
VERS = {"Frozen": "sector cap", "prob model": "prob model", "prob + Monte Carlo": "prob + Monte Carlo"}
PER = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
out, yearly = [], {}
for name, key in VERS.items():
    r, *_ = run6(a_key=key, fomc=True, return_parts=True)
    yr = (1 + r["2000":]).groupby(r["2000":].index.year).prod() - 1; yearly[name] = yr
    for per, (a, b) in PER.items():
        x = r[a:b]; ex = x - RF[a:b]; eq = (1 + x).cumprod(); mo = (1 + x).resample("ME").prod() - 1
        t = TR[name]; t = t[(t.signal >= a) & (t.signal <= f"{b}-12-31")]
        out.append(dict(version=name, period=per, ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252),
                        worst_drop=(eq / eq.cummax() - 1).min(), worst_year=yr.loc[int(a):int(b)].min(), up_months=(mo > 0).mean(),
                        A_trades=len(t), A_win=(t.ret > 0).mean(), A_avg=t.ret.mean()))
R = pd.DataFrame(out); Y = pd.DataFrame(yearly)
R.to_csv("out/v10_montecarlo_fund.csv", index=False); Y.to_csv("out/v10_montecarlo_yearly.csv"); RAW.to_csv("out/v10_montecarlo_raw.csv")
SA[["ticker", "signal"] + list(MC)].to_pickle("data_cache/v10_mc.pkl")

pd.set_option("display.width", 220)
print("\nMonte Carlo on its own — simulated chance of profit vs what really happened:")
print(RAW.assign(simulated=RAW.simulated.map("{:.0%}".format), actual_win=RAW.actual_win.map("{:.0%}".format),
                 avg_trade=RAW.avg_trade.map("{:+.2%}".format)).to_string())
print("AUC of the raw simulation (0.5 = coin flip):", {k: round(v, 3) for k, v in AUC_RAW.items()})
print("\nHow much the simulation repeats existing clues (correlation):"); print(COR.round(2).to_string())
print("\nAUC of the probability model:"); print(AUC.round(3).to_string())
print("\n2026 model with Monte Carlo — standardized weights:"); print(COEF.sort_values().round(3).to_string())
fmt = {"ret": "{:.1%}", "sharpe": "{:.2f}", "worst_drop": "{:.1%}", "worst_year": "{:.1%}", "up_months": "{:.0%}",
       "A_win": "{:.1%}", "A_avg": "{:+.2%}"}
print("\nWhole fund (pick + size):"); print(R.assign(**{k: R[k].map(v.format) for k, v in fmt.items()}).to_string(index=False))
print("\nReturn by year:"); print(Y.map("{:+.1%}".format).to_string())
a = R[R.version == "prob + Monte Carlo"].set_index("period"); b = R[R.version == "prob model"].set_index("period")
ok = all(a.loc[p, c] > b.loc[p, c] for p in ["2000-2012", "2013-2026"] for c in ["ret", "sharpe"])
print(f"\nRow 31 adopt rule (return AND Sharpe above the prob model, both periods): {'PASS' if ok else 'reject'}")
log("done")
