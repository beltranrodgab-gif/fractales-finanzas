"""Shadow tests (TRIALS.md rows 29 and 30): the adaptive landscape, used for SIZE and for the EXIT.

Fixes to the rejected landscape of row 28:
  * fresh map   recent trading counts more in the volume-by-price profile (weight e^(−days ago/60))
  * Markov kicks  kicks = stock's 60-day σ × (market volatility the engine's 6-state Markov chain expects
                tomorrow ÷ SPY's 60-day volatility, clipped 0.5–2), so a wild state hurts stocks near their stop most
Row 29 (size): a walk-forward ridge regression predicts each trade's return from the probability clues + the
  adaptive landscape clues; order by P (unchanged), size = 5% × mean(P size, predicted-return percentile size).
  Adopt: fund return AND Sharpe above the current probability model (pick + size) in BOTH 2000-12 and 2013-now.
Row 30 (exit): sell-limit at the nearest valley above (lowest volume-profile peak between close + 1 ATR and
  close + 6 ATR) from the day after entry; old exits stay. Every A trade re-simulated with and without it.
  Adopt: A average trade, fund return AND Sharpe above the re-simulated frozen rule in BOTH periods.
Run: python fund_v9_landscape2.py   (~25 min; needs tools/fetch_ohlcv.py first)
"""
import io, glob, time, contextlib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from prob_model import FEATS, LANDSCAPE, landscape2, rsi
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"]
SECT, hu, HPS, BASE = g["SECT"], g["hu"], NS["HPS"], NS["BASE"]
SC = pd.read_pickle("data_cache/v7_scores.pkl")
SA = g["SA"].merge(SC[["ticker", "signal", "ou", "frac", "kappa", "age"]], on=["ticker", "signal"], how="left").reset_index(drop=True)
vix, spy, _ = pd.read_pickle(sorted(glob.glob("data_cache/market_*.pkl"))[-1])
SPYC = spy.Close.squeeze(); VIXC = vix.squeeze()
log(f"{len(SA):,} A signals loaded")

# ---------------------------------------------------------------- Markov kick ratio per day (walk-forward)
HP = HPS[(BASE["n"], BASE["feat"])]
lr = np.log(SPYC).diff(); vol60 = lr.rolling(60).std()
KICK = pd.Series(np.nan, index=SPYC.index)
for y, (pr, A) in HP.items():
    st = pr.values.argmax(1); idx = pr.index
    trn = idx < pd.Timestamp(f"{y}-01-01")
    r = lr.reindex(idx).values
    allv = np.nanstd(r[trn]) if trn.sum() > 60 else np.nan
    vk = np.array([np.nanstd(r[trn & (st == k)]) if (trn & (st == k)).sum() >= 20 else allv for k in range(pr.shape[1])])
    cur = idx.year == y
    exp_vol = (pr.values[cur] @ A) @ vk                        # volatility the chain expects tomorrow
    KICK.loc[idx[cur]] = exp_vol / vol60.reindex(idx[cur]).values
KICK = KICK.clip(0.5, 2.0)
log(f"kick ratio ready: median {KICK.median():.2f}, 10%-90% {KICK.quantile(0.1):.2f}-{KICK.quantile(0.9):.2f}")

# ---------------------------------------------------------------- load OHLCV
OH = {}
for f in sorted(glob.glob("data_cache/ohlcv_*.pkl")):
    for t, df in pd.read_pickle(f).items():
        if df is not None and len(df) > 300:
            df = df.astype(float).dropna(); df = df[(df.Open > 0) & (df.High >= df.Low)]
            if len(df) > 300:
                OH[t] = df
log(f"{len(OH)} stocks with OHLCV")

# ---------------------------------------------------------------- row 29 clues at the frozen backtest's A signals
L = {k: np.full(len(SA), np.nan) for k in LANDSCAPE}
for t, ix in SA.groupby("ticker").indices.items():
    df = OH.get(t)
    if df is None:
        continue
    pos = df.index.get_indexer(SA.signal.values[ix])
    for j, q in zip(ix, pos):
        if q >= 250:
            res = landscape2(df.iloc[q - 250:q + 1], KICK.get(SA.signal.values[j], 1.0))
            for k in LANDSCAPE:
                L[k][j] = res[k]
for k in LANDSCAPE:
    SA[k] = L[k]
log(f"adaptive landscape for {np.isfinite(SA.land_ret).mean():.0%} of signals")

# ---------------------------------------------------------------- walk-forward models
def walk(make, feats, target):
    p = np.full(len(SA), np.nan); ref = {}
    for y in range(2002, DATES[-1].year + 1):
        start = pd.Timestamp(f"{y}-01-01")
        te = ((SA.signal >= start) & (SA.signal < pd.Timestamp(f"{y + 1}-01-01"))).values
        if te.sum() == 0:
            continue
        trn = SA[SA.filled & (SA.exit < start)]
        med = trn[feats].median(); lo, hi = trn[feats].quantile(0.01), trn[feats].quantile(0.99)
        Xtr = trn[feats].fillna(med).clip(lo, hi, axis=1); Xte = SA.loc[te, feats].fillna(med).clip(lo, hi, axis=1)
        m = make(); yv = target(trn)
        m.fit(Xtr, yv)
        if hasattr(m, "predict_proba"):
            p[te] = m.predict_proba(Xte)[:, 1]
        else:
            ptr = m.predict(Xtr); pte = m.predict(Xte)
            p[te] = np.searchsorted(np.sort(ptr), pte) / len(ptr)   # percentile among training trades
    return p

logit = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
ridge = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))
SA["p"] = walk(logit, FEATS, lambda d: (d.ret > 0).astype(int))
SA["rq"] = walk(ridge, FEATS + LANDSCAPE, lambda d: d.ret.clip(d.ret.quantile(0.01), d.ret.quantile(0.99)))
log("walk-forward models done")

F = SA[SA.filled & (SA.hurst < 0.5) & SA.rq.notna()].copy()
F["period"] = np.where(F.signal <= "2012-12-31", "2002-2012", "2013-2026")
F["rq_b"] = pd.qcut(F.rq, 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
RQ = F.groupby(["period", "rq_b"], observed=True).ret.agg(trades="size", avg_trade="mean", win=lambda r: (r > 0).mean())

# ---------------------------------------------------------------- sleeve on any trade table
def sleeve(tab, order, weight, slots=20, cap=5):
    s = tab.assign(_o=order, _w=weight)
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
_, TR["Frozen"] = sleeve(SA, SA.rsi.values, np.full(len(SA), 0.05))
o_p = np.where(SA.p.notna(), -SA.p, 1e9 + SA.rsi)
size_p = np.where(SA.p.notna(), np.clip((SA.p - 0.50) / 0.15, 0.5, 1.5), 1.0)
size_r = np.where(SA.rq.notna(), 0.5 + SA.rq.fillna(0.5), 1.0)
A_VER["prob model"], TR["prob model"] = sleeve(SA, o_p, 0.05 * size_p)
A_VER["prob + landscape size"], TR["prob + landscape size"] = sleeve(SA, o_p, 0.05 * (size_p + size_r) / 2)

# ---------------------------------------------------------------- row 30: re-simulate every A trade, with / without target
FILL_PEN = 0.001
VIX_Y = VIXC.shift(1)

def simulate(t, D, O, H, L_, C, A, R, mask, cost, tgt_fn):
    out, n, i = [], len(D), 0
    while i < n - 2:
        if not mask[i] or np.isnan(A[i]):
            i += 1; continue
        e = i + 1; lim = C[i] - 0.5 * A[i]
        if L_[e] > lim * (1 - FILL_PEN):
            out.append((t, D[i], R[i], False, None, None, np.nan, None)); i += 1; continue
        en = min(O[e], lim); st = en - 3 * A[i]; k = cost[i]
        tg = tgt_fn(i) if tgt_fn else np.nan
        realized, rem, pending = 0.0, 1.0, False
        v_prev, days, pnl, j, done = 1.0, [], [], e, False
        while j < n:
            if pending and j > e:
                realized += rem * (O[j] / en - 1); rem = 0
            if rem > 0 and L_[j] <= st:
                px = st if j == e else min(O[j], st)
                realized += rem * (px / en - 1); rem = 0
            if rem > 0 and j > e and np.isfinite(tg) and H[j] >= tg:          # valley target (sell limit)
                realized += rem * (max(O[j], tg) / en - 1); rem = 0
            v = 1 + realized + rem * (C[j] / en - 1)
            days.append(D[j]); pnl.append(v - v_prev); v_prev = v
            if rem <= 1e-9:
                done = True; break
            if j + 1 >= n:
                break
            if j - e + 1 >= 10 or R[j] > 65:
                pending = True
            j += 1
        if not done:
            break
        pnl[-1] -= 2 * k
        out.append((t, D[i], R[i], True, D[e], D[j], v_prev - 1 - 2 * k, (pd.DatetimeIndex(days), np.array(pnl))))
        i = j
    return out

rows = {"resim frozen": [], "valley exit": []}; hurst_rows = []; n_tgt = [0, 0]
for t, df in OH.items():
    c, o, h, l, v = df.Close, df.Open, df.High, df.Low, df.Volume
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(10).mean(); dv = (c * v).rolling(20).mean(); r2 = rsi(c)
    vy = VIX_Y.reindex(df.index, method="ffill")
    mask = ((c > c.rolling(200).mean()) & (c > 5) & (dv > 10e6) & (vy > 20) & (r2 < 15)).values
    if not mask.any():
        continue
    cost = np.where(dv.values >= 50e6, 0.0005, 0.001)
    args = (df.index, o.values, h.values, l.values, c.values, atr.values, r2.values, mask, cost)
    kick = KICK.reindex(df.index).values
    def tgt(i, df=df, kick=kick):
        if i < 250:
            return np.nan
        x = landscape2(df.iloc[i - 250:i + 1], kick[i])["target"]
        n_tgt[0] += 1; n_tgt[1] += np.isfinite(x)
        return x
    rows["resim frozen"] += simulate(t, *args, None)
    rows["valley exit"] += simulate(t, *args, tgt)
    lp = np.log(c)
    hurst_rows.append((0.5 * np.log(lp.diff(10).rolling(100).var() / (10 * lp.diff().rolling(100).var())) / np.log(10) + 0.5).clip(0, 1).rename(t))
log(f"re-simulation done; a valley target existed for {n_tgt[1] / max(n_tgt[0], 1):.0%} of filled-trade signals")
HU = pd.concat(hurst_rows, axis=1)
RS = {}
for name, rr in rows.items():
    T = pd.DataFrame(rr, columns=["ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])
    r_ = HU.index.get_indexer(T.signal); c_ = HU.columns.get_indexer(T.ticker)
    T["hurst"] = HU.values[r_, c_]
    RS[name] = T
    A_VER[name], TR[name] = sleeve(T, T.rsi.values, np.full(len(T), 0.05))
fz = SA[SA.filled]
log(f"check — frozen backtest: {len(fz):,} filled A trades, avg {fz.ret.mean():+.3%}; re-simulated: "
    f"{RS['resim frozen'].filled.sum():,}, avg {RS['resim frozen'].ret.mean():+.3%}")

# ---------------------------------------------------------------- fund runs
VERS = {"Frozen": "sector cap", "prob model": "prob model", "prob + landscape size": "prob + landscape size",
        "resim frozen": "resim frozen", "valley exit": "valley exit"}
PER = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
out, yearly = [], {}
for name, key in VERS.items():
    r, *_ = run6(a_key=key, fomc=True, return_parts=True)
    yr = (1 + r["2000":]).groupby(r["2000":].index.year).prod() - 1; yearly[name] = yr
    for per, (a, b) in PER.items():
        x = r[a:b]; ex = x - RF[a:b]; eq = (1 + x).cumprod(); m = (1 + x).resample("ME").prod() - 1
        t = TR[name]; t = t[(t.signal >= a) & (t.signal <= f"{b}-12-31")]
        out.append(dict(version=name, period=per, ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252),
                        worst_drop=(eq / eq.cummax() - 1).min(), worst_year=yr.loc[int(a):int(b)].min(), up_months=(m > 0).mean(),
                        A_trades=len(t), A_win=(t.ret > 0).mean(), A_avg=t.ret.mean()))
    log(f"fund run: {name}")
R = pd.DataFrame(out); Y = pd.DataFrame(yearly)
R.to_csv("out/v9_landscape2_fund.csv", index=False); Y.to_csv("out/v9_landscape2_yearly.csv"); RQ.to_csv("out/v9_landscape2_size_quintiles.csv")

pd.set_option("display.width", 220)
print("\nRow 29 — does the predicted return sort real trades? (filled, Hurst < 0.5)")
print(RQ.assign(avg_trade=RQ.avg_trade.map("{:+.2%}".format), win=RQ.win.map("{:.1%}".format)).to_string())
fmt = {"ret": "{:.1%}", "sharpe": "{:.2f}", "worst_drop": "{:.1%}", "worst_year": "{:.1%}", "up_months": "{:.0%}",
       "A_win": "{:.1%}", "A_avg": "{:+.2%}"}
print("\nWhole fund:"); print(R.assign(**{k: R[k].map(v.format) for k, v in fmt.items()}).to_string(index=False))
print("\nReturn by year:"); print(Y.map("{:+.1%}".format).to_string())
def better(new, old, cols):
    a = R[R.version == new].set_index("period"); b = R[R.version == old].set_index("period")
    return all(a.loc[p, c] > b.loc[p, c] for p in ["2000-2012", "2013-2026"] for c in cols)
print(f"\nRow 29 adopt rule (return AND Sharpe above the prob model, both periods): "
      f"{'PASS' if better('prob + landscape size', 'prob model', ['ret', 'sharpe']) else 'reject'}")
print(f"Row 30 adopt rule (A avg trade, return AND Sharpe above re-simulated frozen, both periods): "
      f"{'PASS' if better('valley exit', 'resim frozen', ['A_avg', 'ret', 'sharpe']) else 'reject'}")
