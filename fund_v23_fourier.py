"""TRIALS.md row 64 — Fourier (spectral) information in the Markov chains. MEASUREMENT (shadow): the frozen engine
and its chains are READ, never changed. Rules were written in TRIALS.md before this file existed.

For each chain: 'chain alone' vs 'chain + Fourier' (and 'Fourier alone'), walk-forward, out of sample, on row 50's
bench (same targets, same refits). A 'chain + shifted Fourier' placebo (features circularly shifted 1–10 years)
measures how much improvement luck alone gives. Verdict per chain: Fourier helps only if it beats the chain alone
AND beats the 95th percentile of the placebo improvements, in BOTH 2003–12 and 2013–now.

  Chains: HMM (frozen 6-state), MSM (6 two-state chains), stress chain (4 levels) — spectral features of SPY;
          D chain (System D's per-stock 3-state chain) — spectral features of each stock's own returns.
Run: PYTHONPATH=. python fund_v23_fourier.py     (needs network for the first run; writes out/v23_fourier_*.csv)
"""
import io, os, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import fractal_layer as FLm
from spectral import rolling_features, with_changes, ALL_NAMES
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
os.makedirs("out", exist_ok=True)
PER = {"2003-2012": ("2003", "2012"), "2013-2026": ("2013", "2026")}
N_PLACEBO, N_PLACEBO_D, SEED = 50, 5, 64
H = 20

def period(idx, a, b):
    return (idx >= pd.Timestamp(f"{a}-01-01")) & (idx <= pd.Timestamp(f"{b}-12-31"))

# ================================================================ engine (read only) + SPY
NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, HPS, V5, AE = NS["g"], NS["HPS"], NS["V5"], NS["AE"]
FR, LEVELS = V5["FR"], V5["LEVELS"]
HP = HPS[(6, "macro")]
log("engine loaded")

f = "data_cache/spy_ohlc.pkl"
if os.path.exists(f):
    SPYD = pd.read_pickle(f)
else:
    import yfinance as yf
    with contextlib.redirect_stderr(io.StringIO()):
        raw = yf.download("SPY", start="1993-01-01", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    SPYD = raw[["Open", "High", "Low", "Close"]].dropna(); SPYD.index = SPYD.index.tz_localize(None)
    pd.to_pickle(SPYD, f)
LP = np.log(SPYD.Close); R = LP.diff(); IDX = SPYD.index; NDAY = len(IDX); lpv = LP.values
FWD = pd.Series(np.r_[lpv[H:] - lpv[:-H], np.full(H, np.nan)], index=IDX)
FVOL = R[::-1].rolling(H).std()[::-1].shift(-1) * np.sqrt(252)
log(f"SPY {IDX[0].date()} → {IDX[-1].date()}")

# ================================================================ the three market chains (exactly as row 50)
HMM_W20 = pd.Series(np.nan, index=IDX); WILD = pd.Series(np.nan, index=IDX)
for y in sorted(HP):                                                       # row 50's exact code
    pr, A = HP[y]; ix = pr.index[pr.index.year == y]
    HMM_W20[ix] = (pr.loc[ix].values @ np.linalg.matrix_power(A, 20))[:, 4:].sum(1)
    pr = pr[pr.index.year == y]; s = pr.values.argmax(1) >= 4
    WILD[pr.index[:-20]] = s[20:].astype(float)

spy_lr = np.log(g["E"]["SPY"]).diff().dropna(); rr = (spy_lr - spy_lr.mean()).values
MV = pd.Series(np.nan, index=spy_lr.index)
for y in range(2000, spy_lr.index[-1].year + 1):
    past = spy_lr.index < f"{y}-01-01"
    if past.sum() < 750:
        continue
    m0, b_, gk, sg = FLm.msm_fit(rr[past]); gam = FLm._gammas(gk, b_)
    P = FLm._transition(gam); gst = FLm._states(m0)
    upto = spy_lr.index <= f"{y}-12-31"
    _, pi = FLm._filter(rr[upto], sg ** 2 * gst, P, np.full(2 ** FLm.K, 1 / 2 ** FLm.K))
    v = np.sqrt(((pi @ np.linalg.matrix_power(P, 20)) * sg ** 2 * gst).sum(1) * 252)
    cur = (spy_lr.index >= f"{y}-01-01") & upto
    MV[cur] = v[cur[upto]]
MV = MV.reindex(IDX)

LV = LEVELS.reindex(IDX); P_MK = AE.markov_extreme(LEVELS).reindex(IDX)
lv_arr = LV.values; reach = np.full(NDAY, np.nan)
for i in range(NDAY - H):
    if np.isfinite(lv_arr[i]) and lv_arr[i] < 3:
        nxt = lv_arr[i + 1:i + H + 1]
        reach[i] = float(np.nanmax(nxt) >= 3) if np.isfinite(nxt).any() else np.nan
log("chains rebuilt (HMM, MSM, stress)")

# ================================================================ spectral features of SPY (causal)
SF = pd.DataFrame(with_changes(rolling_features(R.values)), index=IDX, columns=ALL_NAMES)
D = pd.DataFrame({"hmm_wild20": HMM_W20, "wild_in20": WILD, "msm_logvol": np.log(MV), "logfvol": np.log(FVOL),
                  "p_mk": P_MK, "reach_extreme": reach, "up": (FWD > 0).astype(float).where(FWD.notna())}, index=IDX).join(SF)
D = D[D.index >= "1998-01-01"]
print("\nSpectral features of SPY, yearly averages (every 5th year):")
print(SF.loc["1998":, ALL_NAMES[:5]].groupby(SF.loc["1998":].index.year).mean().iloc[::5].round(3).to_string())

def walk(tab, cols, target, kind="logit", start=2003, C=0.1):
    """Row 50's walk-forward: refit each January on rows whose 20-day target was complete > 31 days before it."""
    out = pd.Series(np.nan, index=tab.index); base = pd.Series(np.nan, index=tab.index)
    for y in range(start, tab.index[-1].year + 1):
        t0 = pd.Timestamp(f"{y}-01-01")
        tr = tab[(tab.index < t0 - pd.Timedelta(days=31)) & tab[target].notna()]; te = tab.index.year == y
        if len(tr) < 500 or te.sum() == 0 or (kind == "logit" and tr[target].nunique() < 2):
            continue
        X = tr[cols]; med = X.median(); lo, hi = X.quantile(0.01), X.quantile(0.99)
        Xtr = X.fillna(med).fillna(0).clip(lo, hi, axis=1); Xte = tab.loc[te, cols].fillna(med).fillna(0).clip(lo, hi, axis=1)
        if kind == "logit":
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xtr, tr[target])
            out[te] = m.predict_proba(Xte)[:, 1]
        else:
            m = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr, tr[target])
            out[te] = m.predict(Xte)
        base[te] = tr[target].mean()
    return out, base

def score(tab, pred, base, target, kind="logit"):
    """Per period: 'loss' (lower = better: log-loss, or 1 − R² for ridge) and skill vs the past base rate."""
    rows = {}
    for per, (a, b) in PER.items():
        m = period(tab.index, a, b) & pred.notna().values & tab[target].notna().values
        y_ = tab[target].values[m]; p = pred.values[m]; b0 = base.values[m]
        if kind == "logit":
            p = np.clip(p, 1e-4, 1 - 1e-4); b0 = np.clip(b0, 1e-4, 1 - 1e-4)
            ll = -(y_ * np.log(p) + (1 - y_) * np.log(1 - p)).mean(); llb = -(y_ * np.log(b0) + (1 - y_) * np.log(1 - b0)).mean()
            rows[per] = dict(loss=ll, skill_vs_base=1 - ll / llb, n=int(m.sum()))
        else:
            r2 = 1 - ((y_ - p) ** 2).mean() / ((y_ - b0) ** 2).mean()
            rows[per] = dict(loss=1 - r2, skill_vs_base=r2, n=int(m.sum()))
    return rows

TESTS = [("HMM: wild state (4–5) in 20 days", "wild_in20", "logit", ["hmm_wild20"]),
         ("MSM: log volatility of the next 20 days", "logfvol", "ridge", ["msm_logvol"]),
         ("Stress chain: reaches 'extreme' within 20 days", "reach_extreme", "logit", ["p_mk"])]
rng = np.random.default_rng(SEED)
OFFS = rng.integers(252, 2521, N_PLACEBO)
print("\n=== Market chains: chain alone vs chain + Fourier (walk-forward, out of sample) ===")
rows, prow = [], []
for name, tgt, kind, own in TESTS:
    res = {}
    for label, cols in [("chain alone", own), ("chain + Fourier", own + ALL_NAMES), ("Fourier alone", ALL_NAMES)]:
        p, b = walk(D, cols, tgt, kind); res[label] = score(D, p, b, tgt, kind)
        for per, sc in res[label].items():
            rows.append(dict(chain=name, model=label, period=per, **sc))
    for j, off in enumerate(OFFS):                                         # placebo: features shifted in time
        Dp = D.copy(); Dp[ALL_NAMES] = np.roll(D[ALL_NAMES].values, off, axis=0)
        p, b = walk(Dp, own + ALL_NAMES, tgt, kind); sc = score(Dp, p, b, tgt, kind)
        for per in PER:
            prow.append(dict(chain=name, placebo=j, offset_days=int(off), period=per,
                             improvement=res["chain alone"][per]["loss"] - sc[per]["loss"]))
    log(f"{name}: done (+{N_PLACEBO} placebos)")
CH = pd.DataFrame(rows); PL = pd.DataFrame(prow)

# ================================================================ D chain: per-stock 3-state chain, every 5th day
from system_d.data import load_config, load_prices, universe
from system_d.markov import discretize, transition_matrices, UP, DOWN
cfg = load_config(); C, DVOL = load_prices(start=cfg["data"]["start"])
dates = C.index; T, N = C.shape; years = dates.year.values
Rv = np.log(C).diff().values
vol60 = pd.DataFrame(Rv).rolling(60, min_periods=40).std().values
pv = np.full_like(vol60, np.nan); pv[1:] = vol60[:-1]                       # past volatility only
S = discretize(Rv, pv, 0.5); uni = universe(C, DVOL, cfg).values
HD = 5
samp = np.zeros(T, bool); samp[np.arange(300, T - HD - 1, 5)] = True
mask = uni & (S >= 0) & samp[:, None]
mask[:-HD] &= S[HD:] >= 0; mask[-HD:] = False
rt, ri = np.nonzero(mask)
pup = np.full(len(rt), np.nan, np.float32); pdn = np.full(len(rt), np.nan, np.float32)
for y in np.unique(years):
    rows_y = np.where(years == y)[0]; s0 = rows_y[0]
    if s0 < 50:
        continue
    P5 = np.linalg.matrix_power(transition_matrices(S[max(0, s0 - 500):s0]), HD)   # (N × 3 × 3), past 500 days only
    k = np.where(years[rt] == y)[0]
    st = S[rt[k], ri[k]].astype(int)
    pup[k] = P5[ri[k], st, UP]; pdn[k] = P5[ri[k], st, DOWN]
YD = S[rt + HD, ri].astype(int)
log(f"D chain: {len(rt):,} stock-days (every 5th day, liquid universe)")

def stock_spectral(shift_rng=None):
    """Spectral features at each sampled (t, i) from stock i's own past returns; placebo: from day (t − offset) mod T."""
    F = np.full((len(rt), len(ALL_NAMES)), np.nan, np.float32)
    order = np.argsort(ri, kind="stable"); bounds = np.searchsorted(ri[order], np.arange(N + 1))
    for i in range(N):
        k = order[bounds[i]:bounds[i + 1]]
        if len(k) == 0:
            continue
        tt = rt[k]
        if shift_rng is not None:
            tt = (tt - shift_rng.integers(252, 2521)) % T
        need = np.unique(np.r_[tt, tt - 20]); need = need[need >= 0]
        Fi = with_changes(rolling_features(Rv[:, i], rows=need))
        F[k] = Fi[tt]
    return F

def walk_multi(X, ylab, start=2003, C_=0.1, sample=400_000, seed=SEED):
    """Walk-forward multinomial logistic, refit each January on rows complete > 31 days before it. Returns P (n × 3)."""
    Pout = np.full((len(ylab), 3), np.nan)
    dt = dates[rt]; rng_ = np.random.default_rng(seed)
    for y in range(start, years[-1] + 1):
        t0 = pd.Timestamp(f"{y}-01-01")
        tr = np.where((dates[np.minimum(rt + HD, T - 1)] < t0 - pd.Timedelta(days=31)))[0]; te = np.where(dt.year == y)[0]
        if len(tr) < 5000 or len(te) == 0:
            continue
        if len(tr) > sample:
            tr = rng_.choice(tr, sample, replace=False)
        Xtr = X[tr]; med = np.nanmedian(Xtr, 0); med = np.where(np.isfinite(med), med, 0)
        lo, hi = np.nanpercentile(Xtr, 1, 0), np.nanpercentile(Xtr, 99, 0)
        prep = lambda Z: np.clip(np.where(np.isfinite(Z), Z, med), lo, hi)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C_, max_iter=2000)).fit(prep(Xtr), ylab[tr])
        Pout[te] = m.predict_proba(prep(X[te]))
    return Pout

def mloss(P, ylab):
    rows = {}
    for per, (a, b) in PER.items():
        m = period(dates[rt], a, b) & np.isfinite(P).all(1)
        p = np.clip(P[m][np.arange(m.sum()), ylab[m]], 1e-6, 1)
        rows[per] = dict(loss=-np.log(p).mean(), n=int(m.sum()))
    return rows

XC = np.column_stack([pup, pdn])
SFD = stock_spectral()
log("D chain spectral features done")
resD = {}
for label, X in [("chain alone", XC), ("chain + Fourier", np.column_stack([XC, SFD])), ("Fourier alone", SFD)]:
    resD[label] = mloss(walk_multi(X, YD), YD)
    for per, sc in resD[label].items():
        rows.append(dict(chain="D chain: stock's state in 5 days (3-class)", model=label, period=per, **sc))
    log(f"D chain: {label} done")
prng = np.random.default_rng(SEED + 1)
for j in range(N_PLACEBO_D):
    sc = mloss(walk_multi(np.column_stack([XC, stock_spectral(prng)]), YD), YD)
    for per in PER:
        prow.append(dict(chain="D chain: stock's state in 5 days (3-class)", placebo=j, offset_days=-1, period=per,
                         improvement=resD["chain alone"][per]["loss"] - sc[per]["loss"]))
    log(f"D chain placebo {j + 1}/{N_PLACEBO_D} done")
CH = pd.DataFrame(rows); PL = pd.DataFrame(prow)
CH.to_csv("out/v23_fourier_chains.csv", index=False); PL.to_csv("out/v23_fourier_placebo.csv", index=False)
print("\n=== All chains: out-of-sample loss (lower = better; MSM: 1 − R²) ===")
print(CH.round(5).to_string(index=False))

# ================================================================ verdicts
vrows = []
for chain in CH.chain.unique():
    c = CH[CH.chain == chain].set_index(["model", "period"])
    for per in PER:
        imp = c.loc[("chain alone", per), "loss"] - c.loc[("chain + Fourier", per), "loss"]
        q95 = PL[(PL.chain == chain) & (PL.period == per)].improvement.quantile(0.95)
        vrows.append(dict(chain=chain, period=per, improvement=imp, placebo_95th=q95, beats_chain=imp > 0, beats_placebo=imp > q95))
V = pd.DataFrame(vrows)
V["passes_period"] = V.beats_chain & V.beats_placebo
VER = V.groupby("chain").passes_period.all().rename("FOURIER HELPS (both periods)")
V.to_csv("out/v23_fourier_verdicts.csv", index=False)
print("\n=== Verdict per chain (improvement = loss reduction from adding Fourier; must beat 0 AND the placebo's 95th pct) ===")
print(V.round(5).to_string(index=False)); print(); print(VER.to_string())

# ================================================================ reported only: SPY direction
print("\n=== Reported only: SPY up over the next 20 days (row 50 found no direction skill) ===")
own = ["hmm_wild20", "msm_logvol", "p_mk"]; rr_ = []
for label, cols in [("chains", own), ("chains + Fourier", own + ALL_NAMES)]:
    p, b = walk(D, cols, "up")
    for per, sc in score(D, p, b, "up").items():
        rr_.append(dict(model=label, period=per, **sc))
DIR = pd.DataFrame(rr_); DIR.to_csv("out/v23_fourier_direction.csv", index=False)
print(DIR.round(5).to_string(index=False))
log("done")
