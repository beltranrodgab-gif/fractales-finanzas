"""PART 10 — fractal spread distributions, particle models and the Markov chains. TRIALS.md rows 50-52
(rules written before results). Everything is READ from the frozen engine; nothing in it changes.

Sections
  B  particle / thermal models vs real SPY data (tails, clustering, MSD, entropy, first passage)
  A  pattern library: shape + spread-distribution similarity, analog forecasts (G, S, GS, random)
  C  the Markov chains: 6-state HMM, MSM (6 two-state chains), 4-level stress chain — states, transitions,
     reliability, overlap, and whether fractal information improves each chain's own forecast
  D  combined model vs each component (one regularized fit → no double counting)
  E  reliability score, kept separate from directional probability
  F  row 51: System A analogs inside the probability model; row 52: reliability-weighted market tilt
Run: PYTHONPATH=. python fund_v18_fractal.py   (~20 min)
"""
import io, os, glob, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import norm, spearmanr
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import fractal_layer as FLm
from prob_model import FEATS
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
os.makedirs("out", exist_ok=True)

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES, HPS, BASE = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"], NS["HPS"], NS["BASE"]
V5 = NS["V5"]; FR, LEVELS, P_EXT, COMP = V5["FR"], V5["LEVELS"], V5["P_EXT"], V5["COMP"]
AE = NS["AE"]; SECT, hu = g["SECT"], g["hu"]
HP = HPS[(6, "macro")]
r0, *_ = run6(a_key="sector cap", fomc=True, return_parts=True)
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
LP = np.log(SPYD.Close); R = LP.diff(); HLC = (SPYD.High - SPYD.Low) / SPYD.Close
IDX = SPYD.index; NDAY = len(IDX); lpv, rv, hlv = LP.values, R.values, HLC.values
H = 20
FWD = pd.Series(np.r_[lpv[H:] - lpv[:-H], np.full(H, np.nan)], index=IDX)                       # next-20-day log return
FVOL = R[::-1].rolling(H).std()[::-1].shift(-1) * np.sqrt(252)                                   # realized vol of days t+1..t+20
FMIN = pd.Series([np.nan] * NDAY, index=IDX, dtype=float)
FMIN.iloc[:-H] = [lpv[i + 1:i + H + 1].min() - lpv[i] for i in range(NDAY - H)]                  # worst close within 20 days
log(f"SPY {IDX[0].date()} → {IDX[-1].date()}, {NDAY:,} days")

def period(idx, a="2003", b="2012"):
    return (idx >= pd.Timestamp(f"{a}-01-01")) & (idx <= pd.Timestamp(f"{b}-12-31"))
PER = {"2003-2012": ("2003", "2012"), "2013-2026": ("2013", "2026")}

# ================================================================ pattern features (shared by market and System A)
FN = ["logsig", "rel", "exp", "skew", "kurt", "range", "hl", "maxday", "sym", "msd", "acf", "ent"]
EDGES = np.array([-np.inf, -2, -1, -0.5, 0, 0.5, 1, 2, np.inf]); PG = np.diff(norm.cdf(EDGES)); HG = -(PG * np.log(PG)).sum()
LK = np.log(np.arange(1, 6))
def pattern(lp, r, hl, i):
    """Shape (21 z-scored log prices), sorted standardized returns (20), 12 spread features — data up to day i only."""
    if i < 252:
        return None
    w = r[i - 19:i + 1]; s = w.std(ddof=1); path = lp[i - 20:i + 1]; ps = path.std()
    w60 = r[i - 59:i + 1]; s60 = w60.std(ddof=1); s252 = r[i - 251:i + 1].std(ddof=1)
    if not (np.isfinite(s) and s > 0 and ps > 0 and np.isfinite(s252) and s252 > 0 and np.isfinite(w60).all()):
        return None
    z = (w - w.mean()) / s
    cs = np.r_[0, np.cumsum(w60)]; msd = [np.var(cs[k:] - cs[:-k]) for k in range(1, 6)]
    a = np.abs(w60); acf = np.corrcoef(a[1:], a[:-1])[0, 1] if a.std() > 0 else 0.0
    p = np.histogram((w60 - w60.mean()) / s60, EDGES)[0] / 60.0; p = p[p > 0]
    cum = path - path[0]; hlw = hl[i - 19:i + 1]
    feats = [np.log(s), np.log(s / s252), np.log(max(w[10:].std(ddof=1), 1e-9) / max(w[:10].std(ddof=1), 1e-9)),
             (z ** 3).mean(), np.clip((z ** 4).mean() - 3, -2, 10), (cum.max() - cum.min()) / (s * np.sqrt(20)),
             np.log(max(np.nanmean(hlw), 1e-9) / s), np.abs(w).max() / s, w.mean() / np.abs(w).mean(),
             np.polyfit(LK, np.log(np.maximum(msd, 1e-12)), 1)[0], acf, -(p * np.log(p)).sum() - HG]
    return (path - path.mean()) / ps, np.sort(z), np.array(feats)

def knn(qs, qr, qf, cs, cr, cf, K=50):
    """Nearest neighbours by shape (G), spread distribution (S) and both (GS). Returns indices and distances."""
    mu, sd = cf.mean(0), cf.std(0) + 1e-9
    dg = 1 - qs @ cs.T / qs.shape[1]
    dw = cdist(qr, cr, "cityblock") / qr.shape[1]
    df = cdist((qf - mu) / sd, (cf - mu) / sd)
    sub = lambda d: np.median(d.ravel()[::7]) + 1e-12
    ds = 0.5 * dw / sub(dw) + 0.5 * df / sub(df)
    dgs = 0.5 * dg / sub(dg) + 0.5 * ds / sub(ds)
    k = min(K, cs.shape[0])
    pick = lambda d: np.argpartition(d, k - 1, axis=1)[:, :k]
    return dict(G=pick(dg), S=pick(ds), GS=pick(dgs)), dg, ds, dgs

# ================================================================ B  particle / thermal models vs real data
r_ = R.dropna()
sig_loc = r_.rolling(20).std().shift(1)
B1 = {"kurtosis of daily returns (Gaussian = 0)": r_.kurt(),
      "kurtosis after dividing by the past 20-day volatility": (r_ / sig_loc).dropna().kurt(),
      "left tail index alpha (Hill, worst 5%; Gaussian ≈ very large, ≤ 3 = wild)": FLm.hill_tail(r_.values, 0.05)}
ks = np.array([1, 2, 5, 10, 20, 40, 60])
msd = np.array([LP.diff(k).iloc[::k].var() for k in ks])
B1["MSD exponent (Brownian = 1; < 1 snaps back, > 1 trends)"] = np.polyfit(np.log(ks), np.log(msd), 1)[0]
for lag in [1, 5, 20, 60, 120]:
    B1[f"autocorrelation of |return| at lag {lag} (Brownian = 0)"] = r_.abs().autocorr(lag)
    if lag in (1, 20):
        B1[f"autocorrelation of return at lag {lag}"] = r_.autocorr(lag)
def ent(x):
    p = np.histogram(x, EDGES)[0] / len(x); p = p[p > 0]; return -(p * np.log(p)).sum() - HG
B1["entropy vs Gaussian, scaled by whole-history σ (0 = Gaussian)"] = ent(((r_ - r_.mean()) / r_.std()).values)
B1["entropy vs Gaussian, scaled by past 20-day σ"] = ent(((r_ - r_.mean()) / sig_loc).dropna().values)
print("\n=== B1  Is SPY a Brownian particle? ===")
for k, v in B1.items():
    print(f"  {k:78s} {v:8.3f}")
pd.Series(B1).to_csv("out/v18_B1_particle_facts.csv")

# first passage: P(close falls 5% below today within 20 days)
bar = -np.log(0.95)
EV = (FMIN <= -bar).astype(float).where(FMIN.notna())
sig_const = R.expanding(500).std()
sig_roll = R.rolling(20).std()
sig_msm = (FR.msm_vol / np.sqrt(252)).reindex(IDX)
# HMM-switching diffusion: per-state variance from the year's model (training days only), forward-mixed over 20 days
PRH = pd.concat([HP[y][0][lambda d, y=y: d.index.year == y] for y in sorted(HP)]).reindex(IDX)
HMM_V = pd.Series(np.nan, index=IDX); HMM_MU = pd.Series(np.nan, index=IDX)
STATE_SIG = {}
for y in sorted(HP):
    pr, A = HP[y]; pr = pr.reindex(IDX).dropna(); tr = pr[pr.index < f"{y}-01-01"]; rr = R.reindex(tr.index).fillna(0).values
    w = tr.values; v_k = (w * rr[:, None] ** 2).sum(0) / w.sum(0); m_k = (w * rr[:, None]).sum(0) / w.sum(0)
    STATE_SIG[y] = np.sqrt(v_k * 252)
    cur = pr[pr.index.year == y].values
    Ah = [np.linalg.matrix_power(A, h) for h in range(1, H + 1)]
    fv = np.mean([cur @ a @ v_k for a in Ah], axis=0); fm = np.sum([cur @ a @ m_k for a in Ah], axis=0)
    ix = pr.index[pr.index.year == y]; HMM_V[ix] = fv; HMM_MU[ix] = fm
sig_hmm = np.sqrt(HMM_V)
bm = lambda s: pd.Series(2 * norm.cdf(-bar / (s * np.sqrt(H))), index=s.index)
# fat-tailed empirical: past standardized 20-day worst paths (completed before the year starts), scaled by today's σ
std_min = (FMIN / sig_roll)
EMP = pd.Series(np.nan, index=IDX)
for y in range(1996, IDX[-1].year + 1):
    lib = np.sort(std_min[IDX < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=40)].dropna().values)
    cur = IDX.year == y
    EMP[cur] = np.searchsorted(lib, (-bar / sig_roll[cur]).values, side="right") / len(lib)
FP = pd.DataFrame({"Brownian, constant σ": bm(sig_const), "Brownian, last-20-day σ": bm(sig_roll),
                   "Brownian, σ from the 6-state HMM": bm(sig_hmm), "Brownian, σ from MSM": bm(sig_msm),
                   "fat-tailed empirical (scaled by σ)": EMP})
rows = []
for per, (a, b) in {"2001-2012": ("2001", "2012"), "2013-2026": ("2013", "2026")}.items():
    m = period(IDX, a, b) & EV.notna().values & FP.notna().all(1).values
    y_ = EV[m].values
    for c in FP:
        p = FP[c][m].clip(1e-4, 1 - 1e-4).values
        rows.append(dict(period=per, model=c, event_rate=y_.mean(), mean_pred=p.mean(), brier=((p - y_) ** 2).mean(),
                         logloss=-(y_ * np.log(p) + (1 - y_) * np.log(1 - p)).mean(), auc=roc_auc_score(y_, p)))
B2 = pd.DataFrame(rows); B2.to_csv("out/v18_B2_first_passage.csv", index=False)
print("\n=== B2  First passage: chance SPY closes 5% below today within 20 days — which particle model predicts it? ===")
print(B2.round(4).to_string(index=False))
log("B done")

# ================================================================ A  market pattern library + analog search
SH, SO, FT, OK = np.zeros((NDAY, 21)), np.zeros((NDAY, 20)), np.zeros((NDAY, 12)), np.zeros(NDAY, bool)
for i in range(NDAY):
    p = pattern(lpv, rv, hlv, i)
    if p is not None:
        SH[i], SO[i], FT[i], OK[i] = p[0], p[1], p[2], True
STATE = PRH.values.argmax(1).astype(float); STATE[np.isnan(PRH.values).any(1)] = np.nan
fwd, fvol = FWD.values, FVOL.values
qstart = IDX.get_indexer([pd.Timestamp("1998-01-02")], method="bfill")[0]
VAR = ["G", "S", "GS", "RAND"]
AN = {f"{v}_{s}": np.full(NDAY, np.nan) for v in VAR for s in ["mean", "pup", "sd", "vol"]}
for c in ["n_match", "geo_sim", "spread_sim", "pup_calm", "pup_wild"]:
    AN[c] = np.full(NDAY, np.nan)
rng = np.random.default_rng(0)
months = pd.Series(np.arange(NDAY), index=IDX)[qstart:].groupby([IDX[qstart:].year, IDX[qstart:].month])
for _, grp in months:
    q = grp.values; q = q[OK[q]]
    if len(q) == 0:
        continue
    cand = np.where(OK[:q[0] - H])[0]                                       # outcome complete before the month starts
    nb, dg, ds, dgs = knn(SH[q], SO[q], FT[q], SH[cand], SO[cand], FT[cand])
    nb["RAND"] = np.array([rng.choice(len(cand), 50, replace=False) for _ in q])
    for v in VAR:
        o = fwd[cand][nb[v]]; vo = fvol[cand][nb[v]]
        AN[f"{v}_mean"][q] = o.mean(1); AN[f"{v}_pup"][q] = (o > 0).mean(1); AN[f"{v}_sd"][q] = o.std(1); AN[f"{v}_vol"][q] = vo.mean(1)
    thr = np.quantile(dgs.ravel()[::5], 0.05)
    AN["n_match"][q] = (dgs < thr).mean(1)
    rows_ = np.arange(len(q))[:, None]
    AN["geo_sim"][q] = 1 - dg[rows_, nb["GS"]].mean(1); AN["spread_sim"][q] = -ds[rows_, nb["GS"]].mean(1)
    st_ = STATE[cand][nb["GS"]]; o = fwd[cand][nb["GS"]]
    for name, msk in [("pup_calm", st_ <= 2), ("pup_wild", st_ >= 3)]:
        cnt = msk.sum(1); AN[name][q] = np.where(cnt >= 5, ((o > 0) & msk).sum(1) / np.maximum(cnt, 1), np.nan)
AN = pd.DataFrame(AN, index=IDX)
log("A analog search done")

def ic(pred, y, idx_mask):
    m = idx_mask & np.isfinite(pred) & np.isfinite(y)
    if m.sum() < 50:
        return np.nan, np.nan
    full = spearmanr(pred[m], y[m])[0]
    ii = np.where(m)[0][::H]                                                # non-overlapping for the t-stat
    sub = spearmanr(pred[ii], y[ii])[0]
    return full, sub * np.sqrt(len(ii) - 2) / np.sqrt(max(1 - sub ** 2, 1e-9))
rows = []
for per, (a, b) in {"2002-2012": ("2002", "2012"), "2013-2026": ("2013", "2026")}.items():
    m = period(IDX, a, b)
    for v in VAR:
        icr, tr_ = ic(AN[f"{v}_mean"].values, fwd, m); icv, tv = ic(AN[f"{v}_vol"].values, fvol, m)
        mm = m & np.isfinite(AN[f"{v}_mean"].values) & np.isfinite(fwd)
        rows.append(dict(period=per, analogs=v, IC_return=icr, t_return=tr_, IC_vol=icv, t_vol=tv,
                         outcome_spread=AN[f"{v}_sd"].values[mm].mean(),
                         abs_err_return=np.abs(AN[f"{v}_mean"].values[mm] - fwd[mm]).mean(),
                         abs_err_logvol=np.nanmean(np.abs(np.log(AN[f"{v}_vol"].values[mm]) - np.log(fvol[mm])))))
    icn, tn = ic(-sig_roll.values, -fvol, m)                                # naive volatility forecast for reference
    rows.append(dict(period=per, analogs="(naive: last-20-day σ)", IC_vol=spearmanr(sig_roll.values[m & np.isfinite(fvol) & np.isfinite(sig_roll.values)], fvol[m & np.isfinite(fvol) & np.isfinite(sig_roll.values)])[0]))
A1 = pd.DataFrame(rows); A1.to_csv("out/v18_A_analogs.csv", index=False)
print("\n=== A  SPY analogs: shape only (G), spread distribution only (S), both (GS), random (RAND) ===")
print("    IC = rank correlation of the analog forecast with what happened next (t from non-overlapping 20-day steps)")
print(A1.round(4).to_string(index=False))

# ================================================================ C  the Markov chains
print("\n=== C1  Chain 1: the frozen 6-state HMM (one chain with six states) ===")
cols = g["FEAT_MACRO"].columns.tolist(); HS = g["HMM_STORE"]
p26 = HS[(6, tuple(cols), 2026)]
means = pd.DataFrame(p26["means"] * p26["sd"].values + p26["mu"].values, columns=cols)
A26 = p26["trans"]; dur = 1 / (1 - np.diag(A26))
ev, evec = np.linalg.eig(A26.T); stat = np.real(evec[:, np.argmin(np.abs(ev - 1))]); stat = stat / stat.sum()
C1 = means.assign(stay_prob=np.diag(A26), expected_days=dur, stationary_share=stat,
                  share_2026=pd.Series(PRH.loc["2026"].values.argmax(1)).value_counts(normalize=True).reindex(range(6)).fillna(0).values,
                  spy_vol_in_state_pct=STATE_SIG[2026] * 100)
print("2026 model — state means (raw units: r5 = 5-day return, v20 = 20-day vol, lvix = log VIX, d200 = distance from 200-day avg,")
print("curve = 10y−3m, credit = credit change), persistence and SPY volatility in each state:")
print(C1.round(3).to_string())
print("2026 transition matrix (row = today, column = tomorrow):"); print(pd.DataFrame(A26).round(3).to_string())
osc = {y: [(i, int(np.argmax(HP[y][1][i]))) for i in range(6) if HP[y][1][i].max() > 0.5 and np.argmax(HP[y][1][i]) != i] for y in sorted(HP)}
print("years where a state mostly jumps to ANOTHER state the next day (flip-flop pairs):",
      {y: v for y, v in osc.items() if v})
# reliability: forecast tomorrow's / 20 days' filtered distribution
rows = []
for per, (a, b) in {"2001-2012": ("2001", "2012"), "2013-2026": ("2013", "2026")}.items():
    acc = {k: [] for k in ["1d chain", "1d persistence", "1d stationary", "20d chain", "20d persistence", "20d stationary"]}
    for y in range(int(a), int(b) + 1):
        if y not in HP:
            continue
        pr, A = HP[y]; P_ = pr[pr.index.year == y].values
        ev, evec = np.linalg.eig(A.T); st0 = np.real(evec[:, np.argmin(np.abs(ev - 1))]); st0 = st0 / st0.sum()
        ce = lambda tgt, fc: -(tgt * np.log(np.clip(fc, 1e-6, 1))).sum(1)
        A20 = np.linalg.matrix_power(A, 20)
        acc["1d chain"] += list(ce(P_[1:], P_[:-1] @ A)); acc["1d persistence"] += list(ce(P_[1:], 0.98 * P_[:-1] + 0.02 / 6))
        acc["1d stationary"] += list(ce(P_[1:], np.tile(st0, (len(P_) - 1, 1))))
        acc["20d chain"] += list(ce(P_[20:], P_[:-20] @ A20)); acc["20d persistence"] += list(ce(P_[20:], 0.98 * P_[:-20] + 0.02 / 6))
        acc["20d stationary"] += list(ce(P_[20:], np.tile(st0, (len(P_) - 20, 1))))
    st = pd.Series(STATE, index=IDX)[period(IDX, a, b)]
    fv_ = pd.Series(fvol, index=IDX)[st.index]; fr_ = FWD[st.index]
    rows.append(dict(period=per, **{f"cross-entropy {k}": np.mean(v) for k, v in acc.items()},
                     state_vs_next20_vol_rankcorr=spearmanr(st.values, fv_.values, nan_policy="omit")[0],
                     state_vs_next20_return_rankcorr=spearmanr(st.values, fr_.values, nan_policy="omit")[0]))
C1R = pd.DataFrame(rows); C1R.to_csv("out/v18_C1_hmm_reliability.csv", index=False)
print("Reliability (lower cross-entropy = better forecast of the filtered state; persistence = 'tomorrow like today'):")
print(C1R.round(3).T.to_string())
by_state = []
for per, (a, b) in {"2001-2012": ("2001", "2012"), "2013-2026": ("2013", "2026")}.items():
    m = period(IDX, a, b)
    d = pd.DataFrame({"state": STATE[m], "fvol": fvol[m], "fwd": fwd[m]}).dropna()
    t_ = d.groupby("state").agg(days=("fvol", "size"), next20_vol=("fvol", "mean"), next20_ret=("fwd", "mean"),
                                 next20_up=("fwd", lambda x: (x > 0).mean()))
    by_state.append(t_.assign(period=per))
BS = pd.concat(by_state); BS.to_csv("out/v18_C1_by_state.csv")
print("What happened in the next 20 days, by today's most-likely state:"); print(BS.round(3).to_string())

# Chains 2–7: the MSM's six two-state chains (re-fitted exactly like fractal_layer.msm_walkforward, read only)
print("\n=== C2  The MSM's six two-state Markov chains (fractal volatility: σ·sqrt(M1·…·M6)) ===")
spy_lr = np.log(g["E"]["SPY"]).diff().dropna()
retm = spy_lr.dropna(); rr = (retm - retm.mean()).values
MARG = pd.DataFrame(np.nan, index=retm.index, columns=[f"M{i}" for i in range(1, 7)])
MV = pd.Series(np.nan, index=retm.index); PAR = {}
bits = np.array([[(s >> i) & 1 for i in range(FLm.K)] for s in range(2 ** FLm.K)], bool)
for y in range(2000, retm.index[-1].year + 1):
    past = retm.index < f"{y}-01-01"
    if past.sum() < 750:
        continue
    m0, b_, gk, sg = FLm.msm_fit(rr[past]); gam = FLm._gammas(gk, b_)
    P = FLm._transition(gam); gst = FLm._states(m0)
    upto = retm.index <= f"{y}-12-31"
    _, pi = FLm._filter(rr[upto], sg ** 2 * gst, P, np.full(2 ** FLm.K, 1 / 2 ** FLm.K))
    fwd_ = pi @ np.linalg.matrix_power(P, 20); v = np.sqrt((fwd_ * sg ** 2 * gst).sum(1) * 252)
    cur = (retm.index >= f"{y}-01-01") & upto
    MV[cur] = v[cur[upto]]
    for i in range(FLm.K):
        MARG.iloc[np.where(cur)[0], i] = pi[cur[upto]][:, bits[:, i]].sum(1)
    PAR[y] = dict(m0=m0, b=b_, gamma_fast=gk, sigma_yr=sg * np.sqrt(252), **{f"days_M{i + 1}": 2 / gam[i] for i in range(FLm.K)})
chk = (MV - FR.msm_vol.reindex(MV.index)).abs().max()
print(f"re-fit reproduces the engine's MSM volatility exactly: max difference {chk:.2e}")
PARd = pd.DataFrame(PAR).T; PARd.to_csv("out/v18_C2_msm_params.csv")
print("parameters by year (days_Mi = average days before chain i switches; M1 slowest … M6 fastest):")
print(PARd.iloc[::5].round(3).to_string()); print(PARd.tail(1).round(3).to_string(header=False))
MARG = MARG.reindex(IDX); MV = MV.reindex(IDX)
print("correlation between the six chains' filtered 'high' probabilities (independent in the model, but are they in practice?):")
print(MARG.loc["2001":].corr().round(2).to_string())
rows = []
for per, (a, b) in {"2001-2012": ("2001", "2012"), "2013-2026": ("2013", "2026")}.items():
    m = period(IDX, a, b) & np.isfinite(fvol) & MV.notna().values & np.isfinite(sig_roll.values) & np.isfinite(sig_hmm.values)
    for name, fc in [("MSM (six chains)", MV.values), ("last-20-day σ", sig_roll.values * np.sqrt(252)), ("6-state HMM σ", sig_hmm.values * np.sqrt(252))]:
        x, y_ = np.log(fc[m]), np.log(fvol[m]); bb = np.polyfit(x, y_, 1); res = y_ - np.polyval(bb, x)
        rows.append(dict(period=per, forecast=name, rank_corr=spearmanr(fc[m], fvol[m])[0], R2_log=1 - res.var() / y_.var(),
                         QLIKE=np.mean(fvol[m] ** 2 / fc[m] ** 2 - np.log(fvol[m] ** 2 / fc[m] ** 2) - 1)))
C2R = pd.DataFrame(rows); C2R.to_csv("out/v18_C2_vol_reliability.csv", index=False)
print("Reliability of next-20-day volatility forecasts (QLIKE lower = better):"); print(C2R.round(4).to_string(index=False))

print("\n=== C3  The 4-level stress chain (low / normal / high / extreme) ===")
LV = LEVELS.reindex(IDX); P_MK = AE.markov_extreme(LEVELS).reindex(IDX)
lvv = LV.dropna().astype(int); Cm = np.ones((4, 4)); np.add.at(Cm, (lvv.values[:-1], lvv.values[1:]), 1)
print("transition matrix, all years (row = today):"); print(pd.DataFrame(Cm / Cm.sum(1, keepdims=True), index=["low", "normal", "high", "extreme"],
                                                                      columns=["low", "normal", "high", "extreme"]).round(3).to_string())
lv_arr = LV.values; reach = np.full(NDAY, np.nan)
for i in range(NDAY - H):
    if np.isfinite(lv_arr[i]) and lv_arr[i] < 3:
        nxt = lv_arr[i + 1:i + H + 1]
        reach[i] = float(np.nanmax(nxt) >= 3) if np.isfinite(nxt).any() else np.nan
rows = []
for per, (a, b) in {"2004-2012": ("2004", "2012"), "2013-2026": ("2013", "2026")}.items():
    m = period(IDX, a, b) & np.isfinite(reach) & P_MK.notna().values
    y_ = reach[m]; p = P_MK.values[m].clip(1e-4, 1 - 1e-4)
    base = np.full(m.sum(), np.nanmean(reach[(IDX < pd.Timestamp(f"{a}-01-01")) & np.isfinite(reach)])).clip(1e-4, 1 - 1e-4)
    rows.append(dict(period=per, event_rate=y_.mean(), chain_mean_pred=p.mean(), brier_chain=((p - y_) ** 2).mean(),
                     brier_base_rate=((base - y_) ** 2).mean(), auc_chain=roc_auc_score(y_, p)))
C3R = pd.DataFrame(rows); C3R.to_csv("out/v18_C3_stress_reliability.csv", index=False)
print("Reliability: P(stress reaches 'extreme' within 20 days):"); print(C3R.round(4).to_string(index=False))

# ---------------------------------------------------------------- C4 overlap: are the chains independent?
print("\n=== C4  Overlap: independent, complementary or the same information? ===")
OV = pd.DataFrame({"HMM wild-state prob (4–5)": PRH[[4, 5]].sum(1), "HMM expected state": (PRH.values * np.arange(6)).sum(1),
                   "MSM vol forecast": MV, "MSM P(top-vol regime)": FR.msm_p_hi.reindex(IDX),
                   "stress level": LV, "stress chain P(extreme)": P_MK}, index=IDX).loc["2002":]
OV = OV.join(MARG.loc["2002":])
CR = OV.corr(method="spearman"); CR.to_csv("out/v18_C4_overlap.csv")
print(CR.round(2).to_string())
def eff_n(c):
    lam = np.clip(np.linalg.eigvalsh(c.values), 0, None); return lam.sum() ** 2 / (lam ** 2).sum()
main = ["HMM wild-state prob (4–5)", "MSM vol forecast", "MSM P(top-vol regime)", "stress level"]
print(f"effective number of independent signals: 3 chain families → {eff_n(OV[main].corr('spearman')):.2f}; "
      f"the MSM's 6 chains → {eff_n(MARG.loc['2002':].corr('spearman')):.2f}; all {OV.shape[1]} readings → {eff_n(CR):.2f}")
# agreement ≠ independent confirmations
dang = pd.DataFrame({"HMM": OV["HMM wild-state prob (4–5)"] > 0.5,
                     "MSM": OV["MSM vol forecast"] > OV["MSM vol forecast"].expanding(250).quantile(0.8).shift(1),
                     "stress": OV["stress level"] >= 2})
evt = (FMIN.reindex(OV.index) <= np.log(0.95)).astype(float).where(FMIN.reindex(OV.index).notna())
rows = []
for per, (a, b) in {"2002-2012": ("2002", "2012"), "2013-2026": ("2013", "2026")}.items():
    m = period(OV.index, a, b) & evt.notna().values
    d, e = dang[m], evt[m]; prior = e.mean(); lr = {}
    for c in d:
        lr[c] = (d[c][e == 1].mean() + 1e-9) / (d[c][e == 0].mean() + 1e-9), ((1 - d[c][e == 1].mean()) + 1e-9) / ((1 - d[c][e == 0].mean()) + 1e-9)
    k = d.sum(1)
    for n in range(4):
        mm = k == n
        if mm.sum() == 0:
            continue
        odds = prior / (1 - prior) * np.mean([np.prod([lr[c][0] if row[c] else lr[c][1] for c in d]) for _, row in d[mm].iterrows()])
        rows.append(dict(period=per, chains_saying_danger=n, days=int(mm.sum()), real_rate_5pct_drop=e[mm].mean(),
                         naive_independent_estimate=odds / (1 + odds)))
AG = pd.DataFrame(rows); AG.to_csv("out/v18_C4_agreement.csv", index=False)
print("When k chain families say 'danger': real chance of a 5% drop within 20 days vs what treating them as independent says:")
print(AG.round(3).to_string(index=False))
log("C1-C4 done")

# ---------------------------------------------------------------- shared daily feature table
hurst = (0.5 * np.log(LP.diff(10).rolling(100).var() / (10 * R.rolling(100).var())) / np.log(10) + 0.5).clip(0, 1)
D = pd.DataFrame(FT, index=IDX, columns=FN).where(pd.Series(OK, index=IDX), np.nan)
D = D.join(AN)
D["hurst"] = hurst; D["mf_width"] = FR.mf_width.reindex(IDX); D["tail"] = FR.tail_mkt.reindex(IDX)
for c in ["hurst", "mf_width", "tail"]:
    D[f"{c}_chg20"] = D[c] - D[c].shift(20)
HMM_W20 = pd.Series(np.nan, index=IDX)
for y in sorted(HP):
    pr, A = HP[y]; ix = pr.index[pr.index.year == y]
    HMM_W20[ix] = (pr.loc[ix].values @ np.linalg.matrix_power(A, 20))[:, 4:].sum(1)
D["hmm_exp_ret20"] = HMM_MU; D["hmm_wild20"] = HMM_W20; D["msm_logvol"] = np.log(MV); D["msm_p_hi"] = FR.msm_p_hi.reindex(IDX)
D["stress_level"] = LV; D["p_mk"] = P_MK
D["up"] = (FWD > 0).astype(float).where(FWD.notna()); D["fwd"] = FWD; D["logfvol"] = np.log(FVOL)
WILD = pd.Series(np.nan, index=IDX)                                         # most-likely state ≥ 4 twenty days later (same model year)
for y in sorted(HP):
    pr = HP[y][0]; pr = pr[pr.index.year == y]; s = pr.values.argmax(1) >= 4
    WILD[pr.index[:-20]] = s[20:].astype(float)
D["wild_in20"] = WILD; D["reach_extreme"] = reach
D = D[D.index >= "1998-01-01"]
FRACT = FN + ["GS_mean", "GS_pup", "GS_vol", "S_vol", "hurst", "mf_width", "tail", "hurst_chg20", "mf_width_chg20", "tail_chg20"]

def walk(cols, target, kind="logit", start=2003, C=0.1):
    """Walk-forward each January on rows whose 20-day target was complete before it. Returns OOS predictions + base."""
    out = pd.Series(np.nan, index=D.index); base = pd.Series(np.nan, index=D.index)
    for y in range(start, D.index[-1].year + 1):
        t0 = pd.Timestamp(f"{y}-01-01")
        tr = D[(D.index < t0 - pd.Timedelta(days=31)) & D[target].notna()]; te = D.index.year == y
        if len(tr) < 500 or te.sum() == 0 or (kind == "logit" and tr[target].nunique() < 2):
            continue
        X = tr[cols]; med = X.median(); lo, hi = X.quantile(0.01), X.quantile(0.99)
        Xtr = X.fillna(med).fillna(0).clip(lo, hi, axis=1); Xte = D.loc[te, cols].fillna(med).fillna(0).clip(lo, hi, axis=1)
        if kind == "logit":
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xtr, tr[target])
            out[te] = m.predict_proba(Xte)[:, 1]; base[te] = tr[target].mean()
        else:
            m = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr, tr[target])
            out[te] = m.predict(Xte); base[te] = tr[target].mean()
    return out, base

def score(pred, base, target, kind="logit"):
    rows = {}
    for per, (a, b) in PER.items():
        m = period(D.index, a, b) & pred.notna().values & D[target].notna().values
        y_ = D[target].values[m]; p = pred.values[m]; b0 = base.values[m]
        if kind == "logit":
            p = np.clip(p, 1e-4, 1 - 1e-4); b0 = np.clip(b0, 1e-4, 1 - 1e-4)
            ll = -(y_ * np.log(p) + (1 - y_) * np.log(1 - p)).mean(); llb = -(y_ * np.log(b0) + (1 - y_) * np.log(1 - b0)).mean()
            rows[per] = dict(logloss=ll, skill_vs_base=1 - ll / llb, auc=roc_auc_score(y_, p) if 0 < y_.mean() < 1 else np.nan)
        else:
            rows[per] = dict(R2_oos=1 - ((y_ - p) ** 2).mean() / ((y_ - b0) ** 2).mean(), rank_corr=spearmanr(p, y_)[0])
    return rows

# ---------------------------------------------------------------- C5 does fractal information improve each chain's own forecast?
print("\n=== C5  Does fractal information improve each chain's own forecast? (walk-forward, out of sample) ===")
tests = [("HMM: in a wild state (4–5) in 20 days", "wild_in20", "logit", ["hmm_wild20"]),
         ("MSM: log volatility of the next 20 days", "logfvol", "ridge", ["msm_logvol"]),
         ("Stress chain: reaches 'extreme' within 20 days", "reach_extreme", "logit", ["p_mk"])]
rows = []
for name, tgt, kind, own in tests:
    for label, cols_ in [("chain alone", own), ("chain + fractal", own + FRACT), ("fractal alone", FRACT)]:
        p, b = walk(cols_, tgt, kind)
        for per, sc in score(p, b, tgt, kind).items():
            rows.append(dict(chain=name, model=label, period=per, **sc))
C5 = pd.DataFrame(rows); C5.to_csv("out/v18_C5_fractal_improves_chains.csv", index=False)
print(C5.round(4).to_string(index=False))
log("C5 done")

# ================================================================ D combined model vs each component
print("\n=== D  Direction of SPY over the next 20 days: combined model vs each component (out-of-sample) ===")
BLK = {"geometric analogs (G)": ["G_mean", "G_pup"], "spread analogs (S)": ["S_mean", "S_pup"],
       "shape+spread analogs (GS)": ["GS_mean", "GS_pup"],
       "particle traits": ["logsig", "rel", "kurt", "maxday", "msd", "acf", "ent"],
       "fractal state now + 20 days ago": ["hurst", "mf_width", "tail", "hurst_chg20", "mf_width_chg20", "tail_chg20"],
       "Markov chains (HMM, MSM, stress)": ["hmm_exp_ret20", "hmm_wild20", "msm_logvol", "msm_p_hi", "stress_level", "p_mk"]}
BLK["chains + all fractal"] = sorted(set(sum(BLK.values(), [])))
BLK["ALL (combined)"] = BLK["chains + all fractal"]
rows, PRED = [], {}
for name, cols_ in BLK.items():
    if name == "chains + all fractal":
        continue
    p, b = walk(cols_, "up"); PRED[name] = (p, b)
    for per, sc in score(p, b, "up").items():
        m = period(D.index, *PER[per]) & p.notna().values & D.fwd.notna().values
        icv = spearmanr(p.values[m], D.fwd.values[m])[0]
        rows.append(dict(model=name, period=per, **sc, IC_with_return=icv))
DD = pd.DataFrame(rows); DD.to_csv("out/v18_D_direction.csv", index=False)
print("skill_vs_base > 0 means better than always predicting the past up-rate:"); print(DD.round(4).to_string(index=False))
rows = []
for name, cols_ in [("Markov chains", BLK["Markov chains (HMM, MSM, stress)"]), ("spread analogs (S vol)", ["S_vol"]),
                    ("shape analogs (G vol)", ["G_vol"]), ("particle traits", BLK["particle traits"]),
                    ("ALL (combined)", BLK["ALL (combined)"] + ["G_vol", "S_vol"])]:
    p, b = walk(cols_, "logfvol", "ridge")
    for per, sc in score(p, b, "logfvol", "ridge").items():
        rows.append(dict(model=name, period=per, **sc))
DV = pd.DataFrame(rows); DV.to_csv("out/v18_D_volatility.csv", index=False)
print("\nSize of the next 20 days' moves (log volatility), out-of-sample R²:"); print(DV.round(4).to_string(index=False))
pc = pd.DataFrame({k: v[0] for k, v in PRED.items()}).loc["2003":]
print("\ncorrelation between the components' predictions (high = the same information counted twice):")
print(pc.corr().round(2).to_string())
log("D done")

# ================================================================ E reliability score (separate from direction)
print("\n=== E  Reliability score vs directional probability ===")
base_mean = FWD.expanding(500).mean().shift(H)
call_dir = np.sign(D.GS_mean - base_mean.reindex(D.index))
real_dir = np.sign(D.fwd - base_mean.reindex(D.index))
hit = (call_dir == real_dir).astype(float).where(D.fwd.notna() & D.GS_mean.notna())
oos = hit.shift(H).rolling(250, min_periods=120).mean()                       # only outcomes known by day t
markov_agree = (np.sign(D.hmm_exp_ret20 - D.hmm_exp_ret20.expanding(250).mean().shift(1)) == call_dir).astype(float).where(D.hmm_exp_ret20.notna())
regime = 1 - (D.pup_calm - D.pup_wild).abs()
comp = pd.DataFrame({"match count": D.n_match, "shape similarity": D.geo_sim, "spread similarity": D.spread_sim,
                     "outcome consistency": (2 * D.GS_pup - 1).abs(), "Markov agreement": markov_agree,
                     "regime stability": regime.fillna(0.5), "past out-of-sample record": oos})
pct = comp.apply(lambda s: s.expanding(250).rank(pct=True))
REL = pct.mean(axis=1, skipna=True)
D["REL"] = REL; D["p_all"] = PRED["ALL (combined)"][0]; D["base_all"] = PRED["ALL (combined)"][1]
rows = []
for per, (a, b) in PER.items():
    m = period(D.index, a, b) & D.REL.notna().values & hit.notna().values & D.p_all.notna().values
    d = D[m].assign(hit=hit[m], q=lambda x: pd.qcut(x.REL, 5, labels=[1, 2, 3, 4, 5]),
                    hit_all=lambda x: (np.sign(x.p_all - x.base_all) == real_dir[m]).astype(float))
    t_ = d.groupby("q", observed=True).agg(days=("hit", "size"), GS_call_accuracy=("hit", "mean"), combined_call_accuracy=("hit_all", "mean"),
                                            always_up_accuracy=("up", "mean"), abs_err_return=("fwd", lambda x: np.nan),
                                            P_up_avg=("p_all", "mean"))
    t_["abs_err_return"] = d.assign(e=(d.GS_mean - d.fwd).abs()).groupby("q", observed=True).e.mean()
    t_["abs_err_logvol"] = d.assign(e=(np.log(d.GS_vol) - d.logfvol).abs()).groupby("q", observed=True).e.mean()
    rows.append(t_.assign(period=per))
ER = pd.concat(rows); ER.to_csv("out/v18_E_reliability.csv")
print("by reliability fifth (5 = most reliable). Call = 'next 20 days above/below the usual drift':"); print(ER.round(3).to_string())
print(f"correlation of reliability with directional probability: {D.REL.corr(D.p_all):.2f}; "
      f"with |P − base|: {D.REL.corr((D.p_all - D.base_all).abs()):.2f}")
print("component correlations:"); print(pct.loc["2003":].corr().round(2).to_string())
log("E done")

# ================================================================ F row 52: reliability-weighted market tilt
mt = (1 + 0.2 * np.tanh(10 * (D.p_all - D.base_all)) * D.REL).reindex(DATES).fillna(1.0)
mt = mt.shift(1).fillna(1.0)                                                # decided at yesterday's close
r52 = RF + mt * (r0 - RF) - 0.0001 * mt.diff().abs().fillna(0)

# ================================================================ F row 51: System A analogs in the probability model
SC = pd.read_pickle("data_cache/v7_scores.pkl")
SA = g["SA"].merge(SC[["ticker", "signal", "ou", "frac", "kappa", "age"]], on=["ticker", "signal"], how="left").reset_index(drop=True)
nS = len(SA); ASH, ASO, AFT, AOK = np.zeros((nS, 21), np.float32), np.zeros((nS, 20), np.float32), np.zeros((nS, 12)), np.zeros(nS, bool)
by_t = SA.groupby("ticker").indices
for fpath in sorted(glob.glob("data_cache/ohlcv_*.pkl")):
    for t, df in pd.read_pickle(fpath).items():
        if t not in by_t or df is None or len(df) <= 300:
            continue
        df = df.astype(float).dropna(); df = df[(df.Open > 0) & (df.High >= df.Low)]
        c = df.Close.values; lp_ = np.log(c); r1 = np.r_[np.nan, np.diff(lp_)]; hl_ = ((df.High - df.Low) / df.Close).values
        rows_ = by_t[t]; pos = df.index.get_indexer(SA.signal.values[rows_])
        for k, ps in zip(rows_, pos):
            if ps < 0:
                continue
            p = pattern(lp_, r1, hl_, ps)
            if p is not None and np.isfinite(p[2]).all():
                ASH[k], ASO[k], AFT[k], AOK[k] = p[0], p[1], p[2], True
log(f"A-signal patterns: {AOK.sum():,} of {nS:,} signals")
SA["nb_win"] = np.nan; SA["nb_ret"] = np.nan; SA["nbG_win"] = np.nan; SA["nbS_win"] = np.nan
cand_all = np.where(SA.filled.values & AOK)[0]; ex_c = SA.exit.values[cand_all]; ret_c = SA.ret.values[cand_all]
mon = SA.signal.dt.to_period("M")
for mth, ix in SA[AOK].groupby(mon[AOK]).groups.items():
    q = np.asarray(ix); start = mth.start_time
    ok = ex_c < np.datetime64(start)
    if ok.sum() < 200:
        continue
    cnd = cand_all[ok]; rc = ret_c[ok]
    for j in range(0, len(q), 200):
        qq = q[j:j + 200]
        nb, *_ = knn(ASH[qq].astype(float), ASO[qq].astype(float), AFT[qq], ASH[cnd].astype(float), ASO[cnd].astype(float), AFT[cnd])
        SA.loc[qq, "nb_win"] = (rc[nb["GS"]] > 0).mean(1); SA.loc[qq, "nb_ret"] = rc[nb["GS"]].mean(1)
        SA.loc[qq, "nbG_win"] = (rc[nb["G"]] > 0).mean(1); SA.loc[qq, "nbS_win"] = (rc[nb["S"]] > 0).mean(1)
log("A-signal analogs done")
F = SA[SA.filled & (SA.hurst < 0.5) & SA.nb_win.notna()].copy()
rows = []
for per, (a, b) in {"2002-2012": ("2002", "2012"), "2013-2026": ("2013", "2026")}.items():
    x = F[(F.signal >= a) & (F.signal <= f"{b}-12-31")]
    rows.append(dict(period=per, trades=len(x), **{f"AUC {c}": roc_auc_score(x.ret > 0, x[c]) for c in ["nbG_win", "nbS_win", "nb_win"]},
                     **{f"win top fifth ({c})": (x.ret[x[c] >= x[c].quantile(0.8)] > 0).mean() for c in ["nb_win"]},
                     **{f"win bottom fifth ({c})": (x.ret[x[c] <= x[c].quantile(0.2)] > 0).mean() for c in ["nb_win"]}))
FA = pd.DataFrame(rows); FA.to_csv("out/v18_F_A_analogs.csv", index=False)
print("\n=== F  System A analogs on their own (AUC 0.5 = coin flip): shape only (G), spread only (S), both ===")
print(FA.round(4).to_string(index=False))

def walkp(feats):
    out = np.full(len(SA), np.nan)
    for y in range(2002, DATES[-1].year + 1):
        start = pd.Timestamp(f"{y}-01-01")
        te = ((SA.signal >= start) & (SA.signal < pd.Timestamp(f"{y + 1}-01-01"))).values
        if te.sum() == 0:
            continue
        trn = SA[SA.filled & (SA.exit < start)]
        med = trn[feats].median(); lo, hi = trn[feats].quantile(0.01), trn[feats].quantile(0.99)
        Xtr = trn[feats].fillna(med).clip(lo, hi, axis=1); Xte = SA.loc[te, feats].fillna(med).clip(lo, hi, axis=1)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr, (trn.ret > 0).astype(int))
        out[te] = m.predict_proba(Xte)[:, 1]
    return out
def sleeve(order, weight, slots=20, cap=5):
    s = SA.assign(_o=order, _w=weight); s = s[s.signal >= "1999-06-01"]
    if hu is not None:
        s = s[s.hurst < hu[1]]
    s = s.sort_values(["signal", "_o"])
    sd = s.signal.values; sec = s.ticker.map(SECT).replace("", "Unknown").fillna("Unknown").values
    filled = s.filled.values; ex = s.exit.values; paths = s.path.values; ws = s._w.values
    pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES)); open_x = []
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
                open_x.append((ex[k], sec[k])); days, pth = paths[k]; idx = DATES.get_indexer(days); ok = idx >= 0
                np.add.at(pnl, idx[ok], ws[k] * pth[ok]); np.add.at(occ, idx[ok], ws[k])
        i = j
    return pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.5), None
AUCS = {}
for key, feats in [("prob model", FEATS), ("51 prob + analogs", FEATS + ["nb_win", "nb_ret"])]:
    p = walkp(feats); SA[f"p_{key}"] = p
    o = np.where(np.isfinite(p), -p, 1e9 + SA.rsi); w = np.where(np.isfinite(p), 0.05 * np.clip((p - 0.50) / 0.15, 0.5, 1.5), 0.05)
    A_VER[key] = sleeve(o, w)
    for per, (a, b) in {"2002-2012": ("2002", "2012"), "2013-2026": ("2013", "2026")}.items():
        x = SA[SA.filled & (SA.hurst < 0.5) & np.isfinite(p) & (SA.signal >= a) & (SA.signal <= f"{b}-12-31")]
        AUCS[(key, per)] = roc_auc_score(x.ret > 0, x[f"p_{key}"])
print("probability-model AUC:", {f"{k} {p_}": round(v, 4) for (k, p_), v in AUCS.items()})
rp, *_ = run6(a_key="prob model", fomc=True, return_parts=True)
r51, *_ = run6(a_key="51 prob + analogs", fomc=True, return_parts=True)

P = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
def st(x):
    eq = (1 + x).cumprod(); e = x - RF.reindex(x.index)
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=e.mean() / e.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())
out = []
for name, r in [("Frozen fund", r0), ("52 reliability-weighted tilt", r52), ("prob model", rp), ("51 prob + analogs", r51)]:
    for per, (a, b) in P.items():
        out.append(dict(version=name, period=per, **st(r[a:b])))
RR = pd.DataFrame(out); RR.to_csv("out/v18_F_fund.csv", index=False)
print("\n=== F  Whole fund ===")
print(RR.assign(ret=RR.ret.map("{:.1%}".format), sharpe=RR.sharpe.map("{:.3f}".format), worst_drop=RR.worst_drop.map("{:.1%}".format)).to_string(index=False))
print(f"tilt m: average {mt['2003':].mean():.3f}, range {mt.min():.2f}–{mt.max():.2f}")
f2 = RR.set_index(["version", "period"]); P2 = ["2000-2012", "2013-2026"]
ok51 = all(f2.loc[("51 prob + analogs", p), c] > f2.loc[("prob model", p), c] for p in P2 for c in ["ret", "sharpe"])
ok52 = all(f2.loc[("52 reliability-weighted tilt", p), c] > f2.loc[("Frozen fund", p), c] for p in P2 for c in ["ret", "sharpe"]) and \
       all(f2.loc[("52 reliability-weighted tilt", p), "worst_drop"] >= f2.loc[("Frozen fund", p), "worst_drop"] for p in P2)
print(f"Adopt rule 51 (return AND Sharpe above the probability model, both periods): {'PASS' if ok51 else 'reject'}")
print(f"Adopt rule 52 (return AND Sharpe up, worst drop no worse, both periods): {'PASS' if ok52 else 'reject'}")
D.to_pickle("data_cache/v18_market.pkl")
log("done")
