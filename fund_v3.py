# %% [markdown]
# # Fund v3 — every free fix, inside the 6-state regime engine
# Rules fixed before running (2026-12-05). Builds on `fund_states6.py` (6-state HMM, per-state Kelly).
#
# 1. **Realistic fills** (in `fund_engine.py`, FILLS=strict): a limit only fills if price trades 0.1%
#    through it; System C shorts only stocks with ≥ $50M/day traded; borrow fee 5%/yr.
# 2. **Futures account**: B (SPY/QQQ), the SPY hedge H, bonds/gold T and the new overlays run as futures
#    (MES/MNQ/ZN/GC/micro FX — also solves the EU PRIIPs block on US ETFs). Futures need no cash, so
#    their cost is only ~0.25%/yr implied financing over T-bills, instead of T-bill + 1.5% margin loans.
#    Cash borrowing (T-bill + 1.5%) only when stock longs (A, A-intl) exceed 100% of equity.
# 3. **M — multi-asset trend**: month-end, 10 markets (US large/tech, world ex-US, emerging, REITs,
#    long and medium Treasuries, gold, commodities, US dollar). Long if the 12-month excess return
#    is > 0, short if < 0; each sized to 10%/yr volatility ÷ number of markets. Cost 0.03% per trade.
# 4. **TOM — turn of the month**: long SPY futures the last 2 and first 3 trading days of each month.
# 5. **AI — System A abroad**: the same dip-buying rules on ~240 large stocks in 11 markets
#    (Germany, France, UK, Netherlands, Switzerland, Spain, Italy, Japan, Hong Kong, Korea,
#    Australia), 10 slots × 10%, cost 0.10%/side, local-currency returns (assumes FX hedged).
# 6. **Macro features in the HMM**: + yield curve (10y − 3m) and credit (high-yield vs Treasury
#    funds, 60-day relative return).
# 7. **ML ranking of A**: gradient-boosted trees, refit every January on PAST closed trades only,
#    predict each new signal's return. (a) filter: skip signals with predicted return < 0;
#    (b) order: fill slots by predicted return (and size by it) instead of lowest RSI.
# 8. **Sector cap** on A: at most 5 of 20 slots in one sector (only if `data_cache/sectors.csv` exists;
#    sectors are TODAY's labels from Yahoo — fine for a cap, not used for signals).
# 9. **Monitoring**: CUSUM edge-decay alarm on A's trades and stress tests of today's weights.
#
# Bounds: A 0.5–1.5, B 0–1.5, C 0–1.5, H 0–0.6, T 0–0.3, M 0–2, TOM 0–1, AI 0–1; gross ≤ 2.
# Selection (frozen, as before): design 2000–12 worst drop ≥ −25%, design Sharpe ≥ reference V0
# (6-state Kelly 0.25, old account, strict fills), highest design return wins. Check 2013–now.
# Combination rule fixed in advance: "V8 picked" = V1 + every add-on whose design Sharpe beat V1.

# %%
import numpy as np, pandas as pd, io, contextlib, warnings, os, time, yfinance as yf
from math import sqrt
from statistics import NormalDist
from scipy.stats import multivariate_normal
from hmmlearn.hmm import GaussianHMM
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
T0 = time.time()
S = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_states6.py").read().split("res = {")[0], S)
V2 = S["V2"]; E = V2["G"]                     # fund_engine namespace
perf, RF, DATES, SPY_RET, with_brake = S["perf"], S["RF"], S["DATES"], S["SPY_RET"], S["with_brake"]
X0, FEAT0, a_occ0, B_gate, B5050, B_cost = S["X"], S["FEAT"], S["a_occ"], S["B_gate"], S["B5050"], S["B_cost"]
BOND_RET, GOLD_RET, C1 = S["BOND_RET"], S["GOLD_RET"], S["C1"]
CACHE = "data_cache"
FUT_DRAG = 0.0025 / 252; CASH_SPREAD = 0.015 / 252
print(f"base engine loaded ({time.time() - T0:.0f}s), fills = {E['FILLS']}")

def quiet():
    s = contextlib.ExitStack()
    s.enter_context(contextlib.redirect_stdout(io.StringIO())); s.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return s

# %% Extra free market data (Yahoo)
FUNDS = ["SPY", "QQQ", "VGTSX", "VEIEX", "VGSIX", "VUSTX", "VFITX"]     # ETF / mutual-fund proxies (total return)
FUTS = ["GC=F", "^SPGSCI", "DX-Y.NYB"]                                   # futures-like (no cash yield)
f = f"{CACHE}/v3_market.pkl"
if os.path.exists(f):
    PX = pd.read_pickle(f)
else:
    with quiet():
        raw = yf.download(FUNDS + FUTS + ["VWEHX", "^TNX", "^IRX"], start="1990-01-01", auto_adjust=True,
                          progress=False, group_by="ticker")
    PX = pd.DataFrame({s: raw[s].Close for s in FUNDS + FUTS + ["VWEHX", "^TNX", "^IRX"]})
    PX.to_pickle(f)
PXd = PX.reindex(PX.index.union(DATES)).ffill().reindex(DATES)
PXd = PXd.where(PX.reindex(PX.index.union(DATES)).bfill().reindex(DATES).notna())    # no data before first quote

# %% M — multi-asset time-series trend (monthly, vol-scaled, long/short)
MK = FUNDS + FUTS
R = PXd[MK].pct_change()
EXR = R.copy(); EXR[FUNDS] = R[FUNDS].sub(RF, axis=0)
mom = np.log1p(EXR).rolling(252, min_periods=252).sum()
vol = EXR.rolling(60, min_periods=60).std() * np.sqrt(252)
month = pd.Series(DATES.month, index=DATES)
month_end = DATES[(month != month.shift(-1)).values]
w_m = (np.sign(mom) * 0.10 / vol).clip(-2, 2)
w_m = w_m.div(w_m.notna().sum(axis=1).replace(0, np.nan), axis=0)
Wm = w_m.loc[month_end].reindex(DATES).ffill().shift(1).fillna(0)
m_gross = Wm.abs().sum(axis=1)
M_UNIT = (Wm * EXR.fillna(0)).sum(axis=1) - 0.0003 * Wm.diff().abs().sum(axis=1).fillna(0) - m_gross * FUT_DRAG
print("M sleeve alone:", perf(M_UNIT + RF))   # unit is an excess return; add T-bills back

# %% TOM — turn of the month (calendar, known in advance)
per = DATES.to_period("M")
first = pd.Series(1, index=DATES).groupby(per).cumcount()
last = pd.Series(1, index=DATES).groupby(per).cumcount(ascending=False)
TOM_ON = ((first < 3) | (last < 2)).astype(float)
TOM_UNIT = TOM_ON * (SPY_RET - RF) - TOM_ON.diff().abs().fillna(0) * 0.0001 - TOM_ON * FUT_DRAG
print("TOM sleeve alone:", perf(TOM_UNIT + RF))   # unit is an excess return; add T-bills back

# %% AI — System A on 11 markets abroad
gsrc = open("system_a_global_test.py").read()
G = {}; exec(gsrc[gsrc.index("MARKETS = {"):gsrc.index("# %% Data")], G)
INTL = [f"{t}{suf}" for suf, (_, _, names) in G["MARKETS"].items() for t in names.split()]
f = f"{CACHE}/v3_intl.pkl"
if os.path.exists(f):
    IDF = pd.read_pickle(f)
else:
    with quiet():
        raw = yf.download(INTL, start="1998-01-01", auto_adjust=True, progress=False, group_by="ticker", threads=True)
    IDF = {}
    for t in INTL:
        try:
            df = raw[t].dropna()
        except KeyError:
            continue
        df = df[(df.Open > 0) & (df.High >= df.Low)]
        if len(df) > 300:
            IDF[t] = df
    pd.to_pickle(IDF, f)
simulate, rsi, VIX = E["simulate"], E["rsi"], E["VIX"]
rows = []
for t, df in IDF.items():
    c, h, l = df.Close, df.High, df.Low
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(10).mean(); r2 = rsi(c)
    vx = VIX.shift(1).reindex(df.index, method="ffill")              # yesterday's US VIX close
    mask = ((c > c.rolling(200).mean()) & (vx > 20) & (r2 < 15)).values
    rows += simulate("AI", t, df.index, df.Open.values, h.values, l.values, c.values, atr.values, r2.values,
                     mask, np.full(len(df), 0.001), 1, False, 65)
SAI = pd.DataFrame(rows, columns=["sys", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])
SAI = SAI[SAI.signal >= "1999-06-01"]

def simple_sleeve(sig, slots, w):
    s = sig.sort_values(["signal", "rsi"]); sd = s.signal.values
    pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES)); open_x = []
    i, n = 0, len(s)
    while i < n:
        d = sd[i]; j = i
        while j < n and sd[j] == d:
            j += 1
        open_x = [x for x in open_x if x > d]; orders = slots - len(open_x)
        for k in range(i, j):
            if orders <= 0:
                break
            orders -= 1
            r = s.iloc[k]
            if r.filled:
                open_x.append(r.exit)
                days, p = r.path
                idx = np.searchsorted(DATES.values, days.values)          # local day → same or next US day
                ok = idx < len(DATES)
                np.add.at(pnl, idx[ok], w * p[ok]); np.add.at(occ, idx[ok], w)
        i = j
    return pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.0)

ai_pnl, ai_occ = simple_sleeve(SAI, 10, 0.10)
AI_UNIT = ai_pnl - ai_occ * RF
f_ = SAI[SAI.filled]
print(f"AI: {len(IDF)} stocks, {len(f_):,} filled trades, win {(f_.ret > 0).mean():.1%}, avg {f_.ret.mean():+.2%}")
print("AI sleeve alone:", perf(AI_UNIT + RF))   # unit is an excess return; add T-bills back

# %% ML ranking of System A signals (walk-forward, refit each January on closed trades only)
SA, sleeve, CLOSE, DVOL = V2["SA"].copy(), V2["sleeve"], V2["CLOSE"], V2["DVOL"]
sz, ht = V2["sz"], V2["ht"]
hu = ("<", 0.5) if "Hurst" in V2["best_a"] else None
r_ = DATES.get_indexer(SA.signal, method="ffill"); c_ = CLOSE.columns.get_indexer(SA.ticker)
cl = CLOSE.values
def at(mat, lag=0):
    out = np.full(len(SA), np.nan); ok = (r_ - lag >= 0) & (c_ >= 0)
    out[ok] = mat[r_[ok] - lag, c_[ok]]; return out
SA["ret5"] = at(cl) / at(cl, 5) - 1
SA["ret21"] = at(cl) / at(cl, 21) - 1
SA["ret252"] = at(cl) / at(cl, 252) - 1
SA["ldv"] = np.log(at(DVOL.values) + 1)
SA["vix"] = S["VIX_Y"].reindex(DATES).values[r_]
SA["spy_d200"] = FEAT0.d200.reindex(DATES).values[r_]
FEATS = ["rsi", "vol_d", "hurst", "ret5", "ret21", "ret252", "ldv", "vix", "spy_d200"]
pred = np.full(len(SA), np.nan); q = np.full(len(SA), np.nan)
for y in range(2002, DATES[-1].year + 1):
    trn = SA[SA.filled & (SA.exit < pd.Timestamp(f"{y}-01-01"))]
    te = ((SA.signal >= f"{y}-01-01") & (SA.signal < f"{y + 1}-01-01")).values
    if te.sum() == 0:
        continue
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=200,
                                      random_state=0).fit(trn[FEATS], trn.ret.clip(-0.3, 0.3))
    pred[te] = m.predict(SA.loc[te, FEATS])
    ref = np.sort(m.predict(trn[FEATS]))
    q[te] = np.searchsorted(ref, pred[te]) / len(ref)
SA["pred"] = pred
SA_filter = SA[~(SA.pred < 0)]
SA_order = SA.copy()
SA_order["rsi"] = np.where(np.isnan(q), SA.rsi, 15 * (1 - q))              # high prediction → first + bigger
chk = SA[SA.filled & SA.pred.notna()]
print(f"ML check: filled trades with prediction ≥ 0 avg {chk[chk.pred >= 0].ret.mean():+.2%} "
      f"(n={int((chk.pred >= 0).sum())}), < 0 avg {chk[chk.pred < 0].ret.mean():+.2%} (n={int((chk.pred < 0).sum())})")

A_VER = {"base": S["A1"], "ML filter": sleeve(SA_filter, sizing=sz, heat=ht, hurst=hu),
         "ML order": sleeve(SA_order, sizing=sz, heat=ht, hurst=hu)}

# %% Sector cap on A (optional: needs data_cache/sectors.csv from tools/fetch_sectors.py)
HAVE_SECT = os.path.exists(f"{CACHE}/sectors.csv")
if HAVE_SECT:
    SECT = pd.read_csv(f"{CACHE}/sectors.csv", keep_default_na=False).set_index("ticker").sector
    def capped_sleeve(sig, slots=20, base_w=0.05, cap=5, extra_cost=0.0):
        s = sig[sig.signal >= "1999-06-01"].sort_values(["signal", "rsi"])
        if hu is not None:
            s = s[s.hurst < hu[1]]
        sd = s.signal.values; sec = s.ticker.map(SECT).replace("", "Unknown").fillna("Unknown").values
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
                r = s.iloc[k]
                w = base_w * (np.clip(0.5 + (15 - r.rsi) / 15, 0.5, 1.5) if sz in ("strength", "both") else 1)
                if r.filled:
                    open_x.append((r.exit, sec[k]))
                    days, p = r.path
                    p = p.copy(); p[-1] -= extra_cost
                    idx = DATES.get_indexer(days); ok = idx >= 0
                    np.add.at(pnl, idx[ok], w * p[ok]); np.add.at(occ, idx[ok], w)
            i = j
        return pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.5), None
    A_VER["sector cap"] = capped_sleeve(SA)
    print(f"sector labels for {(SECT != '').sum()} stocks")

# %% Macro features for the HMM
curve = (PXd["^TNX"] - PXd["^IRX"]).ffill()
credit = (PXd["VWEHX"].pct_change(60) - PXd["VFITX"].pct_change(60)).ffill()
FEAT_MACRO = FEAT0.join(pd.DataFrame({"curve": curve, "credit": credit})).dropna()

# %% HMM state probabilities (cached per feature set; the same for every sleeve mix)
HMM_STORE = {}       # fitted models, for export to the daily program: (n, feature names, year) → parameters
def hmm_probs(n, FEAT):
    out = {}
    for year in range(2000, DATES[-1].year + 1):
        train = FEAT[FEAT.index < f"{year}-01-01"]
        mu_f, sd_f = train.mean(), train.std()
        Z = (FEAT[FEAT.index <= f"{year}-12-31"] - mu_f) / sd_f
        hmm = GaussianHMM(n, covariance_type="full", n_iter=300, random_state=0).fit(((train - mu_f) / sd_f).values)
        order = np.argsort(hmm.means_[:, 1])
        Bl = np.column_stack([multivariate_normal(hmm.means_[k], hmm.covars_[k], allow_singular=True).logpdf(Z.values)
                              for k in order])
        A = hmm.transmat_[np.ix_(order, order)]
        alpha = hmm.startprob_[order]; pr = np.zeros((len(Z), n))
        for t in range(len(Z)):
            a = (alpha @ A) * np.exp(Bl[t] - Bl[t].max()); alpha = a / a.sum(); pr[t] = alpha
        out[year] = (pd.DataFrame(pr, index=Z.index), A)
        HMM_STORE[(n, tuple(FEAT.columns), year)] = dict(means=hmm.means_[order], covars=hmm.covars_[order], trans=A,
                                                         start=hmm.startprob_[order], mu=mu_f, sd=sd_f, cols=list(FEAT.columns))
    return out

HP = {"base": hmm_probs(6, FEAT0)}
print(f"HMM base done ({time.time() - T0:.0f}s)")
HP["macro"] = hmm_probs(6, FEAT_MACRO)
print(f"HMM macro done ({time.time() - T0:.0f}s)")

# %% Kelly weights per state + futures account
BOUNDS = {"A": (0.5, 1.5, 1.0), "B": (0, 1.5, 1.0), "C": (0, 1.5, 1.0), "H": (0, 0.6, 0.3), "T": (0, 0.3, 0.0),
          "M": (0, 2.0, 0.5), "TOM": (0, 1.0, 0.5), "AI": (0, 1.0, 0.5)}

def kelly_weights(X, hp, c):
    sl = list(X.columns); n = hp[2000][0].shape[1]
    LO = np.array([BOUNDS[s][0] for s in sl]); HI = np.array([BOUNDS[s][1] for s in sl])
    DEF = np.array([BOUNDS[s][2] for s in sl])
    W = pd.DataFrame(np.nan, index=DATES, columns=sl); playbook = None
    for year, (PR, A) in hp.items():
        past = PR[(PR.index < f"{year}-01-01") & (PR.index >= "1999-07-01")]
        x = X.reindex(past.index).fillna(0).values; w = past.values
        mu_all = x.mean(0); cov_all = np.cov(x.T)
        Wk = np.tile(DEF, (n, 1)).astype(float)
        for k in range(n):
            ws = w[:, k].sum()
            if ws >= 60:
                mu_k = (w[:, k, None] * x).sum(0) / ws
                d = x - mu_k; cov_k = (w[:, k, None] * d).T @ d / ws
                mu_s = 0.5 * mu_k + 0.5 * mu_all
                cov_s = 0.5 * cov_k + 0.5 * cov_all
                cov_s = 0.5 * cov_s + 0.5 * np.diag(np.diag(cov_s))
                Wk[k] = np.clip(c * np.linalg.solve(cov_s, mu_s), LO, HI)
        cur = PR[PR.index >= f"{year}-01-01"]
        W.loc[cur.index] = cur.values @ A @ Wk
        if year == DATES[-1].year:
            playbook = pd.DataFrame(Wk.round(2), columns=sl)
            playbook.insert(0, "share_of_days_%", (w.mean(0) * 100).round(1))
            playbook.index = [f"state {k}" for k in range(n)]
    return W.shift(1).fillna(pd.Series(DEF, index=sl)), playbook

CFG = {}
def run(sleeves, a_key="base", hp_key="base", c=0.25):
    a_pnl, a_occ = A_VER[a_key][0], A_VER[a_key][1]
    a_lag = a_occ.shift(1).fillna(0)
    b_exp = B_gate * (1 - a_lag).clip(lower=0)
    ALL = {"A": a_pnl - a_occ * RF, "B": b_exp * (B5050 - RF) - B_cost - b_exp * FUT_DRAG, "C": C1[0],
           "H": -a_occ * (SPY_RET - RF) - a_occ * FUT_DRAG, "T": 0.5 * BOND_RET + 0.5 * GOLD_RET - RF - FUT_DRAG,
           "M": M_UNIT, "TOM": TOM_UNIT, "AI": AI_UNIT}
    X = pd.DataFrame({s: ALL[s] for s in sleeves}).fillna(0)
    W, pb = kelly_weights(X, HP[hp_key], c)
    gross = W.A * a_occ + W.B * b_exp + W.H * a_occ * 0.5
    for s, e in (("T", 1.0), ("TOM", TOM_ON), ("AI", ai_occ)):
        if s in W:
            gross = gross + W[s] * e
    scale = (2.0 / gross).clip(upper=1.0)
    W = W.mul(scale, axis=0)
    cash_used = W.A * a_occ + (W.AI * ai_occ if "AI" in W else 0)
    ret = RF + (W * X).sum(axis=1) - (cash_used - 1).clip(lower=0) * CASH_SPREAD
    return ret, W, gross * scale, pb

# %% Versions
res = {}
r_old, W_old, g_old, pb_old = S["run_states"](6, 0.25)
res["V0 reference: 6-state K0.25, old account"] = r_old
BASE = ["A", "B", "C", "H", "T"]
V = {"V1 futures account": dict(sleeves=BASE),
     "V2 V1 + multi-asset trend M": dict(sleeves=BASE + ["M"]),
     "V3 V1 + turn-of-month": dict(sleeves=BASE + ["TOM"]),
     "V4 V1 + A abroad": dict(sleeves=BASE + ["AI"]),
     "V5 V1 + ML filter on A": dict(sleeves=BASE, a_key="ML filter"),
     "V6 V1 + ML order on A": dict(sleeves=BASE, a_key="ML order"),
     "V7 V1 + macro HMM": dict(sleeves=BASE, hp_key="macro")}
if HAVE_SECT:
    V["V7b V1 + sector cap on A"] = dict(sleeves=BASE, a_key="sector cap")
OUT = {}
for k, cfg in V.items():
    OUT[k] = run(**cfg); res[k] = OUT[k][0]

def tab(res):
    rows = {}
    for k, r in res.items():
        for lab, (a, b) in {"design 2000-12": ("2000-01-01", "2012-12-31"), "check 2013-now": ("2013-01-01", "2100"),
                            "ALL": ("2000-01-01", "2100")}.items():
            rows[(k, lab)] = perf(r, a, b)
    return pd.DataFrame(rows).T

T1 = tab(res)
print("\n=== Each fix on its own ==="); print(T1)
v1s = T1.loc[("V1 futures account", "design 2000-12"), "Sharpe"]
picked = [k for k in V if k != "V1 futures account" and T1.loc[(k, "design 2000-12"), "Sharpe"] > v1s]
print(f"\nadd-ons that beat V1 on design Sharpe: {picked or 'none'}")

def combo(keys, c=0.25):
    sl = list(BASE); a_key, hp_key = "base", "base"
    for k in keys:
        cfg = V[k]; sl += [x for x in cfg["sleeves"] if x not in sl]
        a_key = cfg.get("a_key", a_key); hp_key = cfg.get("hp_key", hp_key)
    return dict(sleeves=sl, a_key=a_key, hp_key=hp_key, c=c)

all_keys = [k for k in V if k != "V1 futures account" and k != "V6 V1 + ML order on A"]   # one A version at a time
CFG.update({k: dict(sleeves=v["sleeves"], a_key=v.get("a_key", "base"), hp_key=v.get("hp_key", "base"), c=0.25)
            for k, v in V.items()})
CFG.update({"V8 picked add-ons, K0.25": combo(picked, 0.25), "V8 picked add-ons, K0.5": combo(picked, 0.5),
            "V9 everything, K0.25": combo(all_keys, 0.25), "V9 everything, K0.5": combo(all_keys, 0.5)})
FIN = {k: run(**CFG[k]) for k in CFG if k.startswith(("V8", "V9"))}
res2 = {k: v[0] for k, v in FIN.items()}
one = pd.Series(1.0, index=DATES)
for k in list(res2):
    res2[k + " + DD brake"] = with_brake(res2[k], one)
T2 = tab(res2)
print("\n=== Combinations ==="); print(T2)

# %% Frozen selection rule
ALLT = pd.concat([T1, T2])
ref = ALLT.loc[("V0 reference: 6-state K0.25, old account", "design 2000-12")]
cands = [k for k in list(res) + list(res2) if not k.startswith("V0")]
ok = [k for k in cands if ALLT.loc[(k, "design 2000-12"), "MaxDD"] >= -25 and ALLT.loc[(k, "design 2000-12"), "Sharpe"] >= ref.Sharpe]
best = max(ok, key=lambda k: ALLT.loc[(k, "design 2000-12"), "CAGR"]) if ok else \
    max(cands, key=lambda k: ALLT.loc[(k, "design 2000-12"), "Sharpe"])
print(f"\npass the frozen rule: {ok or 'none'}\n→ CHOSEN: {best}")
final = {**res, **res2}[best]
print(ALLT.loc[best])

base_key = best.replace(" + DD brake", "")
r_, W_, g_, pb_ = (FIN.get(base_key) or OUT.get(base_key))
print(f"\nPlaybook (weights per state, learned with data up to Dec {DATES[-1].year - 1}):"); print(pb_)
print("\nAverage weights by year:"); print(W_.loc["2000":].groupby(W_.loc["2000":].index.year).mean().round(2).T)
print("\nYearly returns %:")
yr = pd.DataFrame({"chosen": final, "V0 reference": r_old, "SPY": SPY_RET}).loc["2000":]
print(((1 + yr).groupby(yr.index.year).prod() - 1).mul(100).round(1).T)

# %% Robustness battery on the chosen version
print("\n=== Robustness of the chosen version ===")
rb = {"as chosen": final}
blocks = [("2000", "2004"), ("2005", "2009"), ("2010", "2014"), ("2015", "2019"), ("2020", "2100")]
print(pd.DataFrame({f"{a}-{b[:4] if b != '2100' else 'now'}": perf(final, f"{a}-01-01", f"{b}-12-31") for a, b in blocks}).T)
# doubled stock-trading costs: +0.10% per round trip on every System A trade
cf = CFG[base_key]
SRC = {"base": SA, "ML filter": SA_filter, "ML order": SA_order}
A_VER["costx2"] = capped_sleeve(SA, extra_cost=0.001) if cf["a_key"] == "sector cap" else \
    sleeve(SRC[cf["a_key"]], sizing=sz, heat=ht, hurst=hu, extra_cost=0.001)
r2x = run(cf["sleeves"], "costx2", cf["hp_key"], cf["c"])[0]
if "brake" in best:
    r2x = with_brake(r2x, one)
rb["stock costs ×2"] = r2x
rb["start 2003"] = final.loc["2003":]
print(pd.DataFrame({k: perf(v) for k, v in rb.items()}).T)
rng = np.random.default_rng(0); yrs = sorted(set(final.loc["2000":].index.year)); wins = 0
for _ in range(1000):
    pick = rng.choice(yrs, len(yrs))
    a_ = pd.concat([final.loc[str(y)] for y in pick]) - pd.concat([RF.loc[str(y)] for y in pick])
    b_ = pd.concat([SPY_RET.loc[str(y)] for y in pick]) - pd.concat([RF.loc[str(y)] for y in pick])
    wins += (a_.mean() / a_.std()) > (b_.mean() / b_.std())
print(f"bootstrap (12-month blocks): Sharpe beats SPY in {wins / 10:.0f}% of 1000 resamples")

# %% Deflated Sharpe, counting every version ever tried (TRIALS.md)
N_TRIALS = 247                     # TRIALS.md total, including this file
ex = (final - RF).loc["2000":]
sr = ex.mean() / ex.std(); Tn = len(ex); sk = ex.skew(); ku = ex.kurt() + 3
sr_var = (1 - sk * sr + (ku - 1) / 4 * sr ** 2) / (Tn - 1)
g = 0.5772156649; nd = NormalDist()
sr0 = sqrt(sr_var) * ((1 - g) * nd.inv_cdf(1 - 1 / N_TRIALS) + g * nd.inv_cdf(1 - 1 / (N_TRIALS * np.e)))
print(f"\nDeflated Sharpe: annual Sharpe {sr * np.sqrt(252):.2f}, luck hurdle after {N_TRIALS} trials "
      f"{sr0 * np.sqrt(252):.2f} → probability the edge is real {nd.cdf((sr - sr0) / sqrt(sr_var)):.1%}")

# %% Monitoring: CUSUM edge-decay alarm on System A (monthly)
# Trades on the same days move together, so the alarm runs on MONTHLY average trade returns:
# S = max(0, S + (target − m) / σ − 0.5); alarm when S > 4, then reset. target and σ from design years.
tr_ = SA[SA.filled].copy()
mon = tr_.groupby(pd.DatetimeIndex(tr_.exit).to_period("M")).ret.mean()
mu0, sd0 = mon[mon.index < pd.Period("2013-01", "M")].mean(), mon[mon.index < pd.Period("2013-01", "M")].std()
Sx, alarms = 0.0, []
for d, m in mon.items():
    Sx = max(0.0, Sx + (mu0 - m) / sd0 - 0.5)
    if Sx > 4:
        alarms.append(str(d)); Sx = 0.0
print(f"\nCUSUM on A (monthly avg trade, target {mu0:+.2%}, σ {sd0:.2%}): {len(alarms)} alarms in "
      f"{len(mon)} months → {alarms}")
print("Live use: in paper/real trading, an alarm means: halve A until the next 3 months are back above target.")

# %% Stress tests on today's weights
w_now = W_.iloc[-1]; a_now = A_VER["base"][1].iloc[-1]
beta_a = 1.2                                            # typical beta of A's dip-bought stocks
shock = {"SPY −20% in one day (1987-style)": -0.20, "SPY −10% day": -0.10, "SPY −7% day (2020-style)": -0.07}
print(f"\nToday's weights: {w_now.round(2).to_dict()}  (A slots in use: {a_now:.0%})")
eq_cols = ["SPY", "QQQ", "VGTSX", "VEIEX", "VGSIX"]
m_eq = float(Wm[eq_cols].iloc[-1].sum()) * w_now.get("M", 0)      # trend sleeve's net stock exposure
for name, s in shock.items():
    parts = {"A (all slots full, beta 1.2)": w_now.A * max(a_now, 1.0) * 1.2 * s,
             "B": w_now.B * float(B_gate.iloc[-1]) * s * 1.1,
             "hedge H": -w_now.H * max(a_now, 1.0) * s,
             "TOM": w_now.get("TOM", 0) * s,
             "A abroad (beta 0.8 next day)": w_now.get("AI", 0) * 1.0 * 0.8 * s,
             "trend M stocks": m_eq * s}
    print(f"  {name}: estimated account move {sum(parts.values()):+.1%}  "
          f"({', '.join(f'{k} {v:+.1%}' for k, v in parts.items())})")
print("  margin: futures need ~10% of notional; keep ≥ 40% of equity in cash/T-bills at the broker")
print(f"\ntotal run time {time.time() - T0:.0f}s; versions in this file: {len(res) + len(res2) + 2}")
