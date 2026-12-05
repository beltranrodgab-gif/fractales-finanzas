# %% [markdown]
# # Fund engine v2 — robustness first, then one improvement family at a time
#
# Runs on the cache built by `fund_engine.py` (run that first). Rules fixed 2026-12-05 before running.
#
# **Part 0 — robustness of the current best account BEFORE any change**
#   Current best = A (20 × 5%) + B (SPY while above its 200-day average) + C1 (crash short bounces),
#   idle cash in T-bills, no volatility target. Checks: costs ×2, 15/30 slots, crash VIX 20/30,
#   start 2002/2005, four sub-periods, monthly block bootstrap vs SPY.
#
# **Then each family is chosen on DESIGN 2000–2012 only (best excess-return Sharpe), greedy, in order:**
#   F1 System A sizing: equal $ / inverse-volatility (equal risk) / signal strength / both,
#      with and without a 6% portfolio-heat limit (sum of open stop risks), and a fractal filter
#      (Hurst < 0.5, i.e. mean-reverting stocks only).
#   F2 System B design: SPY trend daily / weekly / ±2% no-trade band / 12-month time-series momentum /
#      cross-sectional stock momentum / residual momentum / residual momentum + buffer (keep if
#      still top 60) / weekly residual / residual + fractal filter (Hurst > 0.55) / mild long-short
#      (long top 30, short bottom 30 at 30%) / sector-ETF rotation. Turnover measured for each.
#   F3 position weighting inside stock-based B: equal $ vs inverse-volatility (equal risk).
#   F4 Markov chains (transition matrices estimated only on past data, 4-week forecast):
#      chain 1 = market regime (up / down / crash); chain 2 = volatility regime (VIX <15 / 15–25 / >25)
#      or correlation regime (average stock correlation in thirds). Used to size B and set risk-off.
#   F5 tactical sleeve: when risk-off probability > 50%, put up to 20% of idle money into
#      50% long Treasuries (VUSTX) + 50% gold (GC=F).
#   F6 volatility targeting (12%): none / whole account / B only (A untouched, because A trades
#      exactly when volatility is high), daily vs weekly updates; mild long-short: hedge 30% of A
#      with short SPY.
# Volume/liquidity: positions already require 20-day $volume > $10M (A) / $20M (B); at a €100k
# account no position exceeds 0.1% of a stock's daily volume, so volume caps never bind.

# %%
import numpy as np, pandas as pd, io, contextlib, yfinance as yf, time
src = open("fund_engine.py").read().split("# %% System A and C1 sleeves")[0]
G = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src, G)
SIG, CLOSE, DVOL = G["SIG"], G["CLOSE"], G["DVOL"]
DATES, SPY, SPY_RET, SPY_UP, VIX_Y, RF, CRASH = (G[k] for k in
    ["DATES", "SPY", "SPY_RET", "SPY_UP", "VIX_Y", "RF", "CRASH"])
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
DESIGN, CHECK, ALL = ("2000-01-01", "2012-12-31"), ("2013-01-01", "2100-01-01"), ("2000-01-01", "2100-01-01")
TRIALS = []
T0 = time.time()

# %% Shared matrices
RET = CLOSE.pct_change()
VOLD = RET.rolling(20).std()                                    # daily volatility per stock
LR = np.log(CLOSE).diff()
var1 = LR.rolling(100).var(); var10 = np.log(CLOSE).diff(10).rolling(100).var()
HURST = (0.5 * np.log(var10 / (10 * var1)) / np.log(10) + 0.5).clip(0, 1)   # variance-ratio Hurst
pos_of = pd.Series(np.arange(len(DATES)), index=DATES)
col_of = pd.Series(np.arange(CLOSE.shape[1]), index=CLOSE.columns)

def attach(sig):
    sig = sig.copy()
    r = DATES.get_indexer(sig.signal, method="ffill"); c = CLOSE.columns.get_indexer(sig.ticker)
    ok = (r >= 0) & (c >= 0)
    v = np.full(len(sig), np.nan); h = np.full(len(sig), np.nan)
    v[ok] = VOLD.values[r[ok], c[ok]]; h[ok] = HURST.values[r[ok], c[ok]]
    sig["vol_d"] = v; sig["hurst"] = h
    return sig

SA = attach(SIG[SIG.sys == "A full"]); SC = attach(SIG[SIG.sys == "C1 short"])
print(f"setup {time.time()-T0:.0f}s")

# %% Fast slot-limited sleeve with sizing options and heat limit
def sleeve(sig, slots=20, base_w=0.05, sizing="equal", heat=None, hurst=None, gate=None,
           descending=False, extra_cost=0.0, start="1999-06-01"):
    s = sig[sig.signal >= start]
    if gate is not None:
        s = s[s.signal.map(gate).fillna(False).astype(bool).values]
    if hurst is not None:
        s = s[(s.hurst < hurst[1]) if hurst[0] == "<" else (s.hurst > hurst[1])]
    s = s.sort_values(["signal", "rsi"], ascending=[True, not descending])
    sd = s.signal.values; filled = s.filled.values; ex = s.exit.values; rs = s.rsi.values
    vd = np.nan_to_num(s.vol_d.values, nan=0.03); paths = s.path.values
    pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES))
    open_x, open_r, taken = [], [], []
    i, n = 0, len(s)
    while i < n:
        d = sd[i]; j = i
        while j < n and sd[j] == d:
            j += 1
        keep = [k for k, x in enumerate(open_x) if x > d]
        open_x = [open_x[k] for k in keep]; open_r = [open_r[k] for k in keep]
        orders = slots - len(open_x)
        for k in range(i, j):
            if orders <= 0:
                break
            w = base_w
            if sizing in ("invvol", "both"):
                w = min(0.10, 0.005 / max(3.75 * vd[k], 1e-4))     # ~0.5% of equity at risk to the stop
            if sizing in ("strength", "both"):
                strength = np.clip(0.5 + (15 - rs[k]) / 15, 0.5, 1.5) if not descending else \
                           np.clip(0.5 + (rs[k] - 85) / 15, 0.5, 1.5)
                w = w * strength
            risk = w * 3.75 * vd[k]
            if heat is not None and sum(open_r) + risk > heat:
                continue
            orders -= 1
            if filled[k]:
                open_x.append(ex[k]); open_r.append(risk); taken.append(k)
                days, p = paths[k]
                idx = DATES.get_indexer(days)
                ok = idx >= 0
                p = p.copy(); p[-1] -= extra_cost
                np.add.at(pnl, idx[ok], w * p[ok]); np.add.at(occ, idx[ok], w)
        i = j
    t = s.iloc[taken]
    return pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.5), t

# %% Extra market data: bonds, gold, sector ETFs
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    X = yf.download(["VUSTX", "GC=F", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"],
                    start="1998-01-01", auto_adjust=True, progress=False)["Close"]
X = X.reindex(DATES).ffill()
BOND_RET = X["VUSTX"].pct_change().fillna(0); GOLD_RET = X["GC=F"].pct_change().fillna(0)
SECT = X[["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]]

# %% System B builders
ME = DATES[DATES.to_series().dt.month != DATES.to_series().shift(-1).dt.month]
WE = DATES[DATES.to_series().dt.isocalendar().week.values != DATES.to_series().shift(-1).dt.isocalendar().week.values]

def spy_gate(kind):
    sma = SPY.rolling(200).mean()
    if kind == "daily":
        g = (SPY > sma).astype(float)
    elif kind == "weekly":
        g = (SPY > sma).astype(float).where(DATES.isin(WE)).ffill()
    elif kind == "band":
        g = pd.Series(np.nan, index=DATES); g[SPY > sma * 1.02] = 1; g[SPY < sma * 0.98] = 0; g = g.ffill()
    elif kind == "tsmom":
        g = (SPY / SPY.shift(252) - 1 > 0).astype(float).where(DATES.isin(ME)).ffill()
    return g.shift(1).fillna(0)

def gate_cost(g):
    return g.diff().abs().fillna(0) * 0.0005

def resid_scores(dates, lookback=252, skip=21):
    R = np.log1p(RET.values); M = np.log1p(SPY_RET.values)
    out = {}
    for d in dates:
        t = pos_of[d]
        if t < lookback:
            continue
        r = R[t - lookback + 1:t + 1]; m = M[t - lookback + 1:t + 1]
        okc = np.isfinite(r).sum(0) >= lookback * 0.9
        r0 = np.where(np.isfinite(r), r, 0.0)
        mc = m - m.mean(); beta = (r0 - r0.mean(0)).T @ mc / (mc @ mc)
        res = r0 - np.outer(m, beta)
        form = res[: lookback - skip]
        sc = form.sum(0) / (form.std(0) * np.sqrt(len(form)) + 1e-12)
        sc[~okc] = np.nan
        out[d] = sc
    return pd.DataFrame(out, index=CLOSE.columns).T

MOM = CLOSE.shift(21) / CLOSE.shift(252) - 1
ELIG = (CLOSE > 5) & (DVOL > 20e6) & (CLOSE > CLOSE.rolling(200).mean())
ELIG_S = (CLOSE > 5) & (DVOL > 20e6)

def xs_book(score, reb, top=30, buffer=None, ls=0.0, weighting="equal", hurst_min=None):
    daily = np.zeros(len(DATES)); cost = np.zeros(len(DATES)); turn_total = 0.0
    hold, w_old = [], pd.Series(dtype=float)
    Rv = RET.fillna(0)
    rebs = [d for d in reb if d in score.index]
    for k, d in enumerate(rebs):
        el = ELIG.loc[d]
        if hurst_min is not None:
            el = el & (HURST.loc[d] > hurst_min)
        sc = score.loc[d][el].dropna()
        if len(sc) < top * 2:
            continue
        ranked = list(sc.sort_values(ascending=False).index)
        if buffer:
            keep = [h for h in hold if h in set(ranked[:buffer])]
            new = keep + [x for x in ranked if x not in keep][: top - len(keep)]
        else:
            new = ranked[:top]
        if weighting == "invvol":
            iv = 1 / VOLD.loc[d, new].replace(0, np.nan).fillna(VOLD.loc[d, new].median())
            w = iv / iv.sum()
        else:
            w = pd.Series(1 / len(new), index=new)
        a = pos_of[d] + 1
        b = pos_of[rebs[k + 1]] + 1 if k + 1 < len(rebs) else len(DATES)
        if a >= len(DATES):
            break
        lr = Rv.iloc[a:b][new].values @ w.values
        if ls > 0:
            ss = score.loc[d][ELIG_S.loc[d]].dropna().sort_values()
            shorts = list(ss.index[:top])
            lr = lr - ls * Rv.iloc[a:b][shorts].values.mean(1)
        daily[a:b] = lr
        tw = (w.reindex(w.index.union(w_old.index), fill_value=0) - w_old.reindex(w.index.union(w_old.index), fill_value=0)).abs().sum()
        tw += ls * 2 * 0.3 if ls > 0 else 0                     # rough short-side turnover
        cost[a] += tw * 0.001; turn_total += tw
        hold, w_old = new, w
    yrs = (DATES[-1] - DATES[0]).days / 365
    return pd.Series(daily - cost, index=DATES), round(turn_total / yrs, 1)

def sector_rotation(top=3):
    mom = SECT / SECT.shift(252) - 1
    rets = SECT.pct_change().fillna(0)
    daily = np.zeros(len(DATES)); cost = np.zeros(len(DATES)); hold = []; turn = 0.0
    rebs = [d for d in ME if mom.loc[d].notna().sum() >= 6]
    for k, d in enumerate(rebs):
        new = list(mom.loc[d].dropna().nlargest(top).index)
        a = pos_of[d] + 1; b = pos_of[rebs[k + 1]] + 1 if k + 1 < len(rebs) else len(DATES)
        if a >= len(DATES):
            break
        daily[a:b] = rets.iloc[a:b][new].mean(1).values
        ch = len(set(new) - set(hold)) / top * 2; cost[a] += ch * 0.0005; turn += ch; hold = new
    return pd.Series(daily - cost, index=DATES), round(turn / ((DATES[-1] - DATES[0]).days / 365), 1)

# %% Markov chains (expanding-window transition matrices, weekly steps, 4-week forecast)
def markov_forecast(states, n_states, steps=4):
    wk = states[DATES.isin(WE)].dropna().astype(int)
    counts = np.ones((n_states, n_states))
    fc = {}
    prev = None
    for d, s in wk.items():
        if prev is not None:
            counts[prev, s] += 1
        P = counts / counts.sum(1, keepdims=True)
        fc[d] = np.linalg.matrix_power(P, steps)[s]
        prev = s
    F = pd.DataFrame(fc).T.reindex(DATES).ffill().shift(1)
    return F

sma200 = SPY.rolling(200).mean(); vix_t = VIX_Y.shift(-1)          # vix_t = today's close (used with shift inside)
S1 = pd.Series(np.where(SPY > sma200, 0, np.where(vix_t > 25, 2, 1)), index=DATES).where(sma200.notna())
S2v = pd.Series(np.select([vix_t < 15, vix_t <= 25], [0, 1], 2), index=DATES).where(vix_t.notna())
# average pairwise correlation proxy among liquid stocks (60 days)
Rl = RET.where(DVOL > 20e6)
ew = Rl.mean(1); sig_i = Rl.rolling(60, min_periods=40).std()
N = Rl.notna().sum(1).clip(lower=2); m2 = (sig_i ** 2).mean(1); m1 = sig_i.mean(1)
RHO = ((ew.rolling(60).var() - m2 / N) / (m1 ** 2 - m2 / N)).clip(-1, 1)
q1 = RHO.expanding(252).quantile(1 / 3); q2 = RHO.expanding(252).quantile(2 / 3)
S2c = pd.Series(np.select([RHO < q1, RHO < q2], [0, 1], 2), index=DATES).where(q1.notna())
MK1 = markov_forecast(S1, 3); MK2v = markov_forecast(S2v, 3); MK2c = markov_forecast(S2c, 3)
P_UP = MK1[0].fillna(1); P_HIVOL = MK2v[2].fillna(0); P_HICORR = MK2c[2].fillna(0)
print(f"markov ready {time.time()-T0:.0f}s")

# %% Account
def account(a, b_unit, b_gate, c_pnl, markov="none", tactical=False, vt="none", vt_weekly=False,
            a_hedge=0.0, target=0.12):
    a_pnl, a_occ = a[0], a[1]
    up_bin = (b_gate > 0).astype(float)
    if markov == "none":
        mult, risk_off = pd.Series(1.0, index=DATES), 1 - up_bin
    elif markov == "chain1":
        mult, risk_off = (P_UP / 0.5).clip(0, 1), 1 - P_UP
    elif markov == "chain1+vol":
        mult, risk_off = (P_UP / 0.5).clip(0, 1) * (1 - P_HIVOL), 0.5 * (1 - P_UP) + 0.5 * P_HIVOL
    elif markov == "chain1+corr":
        mult, risk_off = (P_UP / 0.5).clip(0, 1) * (1 - P_HICORR), 0.5 * (1 - P_UP) + 0.5 * P_HICORR
    bw = (b_gate * mult * (1 - a_occ.shift(1).fillna(0))).clip(lower=0)
    if vt == "B":
        sb = (target / (b_unit.rolling(60).std() * np.sqrt(252))).clip(0.25, 1.0).shift(1).fillna(1)
        if vt_weekly:
            sb = sb.where(DATES.isin(WE)).ffill().fillna(1)
        bw = bw * sb
    free = (1 - a_occ - bw).clip(lower=0)
    tw = (0.2 * (risk_off > 0.5).astype(float)).clip(upper=free) if tactical else 0 * free
    tact = tw * (0.5 * BOND_RET + 0.5 * GOLD_RET)
    hedge = -a_hedge * a_occ * SPY_RET
    risky = a_pnl + bw * b_unit + c_pnl + tact + hedge
    gross = a_occ + bw + tw
    if vt == "global":
        vol = risky.rolling(60).std().shift(1) * np.sqrt(252)
        sc = (target / vol).clip(0.25, 1.0).fillna(1.0)
        if vt_weekly:
            sc = sc.where(DATES.isin(WE)).ffill().fillna(1)
        return sc * risky + (1 - sc * gross).clip(lower=0) * RF
    return risky + (1 - gross).clip(lower=0) * RF

def perf(d, a="2000-01-01", b="2100-01-01"):
    d = d[(d.index >= a) & (d.index <= b)]; rf = RF.loc[d.index]
    eq = (1 + d).cumprod(); yrs = len(d) / 252; yr = (1 + d).groupby(d.index.year).prod() - 1
    ex = d - rf
    return dict(CAGR=round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1), vol=round(d.std() * np.sqrt(252) * 100, 1),
                Sharpe=round(ex.mean() / ex.std() * np.sqrt(252), 2), MaxDD=round((eq / eq.cummax() - 1).min() * 100, 1),
                worst_yr=round(yr.min() * 100, 1), up_yrs=f"{(yr > 0).sum()}/{len(yr)}",
                beta=round(np.cov(d, SPY_RET.loc[d.index])[0, 1] / SPY_RET.loc[d.index].var(), 2))

def choose(family, variants):
    """variants: {name: daily_return_series}. Pick best DESIGN Sharpe; show design + check."""
    rows = {}
    for k, v in variants.items():
        TRIALS.append(f"{family}: {k}")
        rows[(k, "design")] = perf(v, *DESIGN); rows[(k, "check")] = perf(v, *CHECK)
    tab = pd.DataFrame(rows).T
    best = max(variants, key=lambda k: rows[(k, "design")]["Sharpe"])
    print(f"\n=== {family} ===  (chosen on design 2000-12: {best})"); print(tab)
    return best

# %% Part 0 — robustness of the current best BEFORE any change
A0 = sleeve(SA); C0 = sleeve(SC, 10, 0.04, gate=CRASH, descending=True)
gB = spy_gate("daily"); B_SPY = SPY_RET
cur = account(A0, B_SPY, gB, C0[0]) - gate_cost(gB)
print(f"\n##### PART 0: current best (A + B SPY-trend + C1), robustness BEFORE changes  ({time.time()-T0:.0f}s)")

def robustness(builder, label):
    rows = {"baseline": perf(builder())}
    rows["costs x2"] = perf(builder(extra_cost=0.002))
    rows["15 slots"] = perf(builder(slots=15)); rows["30 slots"] = perf(builder(slots=30))
    rows["crash VIX>20"] = perf(builder(crash_vix=20)); rows["crash VIX>30"] = perf(builder(crash_vix=30))
    base = builder()
    for s in ("2002-01-01", "2005-01-01"):
        rows[f"start {s[:4]}"] = perf(base, s)
    for a, b in [("2000-01-01", "2006-12-31"), ("2007-01-01", "2012-12-31"), ("2013-01-01", "2019-12-31"), ("2020-01-01", "2100")]:
        rows[f"only {a[:4]}-{b[:4] if b < '2100' else 'now'}"] = perf(base, a, b)
    print(f"\n--- robustness: {label} ---"); print(pd.DataFrame(rows).T)
    m = (1 + base.loc["2000":]).resample("ME").prod() - 1; ms = (1 + SPY_RET.loc["2000":]).resample("ME").prod() - 1
    rfm = (1 + RF.loc["2000":]).resample("ME").prod() - 1
    rng = np.random.default_rng(7); n = len(m); wins = 0; B_ = 2000
    for _ in range(B_):
        st = rng.integers(0, n - 12, n // 12); idx = np.concatenate([np.arange(s, s + 12) for s in st])
        a_ = (m.values - rfm.values)[idx]; b_ = (ms.values - rfm.values)[idx]
        wins += (a_.mean() / a_.std()) > (b_.mean() / b_.std())
    print(f"bootstrap (12-month blocks): Sharpe beats SPY in {wins / B_:.0%} of {B_} resamples")
    return base

def build_current(extra_cost=0.0, slots=20, crash_vix=25):
    a = A0 if (extra_cost == 0 and slots == 20) else sleeve(SA, slots, 1 / slots, extra_cost=extra_cost)
    gate = (~SPY_UP) & (VIX_Y > crash_vix)
    c = C0 if (crash_vix == 25 and extra_cost == 0) else sleeve(SC, 10, 0.04, gate=gate, descending=True, extra_cost=extra_cost)
    return account(a, B_SPY, gB, c[0]) - gate_cost(gB)

robustness(build_current, "CURRENT BEST, before changes")

# %% F1 — System A sizing, heat limit, fractal filter
print(f"\n##### IMPROVEMENTS  ({time.time()-T0:.0f}s)")
A_var = {}
for sz in ("equal", "invvol", "strength", "both"):
    for ht in (None, 0.06):
        A_var[f"{sz}{' + heat 6%' if ht else ''}"] = sleeve(SA, sizing=sz, heat=ht)
best_a = choose("F1 System A sizing / heat", {k: account(v, B_SPY, gB, C0[0]) - gate_cost(gB) for k, v in A_var.items()})
sz, ht = best_a.split(" + ")[0], (0.06 if "heat" in best_a else None)
A_var[best_a + " + Hurst<0.5"] = sleeve(SA, sizing=sz, heat=ht, hurst=("<", 0.5))
best_a = choose("F1b fractal filter on A", {k: account(A_var[k], B_SPY, gB, C0[0]) - gate_cost(gB)
                                            for k in (best_a, best_a + " + Hurst<0.5")})
A1 = A_var[best_a]
C1 = sleeve(SC, 10, 0.04, sizing=sz if sz != "strength" else "equal", heat=None, gate=CRASH, descending=True) \
     if sz in ("invvol", "both") else C0

# %% F2 — System B design (turnover reported)
print(f"({time.time()-T0:.0f}s) building B variants")
RS_M = resid_scores(ME); RS_W = resid_scores(WE)
Bv, turn = {}, {}
for kind in ("daily", "weekly", "band", "tsmom"):
    g = spy_gate(kind); Bv[f"SPY trend {kind}"] = (SPY_RET, g, gate_cost(g))
    turn[f"SPY trend {kind}"] = round(g.diff().abs().sum() / 26.9, 1)
for name, kw in {"XS momentum": dict(score=MOM, reb=ME), "residual momentum": dict(score=RS_M, reb=ME),
                 "residual + buffer 60": dict(score=RS_M, reb=ME, buffer=60),
                 "residual weekly": dict(score=RS_W, reb=WE),
                 "residual + fractal H>0.55": dict(score=RS_M, reb=ME, hurst_min=0.55),
                 "residual long-short 30%": dict(score=RS_M, reb=ME, ls=0.3)}.items():
    s, t = xs_book(**kw); Bv[name] = (s, gB, gate_cost(gB)); turn[name] = t
s, t = sector_rotation(); Bv["sector ETF rotation"] = (s, gB, gate_cost(gB)); turn["sector ETF rotation"] = t
print("\nAnnual turnover (one-way, × portfolio):", turn)
best_b = choose("F2 System B design", {k: account(A1, u, g, C1[0]) - c for k, (u, g, c) in Bv.items()})
B_unit, B_gate, B_cost = Bv[best_b]

# %% F3 — equal-risk weighting inside B (only if B holds stocks)
if best_b in ("XS momentum", "residual momentum", "residual + buffer 60", "residual weekly", "residual + fractal H>0.55", "residual long-short 30%"):
    kw = {"XS momentum": dict(score=MOM, reb=ME), "residual momentum": dict(score=RS_M, reb=ME),
          "residual + buffer 60": dict(score=RS_M, reb=ME, buffer=60), "residual weekly": dict(score=RS_W, reb=WE),
          "residual + fractal H>0.55": dict(score=RS_M, reb=ME, hurst_min=0.55),
          "residual long-short 30%": dict(score=RS_M, reb=ME, ls=0.3)}[best_b]
    s_iv, _ = xs_book(**kw, weighting="invvol")
    pick = choose("F3 B weighting", {"equal $": account(A1, B_unit, B_gate, C1[0]) - B_cost,
                                     "inverse-vol (equal risk)": account(A1, s_iv, B_gate, C1[0]) - B_cost})
    if pick.startswith("inverse"):
        B_unit = s_iv
else:
    print("\nF3 skipped: chosen B is not a stock portfolio")

# %% F4 — Markov chains, F5 — tactical bonds/gold, F6 — vol targeting / mild hedge
best_m = choose("F4 Markov chains", {m: account(A1, B_unit, B_gate, C1[0], markov=m) - B_cost
                                      for m in ("none", "chain1", "chain1+vol", "chain1+corr")})
best_t = choose("F5 tactical bonds/gold when risk-off", {f"tactical {t}": account(A1, B_unit, B_gate, C1[0], markov=best_m, tactical=t) - B_cost
                                                          for t in (False, True)})
tac = best_t.endswith("True")
vts = {"none": dict(vt="none"), "global daily": dict(vt="global"), "global weekly": dict(vt="global", vt_weekly=True),
       "B only daily": dict(vt="B"), "B only weekly": dict(vt="B", vt_weekly=True),
       "none + hedge 30% of A": dict(vt="none", a_hedge=0.3), "B only + hedge 30% of A": dict(vt="B", a_hedge=0.3)}
best_v = choose("F6 vol targeting / mild long-short", {k: account(A1, B_unit, B_gate, C1[0], markov=best_m, tactical=tac, **kw) - B_cost
                                                        for k, kw in vts.items()})

# %% Final account + robustness again
FINAL_CFG = dict(markov=best_m, tactical=tac, **vts[best_v])
print(f"\n##### FINAL: A={best_a} | B={best_b} | Markov={best_m} | tactical={tac} | vol={best_v}")
final = account(A1, B_unit, B_gate, C1[0], **FINAL_CFG) - B_cost
rows = {}
for lab, (a, b) in {"DESIGN 2000-12": DESIGN, "CHECK 2013-now": CHECK, "ALL": ALL}.items():
    rows[("FINAL", lab)] = perf(final, a, b); rows[("previous best", lab)] = perf(cur, a, b)
    rows[("SPY", lab)] = perf(SPY_RET, a, b)
print(pd.DataFrame(rows).T)

def build_final(extra_cost=0.0, slots=20, crash_vix=25):
    a = A1 if (extra_cost == 0 and slots == 20) else sleeve(SA, slots, 1 / slots, sizing=sz, heat=ht, extra_cost=extra_cost,
                                                           hurst=("<", 0.5) if "Hurst" in best_a else None)
    gate = (~SPY_UP) & (VIX_Y > crash_vix)
    c = C1 if (crash_vix == 25 and extra_cost == 0) else sleeve(SC, 10, 0.04, gate=gate, descending=True, extra_cost=extra_cost)
    return account(a, B_unit, B_gate, c[0], **FINAL_CFG) - B_cost * (2 if extra_cost else 1)

robustness(build_final, "FINAL, after changes")
yr = lambda s: ((1 + s.loc["2000":]).groupby(s.loc["2000":].index.year).prod() - 1) * 100
print("\nYear by year (%):"); print(pd.DataFrame({"FINAL": yr(final), "previous": yr(cur), "SPY": yr(SPY_RET)}).round(1).T)
print(f"\nversions tried in this file: {len(TRIALS)}  (add to TRIALS.md)   total time {time.time()-T0:.0f}s")

# %% Deflated Sharpe of the FINAL account, counting every version tried (TRIALS.md)
N_TRIALS = 150

from math import erf, sqrt
from statistics import NormalDist
ex = (final - RF).loc["2000":]
sr = ex.mean() / ex.std(); T = len(ex); sk = ex.skew(); ku = ex.kurt() + 3
sr_var = (1 - sk * sr + (ku - 1) / 4 * sr ** 2) / (T - 1)
g = 0.5772156649; nd = NormalDist()
sr0 = sqrt(sr_var) * ((1 - g) * nd.inv_cdf(1 - 1 / N_TRIALS) + g * nd.inv_cdf(1 - 1 / (N_TRIALS * np.e)))
print(f"\nDeflated Sharpe: annual Sharpe {sr*np.sqrt(252):.2f}, luck hurdle after {N_TRIALS} trials "
      f"{sr0*np.sqrt(252):.2f} → probability the edge is real {nd.cdf((sr - sr0) / sqrt(sr_var)):.1%}")
