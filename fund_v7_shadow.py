"""Shadow test (frozen rules untouched): can heat-equation / snap-back physics pick System A's bargains better?

System A today takes the day's signals in order of lowest RSI(2). This file keeps every A rule the same
(same signals, Hurst < 0.5 filter, 20 slots × 5%, max 5 per sector, same fills and exits) and changes ONLY
the order in which the day's bargains are taken:

  OU     snap-back model (Ornstein-Uhlenbeck = the heat equation with a spring): for each stock, from its
         past 250 days, how hard its price is pulled back to its 20-day average (κ) and how noisy it is (σ).
         Score = expected bounce over 5 days ÷ the noise expected over 5 days.
  FRAC   same expected bounce ÷ noise that spreads with the stock's own fractal speed: σ × 5^Hurst
         (normal heat spreads like √days; fractal markets spread at days^Hurst).
  FRESH  "refraction": the market just crossed into a nervous state — signals in the first days of a VIX>20
         episode go first.
  BOTH   fresh episodes first, each group ordered by FRAC.

Adopt rule (written before results, TRIALS.md row 25): A's average trade AND A-sleeve return must rise in
BOTH 2000–2012 and 2013–now. Even then: shadow book only until paper trading ends.
Run: python fund_v7_shadow.py   (~2 min, uses the backtest's cached trades)
"""
import glob, time, numpy as np, pandas as pd
T0 = time.time()
CACHE = "data_cache"
rows, closes = [], {}
for f in sorted(glob.glob(f"{CACHE}/fund2_*.pkl")):
    r, cl, _ = pd.read_pickle(f); rows += r; closes.update(cl)
SIG = pd.DataFrame(rows, columns=["sys", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])
vix, spy, irx = pd.read_pickle(sorted(glob.glob(f"{CACHE}/market_*.pkl"))[-1])
SPY = spy.Close.squeeze(); DATES = SPY.index
CLOSE = pd.DataFrame(closes).reindex(DATES)
LOGP = np.log(CLOSE.values.astype(float))
VIX_Y = vix.squeeze().shift(1).reindex(DATES, method="ffill")
SECT = pd.read_csv(f"{CACHE}/sectors.csv", keep_default_na=False).set_index("ticker").sector
SA = SIG[(SIG.sys == "A full") & (SIG.signal >= "1999-06-01")].copy()
print(f"{len(SA):,} A signals, {CLOSE.shape[1]} stocks ({time.time() - T0:.0f}s)")

# ---------------------------------------------------------------- per-signal features (past data only)
H_DAYS, W_OU, M_AVG = 5, 250, 20
r_idx = DATES.get_indexer(SA.signal); c_idx = CLOSE.columns.get_indexer(SA.ticker)
hurst = np.full(len(SA), np.nan); ou = np.full(len(SA), np.nan); frac = np.full(len(SA), np.nan)
kappa = np.full(len(SA), np.nan)
for j, (r, c) in enumerate(zip(r_idx, c_idx)):
    if c < 0 or r < W_OU + M_AVG + 2:
        continue
    p = LOGP[r - W_OU - M_AVG - 1:r + 1, c]
    if np.isnan(p).any():
        continue
    # variance-ratio Hurst exactly as the backtest (100 days, lag 10, pandas var ddof=1)
    q = p[-111:]
    v1 = np.var(np.diff(q)[-100:], ddof=1); v10 = np.var((q[10:] - q[:-10])[-100:], ddof=1)
    if v1 > 0 and v10 > 0:
        hurst[j] = np.clip(0.5 * np.log(v10 / (10 * v1)) / np.log(10) + 0.5, 0, 1)
    # snap-back (OU) on the deviation from the 20-day average: d[t+1]-d[t] = b·d[t] + noise
    avg = np.convolve(p, np.ones(M_AVG) / M_AVG, mode="valid")          # avg[k] = mean of p[k:k+20]
    d = p[M_AVG - 1:] - avg                                                 # deviation at each day
    x, y = d[:-1], np.diff(d)
    b = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    k = -b
    if not (0 < k < 2):
        continue
    sig = np.std(y - b * x, ddof=1)
    bounce = -d[-1] * (1 - np.exp(-k * H_DAYS))                            # expected snap-back in 5 days
    noise_ou = sig * np.sqrt((1 - np.exp(-2 * k * H_DAYS)) / (2 * k))      # OU spread after 5 days
    kappa[j] = k; ou[j] = bounce / noise_ou
    if np.isfinite(hurst[j]):
        frac[j] = bounce / (sig * H_DAYS ** hurst[j])                       # fractal spreading speed
SA["hurst"], SA["ou"], SA["frac"], SA["kappa"] = hurst, ou, frac, kappa
# refraction: how many days the market has been in the current VIX>20 episode (as known at the signal)
hi = (VIX_Y > 20).astype(int)
SA["age"] = (hi.groupby((hi == 0).cumsum()).cumsum()).reindex(SA.signal).values
print(f"features done ({time.time() - T0:.0f}s): OU score for {np.isfinite(ou).mean():.0%} of signals")

# ---------------------------------------------------------------- A sleeve, exactly the frozen rules, sort key varies
def sleeve(sig, key, slots=20, w=0.05, cap=5):
    s = sig[sig.hurst < 0.5].sort_values(["signal", key])
    sd = s.signal.values; sec = s.ticker.map(SECT).replace("", "Unknown").fillna("Unknown").values
    filled = s.filled.values; ex = s.exit.values; paths = s.path.values; rets = s.ret.values
    pnl = np.zeros(len(DATES)); open_x = []; taken = []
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
                open_x.append((ex[k], sec[k])); taken.append((d, rets[k]))
                days, p = paths[k]; idx = DATES.get_indexer(days); ok = idx >= 0
                np.add.at(pnl, idx[ok], w * p[ok])
        i = j
    return pd.Series(pnl, index=DATES), pd.DataFrame(taken, columns=["signal", "ret"])

SA["k_base"] = SA.rsi
SA["k_ou"] = np.where(np.isfinite(SA.ou), -SA.ou, 1e9 + SA.rsi)        # unscored signals go last, by RSI
SA["k_frac"] = np.where(np.isfinite(SA.frac), -SA.frac, 1e9 + SA.rsi)
SA["k_fresh"] = SA.age.clip(upper=1e6) * 100 + SA.rsi                   # fresh episodes first, then RSI
SA["k_both"] = np.where(SA.age <= 10, 0, 1e10) + SA.k_frac              # fresh (≤ 10 days) first, then FRAC
VERS = {"base (RSI order, frozen)": "k_base", "OU snap-back": "k_ou", "OU + fractal speed": "k_frac",
        "refraction (fresh first)": "k_fresh", "fresh first + fractal": "k_both"}

def stats(pnl, tr, a, b):
    p = pnl[a:b]; t = tr[(tr.signal >= a) & (tr.signal <= b)]
    return dict(sleeve_ret=(1 + p).prod() ** (252 / len(p)) - 1, avg_trade=t.ret.mean(), win=(t.ret > 0).mean(), trades=len(t))

out, base_pnl = [], None
for name, key in VERS.items():
    pnl, tr = sleeve(SA, key)
    if base_pnl is None:
        base_pnl = pnl
    for per, (a, b) in {"2000-12": ("2000-01-01", "2012-12-31"), "2013-now": ("2013-01-01", "2100-01-01")}.items():
        out.append(dict(version=name, period=per, **stats(pnl, tr, a, b)))
R = pd.DataFrame(out)

# check: the base reproduces the frozen backtest's A sleeve
try:
    XA = pd.read_pickle("models/frozen_model.pkl")["backtest"]["X"]["A"]
    print(f"base vs frozen backtest A sleeve: daily correlation {base_pnl.reindex(XA.index).corr(XA):.4f}")
except Exception as e:
    print("frozen model not available for the reproduction check:", e)

# per-trade view: does each score sort trades by their result?  (filled trades that pass Hurst < 0.5)
F = SA[SA.filled & (SA.hurst < 0.5)].copy()
F["period"] = np.where(F.signal <= "2012-12-31", "2000-12", "2013-now")
diag = []
for col in ["rsi", "ou", "frac"]:
    g = F.dropna(subset=[col]).copy()
    g["q"] = g.groupby("period")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    t = g.groupby(["period", "q"]).ret.mean().unstack()
    for per in t.index:
        diag.append(dict(score=col, period=per, **{f"Q{int(q) + 1}": t.loc[per, q] for q in t.columns}))
D = pd.DataFrame(diag)
F["age_b"] = pd.cut(F.age, [0, 2, 5, 10, 20, 60, 1e6], labels=["1-2", "3-5", "6-10", "11-20", "21-60", ">60"])
AGE = F.groupby(["period", "age_b"], observed=True).ret.agg(["mean", "count"]).unstack(0)

pd.set_option("display.width", 200)
print("\nA sleeve by pick order (same signals, fills, exits, slots, sector cap):")
print(R.assign(sleeve_ret=R.sleeve_ret.map("{:.1%}".format), avg_trade=R.avg_trade.map("{:+.2%}".format),
               win=R.win.map("{:.1%}".format)).to_string(index=False))
print("\nAverage trade by score quintile (Q1 = lowest score; RSI: Q1 = most oversold):")
print(D.set_index(["score", "period"]).map(lambda v: f"{v:+.2%}").to_string())
print("\nAverage trade by days into the VIX>20 episode:")
print(AGE.to_string(float_format=lambda v: f"{v:+.4f}" if abs(v) < 1 else f"{v:.0f}"))
base = R[R.version.str.startswith("base")].set_index("period")
print("\nAdopt rule (avg trade AND sleeve return up in BOTH periods):")
for name in list(VERS)[1:]:
    v = R[R.version == name].set_index("period")
    ok = all((v.loc[p, "avg_trade"] > base.loc[p, "avg_trade"]) and (v.loc[p, "sleeve_ret"] > base.loc[p, "sleeve_ret"]) for p in base.index)
    print(f"  {name:28s} {'PASS → shadow book' if ok else 'reject'}")
R.to_csv("out/v7_shadow_results.csv", index=False)
SA[["ticker", "signal", "ou", "frac", "k_ou", "k_frac", "kappa", "age"]].to_pickle(f"{CACHE}/v7_scores.pkl")   # used by fund_v7_fund.py
print(f"\ndone in {time.time() - T0:.0f}s")
