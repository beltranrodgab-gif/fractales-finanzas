# %% [markdown]
# # Fund engine — Systems A + B + C, one account
#
# Universe: all liquid US common stocks (Nasdaq Trader list, ~5,200 symbols; free yfinance data,
# survivors only → optimistic until re-run on Sharadar). Everything below was fixed BEFORE the
# first run (2026-12-05). Where two versions are compared, the choice is made on DESIGN years
# 2000–2012 only and then reported on CHECK years 2013–now.
#
# **System A — dip buyer (v4):** close > 200-day avg, price > $5, 20-day $volume > $10M,
#   yesterday's VIX > 20, RSI(2) < 15 → limit buy at close − 0.5×ATR(10), next day only.
#   Exit RSI(2) > 65 or 10 days (next open), stop entry − 3×ATR. 20 positions × 5%.
#   Versions: "full exit" vs "sell half at RSI>65, let half run to 10 days".
# **System B — trend follower:** month-end, rank stocks (price > $5, $volume > $20M,
#   above 200-day avg) by 12-month return skipping the last month; hold top 30 equally.
#   Only while SPY > its 200-day average; otherwise cash. Versions: momentum stocks vs plain SPY.
# **System C — crash protector:** only in crash regime (SPY < 200-day avg AND yesterday's
#   VIX > 25). Versions: (C1) short bounces in falling stocks: below 200-day avg, RSI(2) > 85,
#   $volume > $20M → limit short at close + 0.5×ATR, cover RSI(2) < 35 or 10 days, stop
#   entry + 3×ATR, 10 positions × 4%, borrow fee 3%/yr; (C2) short SPY with 30% of the account.
# **Account:** A gets first call on money, B gets what A isn't using (when B is on), idle cash
#   earns the 13-week T-bill rate. Volatility target 12%/yr from the last 60 days (scale 0.25–1.0).
#   Leverage up to 1.5× ONLY while the account's trailing 3-year Sharpe > 1.2; borrowing costs
#   T-bill + 1.5%. Costs per side: 0.05% if $volume ≥ $50M else 0.10%; shorts +0.05%.
#
# Colab: `!pip install yfinance` then Run all (~15 min first run; cached afterwards).

# %%
import numpy as np, pandas as pd, yfinance as yf, warnings, io, contextlib, os, urllib.request
from math import erf, sqrt, log
warnings.filterwarnings("ignore")
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
CACHE = "data_cache"; os.makedirs(CACHE, exist_ok=True)
START = "1998-01-01"
# Fill realism (2026-12-05 update). "strict" (default): a limit only fills if price trades 0.1%
# THROUGH it; shorts only in stocks with $volume >= $50M and borrow fee 5%/yr.
# "loose" reproduces the original runs (touch = fill, $20M, 3%/yr).
FILLS = os.environ.get("FILLS", "strict")
FILL_PEN, C_DV, C_BORROW, CACHE_PREFIX = (0.001, 50e6, 0.05, "fund2") if FILLS == "strict" else (0.0, 20e6, 0.03, "fund")
A_VARIANTS = os.environ.get("A_VARIANTS") == "1"        # row 86: extra A entry variants (own cache files)
if A_VARIANTS:
    CACHE_PREFIX += "v"
DESIGN, CHECK = ("2000-01-01", "2012-12-31"), ("2013-01-01", "2100-01-01")

class _Quiet:
    def __enter__(self):
        self.a = contextlib.redirect_stdout(io.StringIO()); self.b = contextlib.redirect_stderr(io.StringIO())
        self.a.__enter__(); self.b.__enter__()
    def __exit__(self, *e):
        self.b.__exit__(*e); self.a.__exit__(*e)

# %% Market data
def _market():
    """SPY, VIX, T-bill with retries (Yahoo sometimes returns empty data); cached for the day."""
    import time, datetime
    f = f"{CACHE}/market_{datetime.date.today().isoformat()}.pkl"
    if os.path.exists(f):
        return pd.read_pickle(f)
    for attempt in range(6):
        with _Quiet():
            vix = yf.download("^VIX", start=START, progress=False, auto_adjust=True)["Close"].squeeze()
            spy = yf.download("SPY", start=START, progress=False, auto_adjust=True)
            irx = yf.download("^IRX", start=START, progress=False, auto_adjust=True)["Close"].squeeze()
        if min(len(vix.dropna()), len(spy.dropna()), len(irx.dropna())) > 5000:
            pd.to_pickle((vix, spy, irx), f)
            return vix, spy, irx
        time.sleep(10 * (attempt + 1))
    raise RuntimeError("Yahoo returned incomplete SPY/VIX/T-bill data 6 times; try again later")
VIX, SPYdf, IRX = _market()
SPY = SPYdf.Close.squeeze(); DATES = SPY.index
VIX_Y = VIX.shift(1).reindex(DATES, method="ffill")
SPY_UP = (SPY > SPY.rolling(200).mean()).shift(1).fillna(False)          # known before today's open
CRASH = (~SPY_UP) & (VIX_Y > 25)
RF = (IRX.reindex(DATES, method="ffill").shift(1) / 100 / 252).fillna(0)  # daily T-bill return
SPY_RET = SPY.pct_change().fillna(0)

# %% Universe
def us_universe():
    path = f"{CACHE}/nasdaqtraded.txt"
    if not os.path.exists(path):
        urllib.request.urlretrieve("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt", path)
    df = pd.read_csv(path, sep="|", keep_default_na=False)[:-1]
    df = df[(df.ETF == "N") & (df["Test Issue"] == "N") & (df["Nasdaq Traded"] == "Y")
            & df["Listing Exchange"].isin(["Q", "N", "A"])]
    name = df["Security Name"].str.lower()
    keep = (name.str.contains("common stock|ordinary shares|class a|class b|common shares")
            & ~name.str.contains("warrant|right|unit|preferred|depositary|notes|debenture|%"))
    return sorted(s.replace(".", "-") for s in df[keep].Symbol if s and "$" not in s)

# %% Trade simulator (long or short, optional sell-half), returns daily P&L path per unit of weight
def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def simulate(tag, t, D, O, H, L, C, A, R, mask, cost, side, half, exit_rsi, borrow_day=0.0, entry=0.5, max_hold=10):
    # entry: limit depth in ATR (frozen 0.5) or "open" (buy at the next open, always filled) — TRIALS row 86 (longs only)
    out, n, i = [], len(D), 0
    while i < n - 2:
        if not mask[i] or np.isnan(A[i]):
            i += 1; continue
        e = i + 1
        if side == 1 and entry == "open":
            en = O[e]; st = en - 3 * A[i]
        elif side == 1:
            lim = C[i] - entry * A[i]
            if L[e] > lim * (1 - FILL_PEN):
                out.append((tag, t, D[i], R[i], False, None, None, np.nan, None)); i += 1; continue
            en = min(O[e], lim); st = en - 3 * A[i]
        else:
            lim = C[i] + 0.5 * A[i]
            if H[e] < lim * (1 + FILL_PEN):
                out.append((tag, t, D[i], R[i], False, None, None, np.nan, None)); i += 1; continue
            en = max(O[e], lim); st = en + 3 * A[i]
        k = cost[i]
        rem, realized, half_done, pending = 1.0, 0.0, False, None      # pending = fraction to sell at next open
        v_prev, days, pnl, j, done = 1.0, [], [], e, False
        while j < n:
            if pending is not None and j > e:                             # sell at today's open
                realized += pending * side * (O[j] / en - 1); rem -= pending; pending = None
            hit_stop = (L[j] <= st) if side == 1 else (H[j] >= st)
            if rem > 0 and hit_stop:
                px = st if j == e else (min(O[j], st) if side == 1 else max(O[j], st))
                realized += rem * side * (px / en - 1); rem = 0
            v = 1 + realized + rem * side * (C[j] / en - 1) - borrow_day * (j - e + 1) * (side == -1)
            days.append(D[j]); pnl.append(v - v_prev); v_prev = v
            if rem <= 1e-9:
                done = True; break
            if j + 1 >= n:
                break
            held = j - e + 1
            bounce = (R[j] > exit_rsi) if side == 1 else (R[j] < exit_rsi)
            if held >= max_hold or (bounce and not half):
                pending = rem
            elif half and bounce and not half_done:
                pending = 0.5; half_done = True
            j += 1
        if not done:
            break
        pnl[-1] -= 2 * k
        out.append((tag, t, D[i], R[i], True, D[e], D[j], v_prev - 1 - 2 * k, (pd.DatetimeIndex(days), np.array(pnl))))
        i = j
    return out

def stock_pass(t, df):
    c, o, h, l, v = df.Close, df.Open, df.High, df.Low, df.Volume
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(10).mean(); dv = (c * v).rolling(20).mean(); r2 = rsi(c)
    sma200 = c.rolling(200).mean(); vix = VIX_Y.reindex(df.index, method="ffill")
    cost = np.where(dv.values >= 50e6, 0.0005, 0.001)
    args = (df.index, o.values, h.values, l.values, c.values, atr.values, r2.values)
    a_mask = ((c > sma200) & (c > 5) & (dv > 10e6) & (vix > 20) & (r2 < 15)).values
    c_mask = ((c < sma200) & (c > 5) & (dv > C_DV) & (vix > 20) & (r2 > 85)).values
    rows = simulate("A full", t, *args, a_mask, cost, 1, False, 65)
    rows += simulate("A half", t, *args, a_mask, cost, 1, True, 65)
    if A_VARIANTS:                                    # TRIALS row 86: same bars, shallower entries
        rows += simulate("A full e25", t, *args, a_mask, cost, 1, False, 65, entry=0.25)
        rows += simulate("A full open", t, *args, a_mask, cost, 1, False, 65, entry="open")
        rows += simulate("A full fast", t, *args, a_mask, cost, 1, False, 50, max_hold=5)   # row 102: faster exits
    rows += simulate("C1 short", t, *args, c_mask, cost + 0.0005, -1, False, 35, borrow_day=C_BORROW / 252)
    return rows, c.astype("float32"), dv.astype("float32")

def load_all(syms, chunk=200):
    rows, closes, dvols = [], {}, {}
    for s in range(0, len(syms), chunk):
        f = f"{CACHE}/{CACHE_PREFIX}_{s:05d}.pkl"
        if os.path.exists(f):
            r, cl, dvl = pd.read_pickle(f)
        else:
            part = syms[s:s + chunk]
            with _Quiet():
                raw = yf.download(part, start=START, auto_adjust=True, progress=False, group_by="ticker", threads=True)
            r, cl, dvl = [], {}, {}
            for t in part:
                try:
                    df = raw[t].dropna()
                except KeyError:
                    continue
                df = df[(df.Open > 0) & (df.High >= df.Low)]
                if len(df) > 300:
                    rr, cc, dd = stock_pass(t, df); r += rr; cl[t] = cc; dvl[t] = dd
            pd.to_pickle((r, cl, dvl), f)
            print(f"  {min(s + chunk, len(syms))}/{len(syms)} tickers", flush=True)
        rows += r; closes.update(cl); dvols.update(dvl)
    sig = pd.DataFrame(rows, columns=["sys", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])
    return sig, pd.DataFrame(closes).reindex(DATES), pd.DataFrame(dvols).reindex(DATES)

def load_stock_cache(path):
    """TRIALS rows 64-66: stock data from another cache in the fund2 format (e.g. data_cache/tiingo_fund2), keeping only
    stocks that pass price > $5 and $volume > $10M on at least one day (A, B and C can never trade the others)."""
    import glob as _g
    rows, closes, dvols = [], {}, {}
    for f in sorted(_g.glob(f"{path}/{CACHE_PREFIX}_*.pkl")):
        r, cl, dvl = pd.read_pickle(f)
        keep = {t for t in cl if ((cl[t] > 5) & (dvl[t].reindex(cl[t].index) > 10e6)).any()}
        rows += [x for x in r if x[1] in keep]
        closes.update({t: cl[t] for t in keep}); dvols.update({t: dvl[t] for t in keep})
    sig = pd.DataFrame(rows, columns=["sys", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])
    return sig, pd.DataFrame(closes).reindex(DATES), pd.DataFrame(dvols).reindex(DATES)

if os.environ.get("STOCK_CACHE"):
    SIG, CLOSE, DVOL = load_stock_cache(os.environ["STOCK_CACHE"])
else:
    SYMS = us_universe()[: int(os.environ.get("MAX_SYMS", "100000"))]
    SIG, CLOSE, DVOL = load_all(SYMS)
if os.environ.get("A_ENTRY"):                          # row 86: run the fund with a variant's A trade list
    _v = f"A full {os.environ['A_ENTRY']}"
    assert (SIG.sys == _v).any(), f"no {_v} trades (build the cache with A_VARIANTS=1)"
    SIG = pd.concat([SIG[SIG.sys != "A full"], SIG[SIG.sys == _v].assign(sys="A full")], ignore_index=True)
print(f"{CLOSE.shape[1]} stocks with data; {SIG.filled.sum():,} filled trades in total")

# %% System A and C1 sleeves: slot-limited accounts built from the trade list
def sleeve(sig, slots, weight, gate=None, ascending=True):
    sig = sig[sig.signal >= "1999-06-01"]
    if gate is not None:
        sig = sig[sig.signal.map(gate).fillna(False).astype(bool)]
    sig = sig.sort_values(["signal", "rsi"], ascending=[True, ascending])
    pnl = pd.Series(0.0, index=DATES); occ = pd.Series(0.0, index=DATES)
    open_until, taken = [], []
    for d, grp in sig.groupby("signal"):
        open_until = [x for x in open_until if x > d]
        for _, r in grp.head(max(slots - len(open_until), 0)).iterrows():
            if r.filled:
                open_until.append(r.exit); taken.append(r)
    for r in taken:
        days, p = r.path
        pnl.loc[days] += weight * p; occ.loc[days] += weight
    return pnl, occ, pd.DataFrame(taken)

A = {v: sleeve(SIG[SIG.sys == v], 20, 0.05) for v in ("A full", "A half")}
C1 = sleeve(SIG[SIG.sys == "C1 short"], 10, 0.04, gate=CRASH, ascending=False)

# %% System B: monthly momentum (top 30) vs plain SPY, both only while SPY is in an uptrend
def momentum_b(top=30):
    ret = CLOSE.pct_change()
    mom = CLOSE.shift(21) / CLOSE.shift(252) - 1
    ok = (CLOSE > 5) & (DVOL > 20e6) & (CLOSE > CLOSE.rolling(200).mean())
    month_end = DATES[DATES.to_series().dt.month != DATES.to_series().shift(-1).dt.month]
    daily = pd.Series(0.0, index=DATES); hold = []; turn = pd.Series(0.0, index=DATES)
    pos = {d: i for i, d in enumerate(DATES)}
    for k, d in enumerate(month_end):
        sc = mom.loc[d][ok.loc[d]].dropna()
        new = list(sc.nlargest(top).index)
        nxt = month_end[k + 1] if k + 1 < len(month_end) else DATES[-1]
        a, b = pos[d] + 1, pos[nxt] + 1
        if a >= len(DATES) or not new:
            hold = new; continue
        window = DATES[a:b]
        daily.loc[window] = ret.loc[window, new].mean(axis=1).fillna(0).values
        changed = len(set(new) - set(hold)) / top if hold else 1.0
        turn.loc[DATES[a]] = changed * 2 * 0.001
        hold = new
    return daily - turn

B = {"B momentum": momentum_b(), "B SPY": SPY_RET.copy()}
C2_pnl = -0.30 * SPY_RET * CRASH - 0.30 * CRASH.astype(float).diff().abs().fillna(0) * 0.0005
C = {"C1 short bounces": C1[0], "C2 short SPY 30%": C2_pnl}
C_OCC = {"C1 short bounces": C1[1], "C2 short SPY 30%": 0.30 * CRASH.astype(float)}

# %% Metrics
def perf(d, a="2000-01-01", b="2100-01-01"):
    d = d[(d.index >= a) & (d.index <= b)]; rf = RF[(RF.index >= a) & (RF.index <= b)]
    eq = (1 + d).cumprod(); yrs = len(d) / 252
    yr = (1 + d).groupby(d.index.year).prod() - 1
    ex = d - rf
    beta = np.cov(d, SPY_RET.loc[d.index])[0, 1] / SPY_RET.loc[d.index].var()
    return dict(CAGR=round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1), vol=round(d.std() * np.sqrt(252) * 100, 1),
                Sharpe=round(ex.mean() / ex.std() * np.sqrt(252), 2), MaxDD=round((eq / eq.cummax() - 1).min() * 100, 1),
                worst_year=round(yr.min() * 100, 1), years_up=f"{(yr > 0).sum()}/{len(yr)}",
                beta=round(beta, 2), eur10k=int(10000 * eq.iloc[-1]))

# %% Choose each version on DESIGN years only
def account(a_key, b_key, c_key, vol_target=True, allow_lev=True, target=0.12):
    a_pnl, a_occ, _ = A[a_key]
    b_w = SPY_UP.astype(float) * (1 - a_occ.shift(1).fillna(0)).clip(lower=0)
    risky = a_pnl + b_w * B[b_key] + C[c_key]
    gross = a_occ + b_w
    if not vol_target:
        return risky + (1 - gross).clip(lower=0) * RF, dict(a=a_pnl, b=b_w * B[b_key], c=C[c_key])
    vol = risky.rolling(60).std().shift(1) * np.sqrt(252)
    scale = (target / vol).clip(0.25, 1.0).fillna(1.0)
    if allow_lev:
        base = scale * risky + (1 - scale * gross).clip(lower=0) * RF
        ex = base - RF
        sharpe3y = (ex.rolling(756).mean() / ex.rolling(756).std() * np.sqrt(252)).shift(1)
        cap = pd.Series(np.where(sharpe3y > 1.2, 1.5, 1.0), index=DATES)
        scale = (target / vol).clip(0.25, cap).fillna(1.0)
    cash = 1 - scale * gross
    total = scale * risky + cash.clip(lower=0) * RF + cash.clip(upper=0) * (RF + 0.015 / 252)
    return total, dict(a=scale * a_pnl, b=scale * b_w * B[b_key], c=scale * C[c_key], scale=scale)

print("\n=== Version choice on DESIGN years 2000-2012 (no vol target) ===")
choice = {}
for name, keys in {"A": [("A full", "B SPY", "C2 short SPY 30%"), ("A half", "B SPY", "C2 short SPY 30%")],
                   "B": [("A full", "B SPY", "C2 short SPY 30%"), ("A full", "B momentum", "C2 short SPY 30%")],
                   "C": [("A full", "B SPY", "C1 short bounces"), ("A full", "B SPY", "C2 short SPY 30%")]}.items():
    best = None
    for k in keys:
        p = perf(account(*k, vol_target=False)[0], *DESIGN)
        lab = {"A": k[0], "B": k[1], "C": k[2]}[name]
        print(f"  {name}: {lab:20s} {p}")
        if best is None or p["Sharpe"] > best[0]:
            best = (p["Sharpe"], lab)
    choice[name] = best[1]
print("chosen on design years:", choice)

# %% Results
FINAL = (choice["A"], choice["B"], choice["C"])
rows = {}
for per_name, (a, b) in {"DESIGN 2000-12": DESIGN, "CHECK 2013-now": CHECK, "ALL 2000-now": ("2000-01-01", "2100-01-01")}.items():
    rows[("A only (cash idle)", per_name)] = perf(A[FINAL[0]][0] + (1 - A[FINAL[0]][1]) * RF, a, b)
    rows[("A + B", per_name)] = perf(account(FINAL[0], FINAL[1], "C2 short SPY 30%", vol_target=False)[0]
                                     - C["C2 short SPY 30%"], a, b)
    rows[("A + B + C", per_name)] = perf(account(*FINAL, vol_target=False)[0], a, b)
    rows[("A + B + C + vol target", per_name)] = perf(account(*FINAL, allow_lev=False)[0], a, b)
    rows[("A + B + C + vol target + lev rule", per_name)] = perf(account(*FINAL)[0], a, b)
    rows[("SPY buy & hold", per_name)] = perf(SPY_RET, a, b)
print("\n=== Account results ==="); print(pd.DataFrame(rows).T)

TOT, PARTS = account(*FINAL)
print(f"\nLeverage above 1.0x used on {(PARTS['scale'] > 1.0).loc['2000':].mean():.0%} of days; "
      f"average scale {PARTS['scale'].loc['2000':].mean():.2f}")

yr = lambda s: ((1 + s.loc["2000":]).groupby(s.loc["2000":].index.year).prod() - 1) * 100
Y = pd.DataFrame({"TOTAL": yr(TOT), "from A": PARTS["a"].loc["2000":].groupby(PARTS["a"].loc["2000":].index.year).sum() * 100,
                  "from B": PARTS["b"].loc["2000":].groupby(PARTS["b"].loc["2000":].index.year).sum() * 100,
                  "from C": PARTS["c"].loc["2000":].groupby(PARTS["c"].loc["2000":].index.year).sum() * 100,
                  "SPY": yr(SPY_RET)}).round(1)
print("\nYear by year (%):"); print(Y)
print("\nAverage per year from each system (%):", Y[["from A", "from B", "from C"]].mean().round(2).to_dict())

for k, (pnl, occ, P) in {**A, "C1 short bounces": C1}.items():
    P = P[P.signal >= "2000-01-01"]
    print(f"{k}: {len(P)/26.9:.0f} trades/yr, win {(P.ret > 0).mean():.1%}, EV {P.ret.mean()*100:+.2f}%")

# %% Deflated Sharpe ratio (Bailey & Lopez de Prado), counting every version tried so far
N_TRIALS = 116      # see TRIALS.md
def norm_cdf(x): return 0.5 * (1 + erf(x / sqrt(2)))
def norm_ppf(p):    # Acklam approximation
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    q = sqrt(-2 * log(p)) if p < 0.02425 else None
    if q is not None:
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - 0.02425:
        return -norm_ppf(1 - p)
    q = p - 0.5; r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)

ex = (TOT - RF).loc["2000":]
sr = ex.mean() / ex.std(); T = len(ex); sk = ex.skew(); ku = ex.kurt() + 3
sr_var = (1 - sk * sr + (ku - 1) / 4 * sr ** 2) / (T - 1)
g = 0.5772156649
sr0 = sqrt(sr_var) * ((1 - g) * norm_ppf(1 - 1 / N_TRIALS) + g * norm_ppf(1 - 1 / (N_TRIALS * np.e)))
dsr = norm_cdf((sr - sr0) / sqrt(sr_var))
print(f"\nDeflated Sharpe: annual Sharpe {sr*np.sqrt(252):.2f}, hurdle after {N_TRIALS} trials "
      f"{sr0*np.sqrt(252):.2f} → probability the edge is real {dsr:.1%}")
