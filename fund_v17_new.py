"""TRIALS.md rows 47-49 (shadow; rules written before results).

47 panic dip-buying on 45 ETFs (System A's rule; no single-company blow-ups), fund + 0.5 × sleeve
48 index dips in calm uptrends (SPY, QQQ; VIX ≤ 20, RSI(2) < 10), fund + 0.5 × sleeve
49 trend at several speeds (1/3/6/12 months) on sleeve M's 10 markets, replaces M in the engine
Run: python fund_v17_new.py   (~8 min; downloads ETF prices once into data_cache/etf_prices.pkl)
"""
import io, os, time, warnings, contextlib, numpy as np, pandas as pd, yfinance as yf
warnings.filterwarnings("ignore")
from prob_model import rsi
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

ETFS = ("XLB XLE XLF XLI XLK XLP XLU XLV XLY EWA EWC EWG EWH EWJ EWU EWZ EWW EWS EWT EWY EWQ EWL EWP EWI EWN EWD EWK EWO EWM "
        "EZA EEM EFA IWM QQQ DIA MDY TLT IEF LQD TIP GLD SLV USO DBC IYR").split()
f = "data_cache/etf_prices.pkl"
if os.path.exists(f):
    EDF = pd.read_pickle(f)
else:
    with contextlib.redirect_stderr(io.StringIO()):
        raw = yf.download(ETFS + ["SPY"], start="1998-01-01", auto_adjust=True, progress=False, group_by="ticker", threads=True)
    EDF = {t: raw[t].dropna() for t in ETFS + ["SPY"] if t in raw.columns.get_level_values(0) and len(raw[t].dropna()) > 300}
    pd.to_pickle(EDF, f)
log(f"{len(EDF)} ETFs loaded")

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, run6, RF, DATES, BASE, M_VER = NS["g"], NS["run6"], NS["RF"], NS["DATES"], NS["BASE"], NS["M_VER"]
FUT_DRAG = g["FUT_DRAG"]
VIX_Y = pd.read_pickle("data_cache/vol_iVIX.pkl").Close.shift(1)
r0, *_ = run6(a_key="sector cap", fomc=True, return_parts=True)
log("engine loaded")

# ================================================================ 47 ETF panic dips (System A's rule)
def simulate(t, D, O, H, L, C, A, R, mask, cost):
    out, n, i = [], len(D), 0
    while i < n - 2:
        if not mask[i] or np.isnan(A[i]):
            i += 1; continue
        e = i + 1; lim = C[i] - 0.5 * A[i]
        if L[e] > lim * (1 - 0.001):
            i += 1; continue
        en = min(O[e], lim); st = en - 3 * A[i]
        realized, rem, pending = 0.0, 1.0, False
        v_prev, days, pnl, j, done = 1.0, [], [], e, False
        while j < n:
            if pending and j > e:
                realized += rem * (O[j] / en - 1); rem = 0
            if rem > 0 and L[j] <= st:
                realized += rem * ((st if j == e else min(O[j], st)) / en - 1); rem = 0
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
        pnl[-1] -= 2 * cost
        out.append((t, D[i], R[i], D[j], v_prev - 1 - 2 * cost, (pd.DatetimeIndex(days), np.array(pnl))))
        i = j
    return out

rows = []
for t in ETFS:
    if t not in EDF:
        continue
    df = EDF[t]; df = df[(df.Open > 0) & (df.High >= df.Low)]
    c, o, h, l, v = df.Close, df.Open, df.High, df.Low, df.Volume
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(10).mean(); dv = (c * v).rolling(20).mean(); r2 = rsi(c); lp = np.log(c)
    hu = (0.5 * np.log(lp.diff(10).rolling(100).var() / (10 * lp.diff().rolling(100).var())) / np.log(10) + 0.5).clip(0, 1)
    vy = VIX_Y.reindex(df.index, method="ffill")
    mask = ((c > c.rolling(200).mean()) & (c > 5) & (dv > 10e6) & (vy > 20) & (r2 < 15) & (hu < 0.5)).values
    rows += simulate(t, df.index, o.values, h.values, l.values, c.values, atr.values, r2.values, mask, 0.0005)
ET = pd.DataFrame(rows, columns=["ticker", "signal", "rsi", "exit", "ret", "path"]).sort_values(["signal", "rsi"])
pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES)); open_x = []
for d, grp in ET.groupby("signal", sort=True):
    open_x = [x for x in open_x if x > d]; free = 10 - len(open_x)
    for _, r in grp.head(max(free, 0)).iterrows():
        open_x.append(r.exit); days, p = r.path
        idx = np.searchsorted(DATES.values, days.values); ok = idx < len(DATES)
        np.add.at(pnl, idx[ok], 0.10 * p[ok]); np.add.at(occ, idx[ok], 0.10)
ETF_UNIT = pd.Series(pnl, index=DATES) - pd.Series(occ, index=DATES).clip(upper=1.0) * RF
r47 = r0 + 0.5 * ETF_UNIT
log(f"47: {len(ET):,} ETF trades, win {(ET.ret > 0).mean():.1%}, avg {ET.ret.mean():+.2%}, worst 5% {ET.ret.quantile(0.05):+.2%}, "
    f"biggest loss {ET.ret.min():+.1%}")

# ================================================================ 48 index dips in calm uptrends
units = []
for t in ["SPY", "QQQ"]:
    df = EDF[t] if t in EDF else None
    if df is None:
        continue
    c, o = df.Close, df.Open; r2 = rsi(c); vy = VIX_Y.reindex(df.index, method="ffill")
    sig = ((vy <= 20) & (c > c.rolling(200).mean()) & (r2 < 10)).values
    ex = (c > c.rolling(5).mean()).values
    pos = np.zeros(len(df)); inpos, held = False, 0
    for i in range(len(df) - 1):
        if inpos:
            held += 1
            if ex[i] or held >= 10:
                inpos = False                                   # exit at next open
        elif sig[i]:
            inpos, held = True, 0                               # enter at next open
        pos[i + 1] = 1.0 if inpos else 0.0
    P = pd.Series(pos, index=df.index)
    # open-to-open daily returns: position decided at close i applies from open i+1 to open i+2
    oo = o.shift(-1) / o - 1
    u = (P * oo).shift(1).fillna(0) - P.diff().abs().fillna(0) * 0.0001 - P * FUT_DRAG
    u = u - P.shift(1).fillna(0) * RF.reindex(df.index).fillna(0)
    units.append(u.reindex(DATES).fillna(0) * 0.5); log(f"48 {t}: in the market {P.mean():.0%} of days")
CALM_UNIT = sum(units)
r48 = r0 + 0.5 * CALM_UNIT

# ================================================================ 49 trend at several speeds
EXR = g["EXR"][g["MK"]]
lr_ = np.log1p(EXR)
sig = sum(np.sign(lr_.rolling(n, min_periods=n).sum()) for n in [21, 63, 126, 252]) / 4
vol = EXR.rolling(60, min_periods=60).std() * np.sqrt(252)
month = pd.Series(DATES.month, index=DATES); month_end = DATES[(month != month.shift(-1)).values]
w_m = (sig * 0.10 / vol).clip(-2, 2)
w_m = w_m.div(w_m.notna().sum(axis=1).replace(0, np.nan), axis=0)
Wm = w_m.loc[month_end].reindex(DATES).ffill().shift(1).fillna(0)
raw = (Wm * EXR.fillna(0)).sum(axis=1) - 0.0003 * Wm.diff().abs().sum(axis=1).fillna(0) - Wm.abs().sum(axis=1) * FUT_DRAG
old_unit, old_eq = M_VER[BASE["m"]]
scale = (old_unit.rolling(252, min_periods=126).std() / raw.rolling(252, min_periods=126).std()).shift(1).clip(0.25, 4).fillna(1.0)
M_VER["multi"] = (raw * scale, Wm[[c for c in ["SPY", "QQQ", "VGTSX", "VEIEX", "VGSIX"] if c in Wm]].sum(axis=1) * scale)
m_old = BASE["m"]; BASE["m"] = "multi"
r49, *_ = run6(a_key="sector cap", fomc=True, return_parts=True)
BASE["m"] = m_old
log("49 done")

# ================================================================ report
P = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
def st(x, excess=False):
    eq = (1 + x).cumprod(); e = x if excess else x - RF.reindex(x.index)
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=e.mean() / e.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())
out, alone = [], []
for name, r in [("Frozen fund", r0), ("47 + ETF panic dips", r47), ("48 + calm index dips", r48), ("49 multi-speed trend", r49)]:
    for per, (a, b) in P.items():
        out.append(dict(version=name, period=per, **st(r[a:b])))
for name, u in [("ETF panic dips (unit)", ETF_UNIT), ("calm index dips (unit)", CALM_UNIT), ("M now", old_unit), ("M multi-speed", raw * scale)]:
    for per, (a, b) in list(P.items())[:2]:
        x = u[a:b]; alone.append(dict(sleeve=name, period=per, **st(x, True), corr_with_fund=x.corr(r0[a:b])))
R = pd.DataFrame(out); AL = pd.DataFrame(alone)
R.to_csv("out/v17_new_fund.csv", index=False); AL.to_csv("out/v17_new_sleeves.csv", index=False)
pd.set_option("display.width", 220)
print("\nNew sleeves on their own (excess returns):")
print(AL.assign(ret=AL.ret.map("{:.1%}".format), sharpe=AL.sharpe.map("{:.2f}".format), worst_drop=AL.worst_drop.map("{:.1%}".format),
                corr_with_fund=AL.corr_with_fund.map("{:.2f}".format)).to_string(index=False))
print("\nWhole fund:")
print(R.assign(ret=R.ret.map("{:.1%}".format), sharpe=R.sharpe.map("{:.3f}".format), worst_drop=R.worst_drop.map("{:.1%}".format)).to_string(index=False))
f2 = R.set_index(["version", "period"])
for v in ["47 + ETF panic dips", "48 + calm index dips", "49 multi-speed trend"]:
    ok = all(f2.loc[(v, p), c] > f2.loc[("Frozen fund", p), c] for p in ["2000-2012", "2013-2026"] for c in ["ret", "sharpe"])
    print(f"Adopt rule {v} (return AND Sharpe up, both periods): {'PASS' if ok else 'reject'}")
log("done")
