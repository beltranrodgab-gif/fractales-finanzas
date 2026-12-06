"""TRIALS.md rows 43-46 (shadow; rules written before results): cut System A's big losses.

43 avoid news drops: skip a signal if one of the last 5 days opened ≥ 5% below the previous close on ≥ 3× normal volume
44 equal risk per trade: size 5% × clip(2.5% ÷ 20-day daily volatility, 0.5, 1.5)
45 tighter stop: 2 ATR instead of 3
46 break-even stop: after a close ≥ 1 ATR above entry, the stop moves to the entry price
43/45/46 re-simulate every A trade (same code that reproduced the backtest exactly in fund_v9_landscape2.py).
Run: python fund_v16_losses.py   (~10 min)
"""
import io, glob, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from prob_model import rsi
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"]
SECT, hu = g["SECT"], g["hu"]
VIX_Y = pd.read_pickle("data_cache/vol_iVIX.pkl").Close.shift(1)
log("engine loaded")

def sleeve(tab, weight, slots=20, cap=5):
    s = tab.assign(_w=weight)
    s = s[s.signal >= "1999-06-01"]
    if hu is not None:
        s = s[s.hurst < hu[1]]
    s = s.sort_values(["signal", "rsi"])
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
    return (pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.5), None), pd.DataFrame(taken, columns=["signal", "ret", "w"])

# ---------------------------------------------------------------- re-simulation with stop options
def simulate(t, D, O, H, L, C, A, R, mask, cost, stop_mult=3.0, breakeven=False):
    out, n, i = [], len(D), 0
    while i < n - 2:
        if not mask[i] or np.isnan(A[i]):
            i += 1; continue
        e = i + 1; lim = C[i] - 0.5 * A[i]
        if L[e] > lim * (1 - 0.001):
            out.append((t, D[i], R[i], False, None, None, np.nan, None)); i += 1; continue
        en = min(O[e], lim); st = en - stop_mult * A[i]; k = cost[i]
        realized, rem, pending = 0.0, 1.0, False
        v_prev, days, pnl, j, done = 1.0, [], [], e, False
        while j < n:
            if pending and j > e:
                realized += rem * (O[j] / en - 1); rem = 0
            if rem > 0 and L[j] <= st:
                px = st if j == e else min(O[j], st)
                realized += rem * (px / en - 1); rem = 0
            v = 1 + realized + rem * (C[j] / en - 1)
            days.append(D[j]); pnl.append(v - v_prev); v_prev = v
            if rem <= 1e-9:
                done = True; break
            if j + 1 >= n:
                break
            if breakeven and C[j] >= en + A[i]:
                st = max(st, en)
            if j - e + 1 >= 10 or R[j] > 65:
                pending = True
            j += 1
        if not done:
            break
        pnl[-1] -= 2 * k
        out.append((t, D[i], R[i], True, D[e], D[j], v_prev - 1 - 2 * k, (pd.DatetimeIndex(days), np.array(pnl))))
        i = j
    return out

VERS = {"resim frozen": {}, "43 avoid news drops": {"news": True}, "45 stop 2 ATR": {"stop_mult": 2.0},
        "46 break-even stop": {"breakeven": True}}
rows = {k: [] for k in VERS}; hurst_cols = []; news_days = [0, 0]
for f in sorted(glob.glob("data_cache/ohlcv_*.pkl")):
    for t, df in pd.read_pickle(f).items():
        if df is None or len(df) <= 300:
            continue
        df = df.astype(float).dropna(); df = df[(df.Open > 0) & (df.High >= df.Low)]
        if len(df) <= 300:
            continue
        c, o, h, l, v = df.Close, df.Open, df.High, df.Low, df.Volume
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(10).mean(); dv = (c * v).rolling(20).mean(); r2 = rsi(c)
        vy = VIX_Y.reindex(df.index, method="ffill")
        mask = ((c > c.rolling(200).mean()) & (c > 5) & (dv > 10e6) & (vy > 20) & (r2 < 15)).values
        if not mask.any():
            continue
        news = ((o / c.shift() - 1 <= -0.05) & (v >= 3 * v.rolling(50).mean().shift(1))).astype(int).rolling(5).max().fillna(0).astype(bool).values
        news_days[0] += int(mask.sum()); news_days[1] += int((mask & news).sum())
        cost = np.where(dv.values >= 50e6, 0.0005, 0.001)
        args = (t, df.index, o.values, h.values, l.values, c.values, atr.values, r2.values)
        for name, kw in VERS.items():
            kw = dict(kw); m = mask & ~news if kw.pop("news", False) else mask
            rows[name] += simulate(*args, m, cost, **kw)
        lp = np.log(c)
        hurst_cols.append((0.5 * np.log(lp.diff(10).rolling(100).var() / (10 * lp.diff().rolling(100).var())) / np.log(10) + 0.5).clip(0, 1).rename(t))
    log(f"  {f}")
HU = pd.concat(hurst_cols, axis=1)
TABS, TR = {}, {}
for name, rr in rows.items():
    T = pd.DataFrame(rr, columns=["ticker", "signal", "rsi", "filled", "entry", "exit", "ret", "path"])
    T["hurst"] = HU.values[HU.index.get_indexer(T.signal), HU.columns.get_indexer(T.ticker)]
    TABS[name] = T
    A_VER[name], TR[name] = sleeve(T, np.full(len(T), 0.05))
fz = g["SA"][g["SA"].filled]
log(f"check: backtest {len(fz):,} filled A trades avg {fz.ret.mean():+.3%}; re-simulated {TABS['resim frozen'].filled.sum():,} avg "
    f"{TABS['resim frozen'].ret.mean():+.3%}; signal days flagged as news drops: {news_days[1] / news_days[0]:.1%}")

# 44 equal risk on the backtest's own trades
SA = g["SA"].reset_index(drop=True)
A_VER["44 equal risk"], TR["44 equal risk"] = sleeve(SA, 0.05 * np.clip(0.025 / SA.vol_d.fillna(0.025), 0.5, 1.5))
_, TR["Frozen fund"] = sleeve(SA, np.full(len(SA), 0.05))

# ---------------------------------------------------------------- fund runs and report
P = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
out = []
for name, key in [("Frozen fund", "sector cap"), ("resim frozen", "resim frozen"), ("43 avoid news drops", "43 avoid news drops"),
                  ("44 equal risk", "44 equal risk"), ("45 stop 2 ATR", "45 stop 2 ATR"), ("46 break-even stop", "46 break-even stop")]:
    r, *_ = run6(a_key=key, fomc=True, return_parts=True)
    for per, (a, b) in P.items():
        x = r[a:b]; ex = x - RF[a:b]; eq = (1 + x).cumprod(); t = TR[name]; t = t[(t.signal >= a) & (t.signal <= f"{b}-12-31")]
        out.append(dict(version=name, period=per, ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252),
                        worst_drop=(eq / eq.cummax() - 1).min(), A_trades=len(t), A_win=(t.ret > 0).mean(),
                        avg_win=t.ret[t.ret > 0].mean(), avg_loss=t.ret[t.ret <= 0].mean(), worst5=t.ret.quantile(0.05),
                        A_avg=t.ret.mean()))
R = pd.DataFrame(out); R.to_csv("out/v16_losses_fund.csv", index=False)
pd.set_option("display.width", 240)
fmt = {"ret": "{:.1%}", "sharpe": "{:.3f}", "worst_drop": "{:.1%}", "A_win": "{:.1%}", "avg_win": "{:+.2%}", "avg_loss": "{:+.2%}",
       "worst5": "{:+.2%}", "A_avg": "{:+.2%}"}
print("\nWhole fund and the A trades it took:"); print(R.assign(**{k: R[k].map(v.format) for k, v in fmt.items()}).to_string(index=False))
f = R.set_index(["version", "period"]); P2 = ["2000-2012", "2013-2026"]
def chk(v, base, cols):
    return all((f.loc[(v, p), c] >= f.loc[(base, p), c]) if c == "worst_drop" else (f.loc[(v, p), c] > f.loc[(base, p), c]) for p in P2 for c in cols)
print("\nAdopt rules:")
print("  43 avoid news drops (return AND Sharpe vs re-simulated frozen):", "PASS" if chk("43 avoid news drops", "resim frozen", ["ret", "sharpe"]) else "reject")
print("  44 equal risk (Sharpe AND worst drop vs frozen):", "PASS" if chk("44 equal risk", "Frozen fund", ["sharpe", "worst_drop"]) else "reject")
print("  45 stop 2 ATR (return AND Sharpe vs re-simulated frozen):", "PASS" if chk("45 stop 2 ATR", "resim frozen", ["ret", "sharpe"]) else "reject")
print("  46 break-even stop (return AND Sharpe vs re-simulated frozen):", "PASS" if chk("46 break-even stop", "resim frozen", ["ret", "sharpe"]) else "reject")
log("done")
