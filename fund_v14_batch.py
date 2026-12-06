"""Four more ideas (shadow; frozen rules untouched) — TRIALS.md rows 37-40, rules written before results.

37 more room in big panics: 30 A slots instead of 20 when yesterday's VIX > 30
38 VIX term-structure warning: B, TOM, FOMC off while VIX > VIX3M (from the next day)
39 same-day A trades as one bet: new fills on one day share at most 20% of equity
40 abroad (AI) market filter: walk-forward, only markets whose past AI trades averaged > 0
Run: python fund_v14_batch.py   (~6 min)
"""
import io, glob, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES, make_X = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"], NS["make_X"]
SECT, hu = g["SECT"], g["hu"]
SA = g["SA"].reset_index(drop=True)
VIXC = pd.read_pickle("data_cache/vol_iVIX.pkl").Close
VIX_Y = VIXC.shift(1).reindex(DATES, method="ffill")
log("engine loaded")

def stats(r, a, b):
    x = r[a:b]; ex = x - RF[a:b]; eq = (1 + x).cumprod()
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())

# ---------------------------------------------------------------- A sleeve with variable slots / daily cap (frozen order)
def sleeve(slots_fn=lambda d: 20, day_cap=None, cap=5, w=0.05):
    s = SA[SA.signal >= "1999-06-01"]
    if hu is not None:
        s = s[s.hurst < hu[1]]
    s = s.sort_values(["signal", "rsi"])
    sd = s.signal.values; sec = s.ticker.map(SECT).replace("", "Unknown").fillna("Unknown").values
    filled = s.filled.values; ex = s.exit.values; paths = s.path.values
    pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES)); open_x = []
    i, n = 0, len(s)
    while i < n:
        d = sd[i]; j = i
        while j < n and sd[j] == d:
            j += 1
        open_x = [x for x in open_x if x[0] > d]; orders = slots_fn(d) - len(open_x)
        take = []
        for k in range(i, j):
            if orders <= 0:
                break
            if sec[k] != "Unknown" and sum(x[1] == sec[k] for x in open_x) >= cap:
                continue
            orders -= 1
            if filled[k]:
                open_x.append((ex[k], sec[k])); take.append(k)
        wk = w if (day_cap is None or len(take) * w <= day_cap) else day_cap / len(take)
        for k in take:
            days, pth = paths[k]; idx = DATES.get_indexer(days); ok = idx >= 0
            np.add.at(pnl, idx[ok], wk * pth[ok]); np.add.at(occ, idx[ok], wk)
        i = j
    return pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.5), None

base_check = sleeve()
print("frozen A sleeve reproduced:", np.allclose(base_check[0].values, A_VER["sector cap"][0].values))
vy = VIX_Y.to_dict()
A_VER["big-panic slots"] = sleeve(slots_fn=lambda d: 30 if vy.get(pd.Timestamp(d), 0) > 30 else 20)
A_VER["day cap 20%"] = sleeve(day_cap=0.20)

r0, W2, _, X = run6(a_key="sector cap", fomc=True, return_parts=True)
r37, *_ = run6(a_key="big-panic slots", fomc=True, return_parts=True)
r39, *_ = run6(a_key="day cap 20%", fomc=True, return_parts=True)
log("37, 39 done")

# ---------------------------------------------------------------- 38 term structure
V3M = pd.read_pickle("data_cache/vol_iVIX3M.pkl").Close
inv = (VIXC.reindex(DATES, method="ffill") > V3M.reindex(DATES, method="ffill")).astype(float)
off = inv.shift(1).fillna(0)
cut = sum(W2[s] * X[s] for s in ["B", "TOM", "FOMC"])
r38 = r0 - off * cut - off.diff().abs().fillna(0) * (W2[["B", "TOM", "FOMC"]].abs().sum(axis=1)) * 0.0001
log(f"38 done: VIX above VIX3M on {inv['2007':].mean():.0%} of days since 2007")

# ---------------------------------------------------------------- 40 AI market filter (walk-forward)
SAI = g["SAI"].copy(); SAI["mkt"] = SAI.ticker.str.extract(r"(\.[A-Z]+)$")[0].fillna("US")
keep = np.ones(len(SAI), bool); MK = {}
for y in sorted(SAI.signal.dt.year.unique()):
    past = SAI[SAI.filled & (SAI.exit < pd.Timestamp(f"{y}-01-01"))].groupby("mkt").ret.agg(["mean", "count"])
    bad = set(past[(past["count"] >= 30) & (past["mean"] <= 0)].index); MK[y] = sorted(bad)
    keep &= ~((SAI.signal.dt.year == y).values & SAI.mkt.isin(bad).values)
ai_pnl, ai_occ_new = g["simple_sleeve"](SAI[keep], 10, 0.10)
G4 = make_X.__globals__
old = (G4["AI_UNIT"], NS["ai_occ"], NS["ai_lag"])
G4["AI_UNIT"] = ai_pnl - ai_occ_new * RF; NS["ai_occ"] = ai_occ_new; NS["ai_lag"] = ai_occ_new.shift(1).fillna(0)
r40, *_ = run6(a_key="sector cap", fomc=True, return_parts=True)
G4["AI_UNIT"], NS["ai_occ"], NS["ai_lag"] = old
r0b, *_ = run6(a_key="sector cap", fomc=True, return_parts=True)
print("engine restored after 40:", np.allclose(r0b.values, r0.values))
log("40 done")

# ---------------------------------------------------------------- report
P = {"2000-2012": ("2000", "2012"), "2007-2012": ("2007", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
rows = []
for name, r in [("Frozen fund", r0), ("37 big-panic slots", r37), ("38 VIX term-structure warning", r38),
                ("39 same-day cap 20%", r39), ("40 AI market filter", r40)]:
    for per, (a, b) in P.items():
        rows.append(dict(version=name, period=per, **stats(r, a, b)))
R = pd.DataFrame(rows); R.to_csv("out/v14_batch_fund.csv", index=False)
pd.set_option("display.width", 200)
print("\nWhole fund:")
print(R.assign(ret=R.ret.map("{:.1%}".format), sharpe=R.sharpe.map("{:.3f}".format), worst_drop=R.worst_drop.map("{:.1%}".format)).to_string(index=False))
print("\nAI markets dropped by the walk-forward filter, by year:", {y: v for y, v in MK.items() if v})
f = R.set_index(["version", "period"])
def better(v, cols, pers):
    out = True
    for p in pers:
        for c in cols:
            out &= f.loc[(v, p), c] >= f.loc[("Frozen fund", p), c] if c == "worst_drop" else f.loc[(v, p), c] > f.loc[("Frozen fund", p), c]
    return "PASS" if out else "reject"
print("\nAdopt rules:")
print("  37 big-panic slots (return AND Sharpe, 2000-12 & 2013-now):", better("37 big-panic slots", ["ret", "sharpe"], ["2000-2012", "2013-2026"]))
print("  38 term structure (return, Sharpe AND worst drop, 2007-12 & 2013-now):", better("38 VIX term-structure warning", ["ret", "sharpe", "worst_drop"], ["2007-2012", "2013-2026"]))
print("  39 same-day cap (Sharpe AND worst drop, 2000-12 & 2013-now):", better("39 same-day cap 20%", ["sharpe", "worst_drop"], ["2000-2012", "2013-2026"]))
print("  40 AI filter (return AND Sharpe, 2000-12 & 2013-now):", better("40 AI market filter", ["ret", "sharpe"], ["2000-2012", "2013-2026"]))
log("done")
