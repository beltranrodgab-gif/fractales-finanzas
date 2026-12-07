"""TRIALS.md rows 60–61 (shadow sleeves; rules written before results; frozen fund untouched).

60 insider buying: officers/directors' open-market purchases ≥ $25k on a filing day → long 20 days, SPY-hedged
61 post-earnings drift: 8-K item 2.02 reaction z ≥ 2 → long, ≤ −2 → short, 40 days, SPY-hedged
Each: per-trade edge vs a same-stock placebo (survivorship control), then frozen fund + 0.5 × sleeve.
Needs: python sec_data.py first (SEC data into data_cache/). Run: PYTHONPATH=. python fund_v21_sec.py
"""
import io, os, time, warnings, contextlib
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from system_d.data import load_config, load_prices, universe
from system_d.ev import round_trip_cost
from system_d.validate import edge_ci
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

cfg = load_config(); costs = cfg["costs"]
C, DV = load_prices(start="1998-01-01")
_, SPY, _ = pd.read_pickle(sorted(__import__("glob").glob("data_cache/market_*.pkl"))[-1])
if isinstance(SPY, pd.DataFrame):                     # cache holds SPY's OHLCV table; use the (adjusted) close
    SPY = SPY["Close"].squeeze()
SPY = SPY.reindex(C.index).ffill()
dates = C.index; T, N = C.shape
UNI = universe(C, DV, cfg).values
CV, SV, DVV = C.values, SPY.values, DV.values
log(f"{N:,} stocks × {T:,} days")

# ---- CIK → the most-traded cached ticker of that company
t2c = pd.read_pickle("data_cache/sec_tickers.pkl").dropna().astype(int)
t2c = t2c[t2c.index.isin(C.columns)]
mdv = DV.mean()
cik2col = {}
for cik, ts in t2c.groupby(t2c.values):
    best = max(ts.index, key=lambda t: mdv.get(t, 0)); cik2col[cik] = C.columns.get_loc(best)
log(f"{len(cik2col):,} companies mapped to a price series")

def placebo_entry(j, e, H, rng):
    """Same stock, entry moved by a random ±60–250 trading days, with prices at entry and exit."""
    for _ in range(20):
        off = int(rng.integers(60, 251)) * (1 if rng.random() < 0.5 else -1)
        p = e + off
        if 0 <= p and p + H < T and np.isfinite(CV[p, j]) and np.isfinite(CV[p + H, j]):
            return p
    return None

def simulate(ev, H, per_side=25, w=0.04, seed=7):
    """ev: DataFrame j, e (entry row), s (+1/−1), prio. Returns trades (with placebo) and the daily sleeve unit."""
    ev = ev[(ev.e + H < T)].sort_values(["e", "prio"], ascending=[True, False])
    held_until = np.full(N, -1); open_ = {1: [], -1: []}
    trades = []
    for e, grp in ev.groupby("e", sort=True):
        for s in (1, -1):
            open_[s] = [x for x in open_[s] if x > e]
        for r in grp.itertuples():
            j, s = int(r.j), int(r.s)
            if held_until[j] >= e or len(open_[s]) >= per_side:
                continue
            x = e + H
            if not (np.isfinite(CV[e, j]) and np.isfinite(CV[x, j])):
                continue
            held_until[j] = x; open_[s].append(x)
            trades.append((j, e, x, s))
    rng = np.random.default_rng(seed)
    rows = []
    unit = np.zeros(T)
    lr = np.diff(np.log(CV), axis=0, prepend=np.nan); ls = np.diff(np.log(SV), prepend=np.nan)
    for j, e, x, s in trades:
        cost = round_trip_cost(np.array([DVV[e, j]]), costs)[0] + 2 * 0.0001
        borrow = costs["borrow_annual"] * H / 252 if s < 0 else 0.0
        ret = lambda a, b: s * ((CV[b, j] / CV[a, j] - 1) - (SV[b] / SV[a] - 1)) - cost - borrow
        net = ret(e, x)
        p = placebo_entry(j, e, H, rng)
        rows.append(dict(stock=C.columns[j], signal=dates[e], exit=dates[x], side="long" if s > 0 else "short",
                         net=net, placebo=ret(p, p + H) if p is not None else np.nan))
        seg = np.nan_to_num(s * (np.expm1(lr[e + 1:x + 1, j]) - np.expm1(ls[e + 1:x + 1])))
        unit[e + 1:x + 1] += w * seg
        unit[e] -= w * cost; unit[e + 1:x + 1] -= w * (borrow / H)
    tr = pd.DataFrame(rows); tr["diff"] = tr.net - tr.placebo
    return tr, pd.Series(unit, index=dates)

def edge_table(tr, periods, name):
    out = []
    for a, b in periods:
        t = tr[(tr.signal >= a) & (tr.signal <= f"{b}-12-31")]
        m, lo, hi = edge_ci(t, 2000, 7, "net"); pm, plo, phi = edge_ci(t.dropna(subset=["placebo"]), 2000, 7, "placebo")
        dm, dlo, dhi = edge_ci(t.dropna(subset=["diff"]), 2000, 7, "diff")
        out.append(dict(test=name, period=f"{a}-{b}", trades=len(t), win_rate=(t.net > 0).mean(), long_share=(t.side == "long").mean(),
                        net=m, net_lo=lo, net_hi=hi, placebo=pm, placebo_lo=plo, edge=dm, edge_lo=dlo, edge_hi=dhi))
    return pd.DataFrame(out)

# ================================================================ 60 insider buying
ins = pd.read_pickle("data_cache/sec_insider_buys.pkl")
ins = ins[ins.cik.isin(cik2col)]
day = ins.groupby(["cik", "filing_date"]).value.sum().reset_index()
day = day[day.value >= 25_000]
e = np.searchsorted(dates.values, day.filing_date.values, side="right")      # first trading day AFTER the filing date
day["e"] = e; day["j"] = day.cik.map(cik2col)
day = day[(day.e < T) & (day.e >= 1)]
day = day[UNI[day.e.values - 1, day.j.values]]
ev60 = pd.DataFrame(dict(j=day.j.values, e=day.e.values, s=1, prio=day.value.values))
log(f"insider events in universe: {len(ev60):,}")
TR60, U60 = simulate(ev60, 20)

# ================================================================ 61 post-earnings drift
ek = pd.read_pickle("data_cache/sec_8k_202.pkl")
ek = ek[ek.cik.isin(cik2col) & (ek.filing_date >= "2005-01-01")].copy()
d0 = np.searchsorted(dates.values, ek.filing_date.values, side="left")
same_day = (d0 < T) & (dates.values[np.minimum(d0, T - 1)] == ek.filing_date.values)
after = ek.accepted.dt.hour.fillna(0).values >= 16
d0 = d0 + (same_day & after)
ek["d0"] = d0; ek["j"] = ek.cik.map(cik2col)
ek = ek[(ek.d0 + 1 < T) & (ek.d0 > 61)].drop_duplicates(["j", "d0"])
rel = pd.DataFrame(np.diff(np.log(CV), axis=0, prepend=np.nan), index=dates).sub(np.log(SPY).diff(), axis=0)
sig = rel.rolling(60, min_periods=40).std().shift(1).values; RELV = rel.values
z = RELV[ek.d0.values, ek.j.values] / sig[ek.d0.values, ek.j.values]
ek["z"] = z
ek = ek[np.isfinite(ek.z) & (ek.z.abs() >= 2) & UNI[ek.d0.values, ek.j.values]]
ev61 = pd.DataFrame(dict(j=ek.j.values, e=ek.d0.values + 1, s=np.sign(ek.z.values).astype(int), prio=ek.z.abs().values))
log(f"earnings 8-Ks: {len(pd.read_pickle('data_cache/sec_8k_202.pkl')):,}; big reactions in universe: {len(ev61):,} "
    f"({(ev61.s > 0).mean():.0%} up)")
TR61, U61 = simulate(ev61, 40)

E = pd.concat([edge_table(TR60, [("2006", "2012"), ("2013", "2026")], "60 insiders"),
               edge_table(TR61, [("2005", "2012"), ("2013", "2026")], "61 earnings drift"),
               edge_table(TR61[TR61.side == "long"], [("2005", "2012"), ("2013", "2026")], "61 (longs only, info)"),
               edge_table(TR61[TR61.side == "short"], [("2005", "2012"), ("2013", "2026")], "61 (shorts only, info)")])
os.makedirs("out", exist_ok=True)
E.to_csv("out/v21_sec_edges.csv", index=False); TR60.to_csv("out/v21_trades_insiders.csv", index=False)
TR61.to_csv("out/v21_trades_earnings.csv", index=False)
pd.set_option("display.width", 250)
f = E.copy()
for c in ["win_rate", "long_share"]:
    f[c] = f[c].map("{:.1%}".format)
for c in ["net", "net_lo", "net_hi", "placebo", "placebo_lo", "edge", "edge_lo", "edge_hi"]:
    f[c] = f[c].map("{:+.2%}".format)
print("\n=== Per-trade, after costs, SPY-hedged. edge = trade − same-stock placebo (95% CI by entry date) ===")
print(f.to_string(index=False))

# ================================================================ fund test
rf = "data_cache/r0_frozen.pkl"
if os.path.exists(rf):
    r0, RF = pd.read_pickle(rf)
else:
    NS = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
    r0, *_ = NS["run6"](a_key="sector cap", fomc=True, return_parts=True); RF = NS["RF"]
    pd.to_pickle((r0, RF), rf)
log("frozen fund loaded")
rows = []
for name, r in [("Frozen fund", r0), ("+ 0.5 × insiders (60)", r0 + 0.5 * U60.reindex(r0.index).fillna(0)),
                ("+ 0.5 × earnings drift (61)", r0 + 0.5 * U61.reindex(r0.index).fillna(0))]:
    for a, b in [("2000", "2012"), ("2013", "2026")]:
        x = r[a:b]; ex = x - RF.reindex(x.index).fillna(0); eq = (1 + x).cumprod()
        rows.append(dict(version=name, period=f"{a}-{b}", ret=eq.iloc[-1] ** (252 / len(x)) - 1,
                         sharpe=ex.mean() / ex.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min()))
for name, u, a0 in [("sleeve 60 alone", U60, "2006"), ("sleeve 61 alone", U61, "2005")]:
    for a, b in [(a0, "2012"), ("2013", "2026")]:
        x = u[a:b]; eq = (1 + x).cumprod()
        rows.append(dict(version=name, period=f"{a}-{b}", ret=eq.iloc[-1] ** (252 / len(x)) - 1,
                         sharpe=x.mean() / x.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min(),
                         corr_with_fund=x.corr(r0.reindex(x.index))))
FD = pd.DataFrame(rows); FD.to_csv("out/v21_sec_fund.csv", index=False)
print("\n=== Frozen fund with each sleeve added ==="); print(FD.round(4).to_string(index=False))
fd = FD.set_index(["version", "period"])
for row, name, per in [(60, "+ 0.5 × insiders (60)", "60 insiders"), (61, "+ 0.5 × earnings drift (61)", "61 earnings drift")]:
    ok_edge = bool((E[E.test == per].edge_lo > 0).all())
    ok_fund = all(fd.loc[(name, p), "ret"] > fd.loc[("Frozen fund", p), "ret"] and
                  fd.loc[(name, p), "sharpe"] > fd.loc[("Frozen fund", p), "sharpe"] and
                  fd.loc[(name, p), "worst_drop"] >= fd.loc[("Frozen fund", p), "worst_drop"] for p in ["2000-2012", "2013-2026"])
    print(f"Row {row}: edge CI > 0 in both periods: {ok_edge}; fund better in both: {ok_fund} → {'PASS' if ok_edge and ok_fund else 'reject'}")
log("done")
