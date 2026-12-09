"""TRIALS.md rows 100-102 (rules written before results): more System A trades by taking more of its own signals.

  PYTHONPATH=. python fund_v27_slots.py run frozen    # builds the Yahoo cache with A_VARIANTS=1, frozen fund (20 × 5%)
  PYTHONPATH=. python fund_v27_slots.py run s40       # 100: 40 slots × 2.5%, ≤ 10 per sector
  PYTHONPATH=. python fund_v27_slots.py run s60       # 101: 60 slots × 1.667%, ≤ 15 per sector
  PYTHONPATH=. python fund_v27_slots.py run fast40    # 102: 40 slots × 2.5% + exit RSI(2) > 50 or 5 days
  PYTHONPATH=. python fund_v27_slots.py compare       # verdicts → out/v27_slots_*.csv
Each run is a separate process (the engine keeps its data in module globals). Everything else is the frozen fund:
the walk-forward Kelly weights are re-estimated by the frozen procedure on the new A sleeve, exactly as for the base.
"""
import io, os, sys, contextlib
import numpy as np, pandas as pd

CACHE = "data_cache"
CFG = {"frozen": (20, 0.05, 5, None), "s40": (40, 0.025, 10, None), "s60": (60, 0.05 / 3, 15, None),
       "fast40": (40, 0.025, 10, "fast")}
PER = [("2000-2012", "2000-01-01", "2012-12-31"), ("2013-now", "2013-01-01", "2100-01-01")]


def run(name):
    slots, w, cap, entry = CFG[name]
    os.environ["A_VARIANTS"] = "1"
    if entry:
        os.environ["A_ENTRY"] = entry
    NS = {}
    with contextlib.redirect_stdout(io.StringIO()) if name != "frozen" else contextlib.nullcontext():
        src = open("fund_v6.py").read().split("VERS = {")[0]
        a, b = src.index("# W4–W7"), src.index('BOUNDS["CS"]')       # unused A variants (v6sig caches), as row 86
        exec(src[:a] + src[b:], NS)
    g = NS["g"]
    if name != "frozen":
        NS["A_VER"]["sector cap"] = g["capped_sleeve"](g["SA"], slots=slots, base_w=w, cap=cap)
    ret, W2, worst, X = NS["run6"](a_key="sector cap", fomc=True, return_parts=True)
    pnl, occ = NS["A_VER"]["sector cap"][0], NS["A_VER"]["sector cap"][1]
    # trades the A sleeve actually took = days where a new position starts is not tracked; count filled signals taken
    pd.to_pickle(dict(ret=ret, X=X, RF=NS["RF"], occ=occ, a_pnl=pnl, sig=g["SA"].drop(columns="path")), f"{CACHE}/v27_{name}.pkl")
    print(f"{name}: saved ({len(ret)} days); A average occupancy {occ.loc['2000':].mean():.2f}")


def taken(sig, slots, w, cap, sect):
    """Recount the trades each sleeve takes (same order and caps as capped_sleeve; Hurst < 0.5)."""
    s = sig[(sig.signal >= "1999-06-01") & (sig.hurst < 0.5)].sort_values(["signal", "rsi"])
    sec = s.ticker.map(sect).replace("", "Unknown").fillna("Unknown").values
    sd = s.signal.values; out = []; open_x = []; i, n = 0, len(s)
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
            if r.filled:
                open_x.append((r.exit, sec[k])); out.append(k)
        i = j
    return s.iloc[out]


def stats(r, rf, a, b):
    x = r[(r.index >= a) & (r.index <= b)].dropna()
    ex = x - rf.reindex(x.index).fillna(0); eq = (1 + x).cumprod()
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())


def compare():
    D = {n: pd.read_pickle(f"{CACHE}/v27_{n}.pkl") for n in CFG}
    RF = D["frozen"]["RF"]
    sect = pd.read_csv("data_cache/sectors.csv")
    sect = dict(zip(sect.iloc[:, 0], sect.iloc[:, 1].fillna("")))
    rows, trades = [], []
    for n, d in D.items():
        slots, w, cap, _ = CFG[n]
        tk = taken(d["sig"][d["sig"].sys == "A full"], slots, w, cap, sect)
        for p, a, b in PER:
            rows.append(dict(version=n, part="fund", period=p, **stats(d["ret"], RF, a, b)))
            rows.append(dict(version=n, part="A account", period=p, **stats(d["X"]["A"] + RF, RF, a, b)))
            t = tk[(tk.signal >= a) & (tk.signal <= b)]
            yrs = (min(pd.Timestamp(b), d["ret"].index[-1]) - pd.Timestamp(a)).days / 365.25
            trades.append(dict(version=n, period=p, trades=len(t), trades_per_year=len(t) / yrs, avg_trade=t.ret.mean(),
                               win_rate=(t.ret > 0).mean(), a_occupancy=d["occ"][(d["occ"].index >= a) & (d["occ"].index <= b)].mean()))
    R = pd.DataFrame(rows); T = pd.DataFrame(trades)
    R.to_csv("out/v27_slots_fund.csv", index=False); T.to_csv("out/v27_slots_trades.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.round(4).to_string(index=False)); print(); print(R.round(4).to_string(index=False)); print()
    F = R[R.part == "fund"].set_index(["version", "period"])
    lines = []
    for n, row in (("s40", 100), ("s60", 101), ("fast40", 102)):
        ok = all(F.loc[(n, p), "ret"] > F.loc[("frozen", p), "ret"] and F.loc[(n, p), "sharpe"] > F.loc[("frozen", p), "sharpe"]
                 and F.loc[(n, p), "worst_drop"] >= F.loc[("frozen", p), "worst_drop"] for p, _, _ in PER)
        gain = sum(F.loc[(n, p), "sharpe"] - F.loc[("frozen", p), "sharpe"] for p, _, _ in PER)
        lines.append(f"{row} ({n}): {'PASS → shadow book candidate' if ok else 'REJECTED'}  (Sharpe gain sum {gain:+.3f})")
    print("\n".join(lines))
    open("out/v27_slots_verdict.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "compare": compare}[sys.argv[1]]()
