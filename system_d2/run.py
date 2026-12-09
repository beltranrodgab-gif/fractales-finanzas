"""System D v2 — TRIALS.md rows 84 (market-neutral monthly composite) and 85 (composite as a System A filter).

  PYTHONPATH=. python -m system_d2.run [--quick]

Needs the Tiingo cache data_cache/tiingo (tools/tiingo_cache.py; licensed data, never committed). Writes portfolio-level
results only (no prices) to out/system_d2_*.csv.
"""
import argparse, time, json
import numpy as np, pandas as pd
from system_d.data import load_tiingo, clean_tiingo, shuffle_time
from . import book as B, evaluate as E

N_PLACEBO, N_SHUFFLE = 20, 5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true", help="400 most liquid stocks (code check only)")
    a = ap.parse_args()
    T0 = time.time(); log = lambda m: print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
    C, DV, P, spy = load_tiingo(start="2001-01-01")
    C, DV, P = clean_tiingo(C, DV, P, log)
    if a.quick:
        top = DV.mean().sort_values(ascending=False).index[:400]; C, DV, P = C[top], DV[top], P[top]
    sec = pd.read_csv("data_cache/sectors.csv").set_index("ticker").sector
    groups = np.array([sec.get(t, "Unknown") if isinstance(sec.get(t, None), str) else "Unknown" for t in C.columns])
    log(f"{C.shape[1]:,} stocks × {C.shape[0]:,} days; sector known for {np.mean(groups != 'Unknown'):.0%}")
    fund = pd.read_csv("history/daily.csv", index_col=0, parse_dates=True)["ret"]
    tag = "_quick" if a.quick else ""

    def one(Cx, label, rng=None, sc=None):
        sc = B.scores(Cx, DV, P, spy, groups, log=lambda m: None) if sc is None else sc
        r, u, ks = B.run_book(Cx, DV, P, spy, sc, rng=rng)
        st = {p: E.stats(r, x, y, fund) for p, x, y in E.PERIODS}
        log(f"{label}: 2013-now Sharpe {st['2013-now'].get('sharpe', np.nan):.2f}")
        return sc, r, u, ks, st

    rows = []
    sc, r, u, ks, st = one(C, "real")
    s13 = st["2013-now"]
    for p, v in st.items():
        rows.append(dict(run="real", period=p, **v))
    unst = {p: E.stats(u, x, y, fund) for p, x, y in E.PERIODS}
    for p, v in unst.items():
        rows.append(dict(run="real, before vol target", period=p, **v))
    pd.DataFrame({"scaled": r, "unscaled": u}).round(7).to_csv(f"out/system_d2_daily{tag}.csv")
    pd.DataFrame({"date": [s["date"] for s in sc], "k": ks, "ranked": [s["n"] for s in sc],
                  "long": [int((s["pct"] >= 0.8).sum()) for s in sc], "short": [int((s["pct"] <= 0.2).sum()) for s in sc]}
                 ).to_csv(f"out/system_d2_book{tag}.csv", index=False)

    pl = []
    for k in range(1, N_PLACEBO + 1):
        _, rp, _, _, stp = one(C, f"placebo {k}", rng=np.random.default_rng(k), sc=sc)
        pl.append(stp["2013-now"]["sharpe"])
        for p, v in stp.items():
            rows.append(dict(run=f"placebo {k}", period=p, **v))

    shuf, shuf_sc = [], []
    for k in range(1, N_SHUFFLE + 1):
        Cs = shuffle_time(C, seed=k)
        scs, rs, _, _, sts = one(Cs, f"time-shuffled {k}")
        shuf.append(sts["2013-now"]); shuf_sc.append(scs)
        for p, v in sts.items():
            rows.append(dict(run=f"time-shuffled {k}", period=p, **v))
        del Cs
    REP = pd.DataFrame(rows); REP.to_csv(f"out/system_d2_report{tag}.csv", index=False)
    checks, ok = E.verdict84(s13, pl, shuf)
    print("\n== Row 84 (2013-now) ==")
    for kx, v in s13.items():
        print(f"  {kx:12s} {v:.4f}" if isinstance(v, float) else f"  {kx:12s} {v}")
    print(f"  placebo Sharpes: median {np.median(pl):.2f}, p95 {np.quantile(pl, 0.95):.2f}, max {max(pl):.2f}")
    print("  shuffles:", [(round(s['sharpe'], 2), round(s['mo_ci_low'], 4)) for s in shuf])
    for kx, v in checks.items():
        print(f"  [{'x' if v else ' '}] {kx}")
    print(f"ROW 84 VERDICT: {'PASS → shadow book' if ok else 'REJECTED'}")

    # ---- row 85: composite as a System A filter
    tr = pd.read_csv("out/v22_fair_A_trades_tiingo.csv", parse_dates=["signal"])
    tr = tr[tr.filled.astype(bool) & tr.net.notna() & (tr.signal >= "2013-01-01")].copy()
    me_dates = pd.DatetimeIndex([s["date"] for s in sc])
    col = {t: j for j, t in enumerate(C.columns)}

    def pct_for(scl, t):
        i = np.searchsorted(me_dates.values, t.to_datetime64(), side="left") - 1      # latest month-end strictly before
        return np.nan if i < 0 else scl[i]["pct"]

    def tag_trades(scl):
        p = []
        for s_, t in zip(tr.signal, tr.stock if "stock" in tr else tr.ticker):
            v = pct_for(scl, s_); j = col.get(t)
            p.append(np.nan if (v is None or j is None or isinstance(v, float)) else v[j])
        return np.array(p)

    tr["month"] = tr.signal.dt.to_period("M")
    tr["pct"] = tag_trades(sc)
    tr["drop"] = tr.pct <= 0.2
    d, lo, hi = E.filter_diff(tr)
    rngp = [np.random.default_rng(k) for k in range(1, N_PLACEBO + 1)]
    pdiff = []
    for g in rngp:
        t2 = tr.copy(); t2["drop"] = False
        for m, x in tr.groupby("month"):
            nd = int(x["drop"].sum())
            if nd:
                t2.loc[g.choice(x.index.values, nd, replace=False), "drop"] = True
        pdiff.append(float(t2.net[~t2["drop"]].mean() - t2.net[t2["drop"]].mean()))
    sh = []
    for scs in shuf_sc:
        t3 = tr.copy(); t3["pct"] = tag_trades(scs); t3["drop"] = t3.pct <= 0.2
        sh.append(E.filter_diff(t3))
    p95 = float(np.quantile(pdiff, 0.95))
    c85 = {"kept − dropped CI low > 0": lo > 0, f"diff > placebo p95 ({p95:+.4f})": d > p95,
           "shuffled filters show no edge": all(x[1] <= 0 for x in sh)}
    ok85 = all(c85.values())
    res85 = dict(trades=len(tr), scored=int(tr.pct.notna().sum()), dropped=int(tr["drop"].sum()),
                 mean_all=float(tr.net.mean()), mean_kept=float(tr.net[~tr["drop"]].mean()), mean_dropped=float(tr.net[tr["drop"]].mean()),
                 diff=d, ci_low=lo, ci_high=hi, placebo_p95=p95, placebo_median=float(np.median(pdiff)),
                 shuffles=json.dumps([[round(x, 5) for x in s] for s in sh]), verdict="PASS" if ok85 else "REJECTED")
    pd.Series(res85).to_csv(f"out/system_d2_filterA{tag}.csv")
    print("\n== Row 85 (2013-now) ==")
    for kx, v in res85.items():
        print(f"  {kx:15s} {v}")
    for kx, v in c85.items():
        print(f"  [{'x' if v else ' '}] {kx}")
    print(f"ROW 85 VERDICT: {'PASS → shadow' if ok85 else 'REJECTED'}")
    log("done")


if __name__ == "__main__":
    main()
