"""Run System D: real data, the two shuffled-data controls, and the fund test (TRIALS.md row 58).

  PYTHONPATH=. python -m system_d.run_system_d            # everything (~1–2 h)
  PYTHONPATH=. python -m system_d.run_system_d --no-fund  # skip the frozen-fund comparison
  PYTHONPATH=. python -m system_d.run_system_d --quick    # 400 stocks, smoke test
"""
import argparse, io, contextlib, time, warnings, gc
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from .data import load_config, load_prices, shuffle_time, shift_circular
from .pipeline import run
from .validate import report, overfit_flag

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fund", action="store_true"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-controls", action="store_true"); ap.add_argument("--pca", action="store_true")
    ap.add_argument("--cache", default="data_cache", help="price cache (e.g. data_cache/tiingo_fund2 for TRIALS row 63)")
    ap.add_argument("--neutral", action="store_true", help="TRIALS row 67: market-neutral book")
    ap.add_argument("--single", default=None, choices=["hurst", "leadlag", "markov", "pattern"], help="rows 68–71: one technique")
    ap.add_argument("--horizon", type=int, default=5); ap.add_argument("--rebalance", type=int, default=1)
    ap.add_argument("--slice", type=float, default=0.15, help="weight per side of each new book")
    ap.add_argument("--min-dv", type=float, default=20e6); ap.add_argument("--max-dv", type=float, default=float("inf"))
    ap.add_argument("--small-costs", action="store_true", help="row 76: half-spread 0.25% + slippage 0.10% per side")
    ap.add_argument("--tag", default="")
    ap.add_argument("--start", default=None, help="first data day (default: config); row 63 uses 2009-01-01 to fit in memory")
    a = ap.parse_args()
    T0 = time.time(); log = lambda m: print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
    cfg = load_config()
    if a.neutral or a.single:
        cfg["neutral"] = dict(enabled=True, single=a.single, horizon=a.horizon, rebalance=a.rebalance, slice_weight=a.slice,
                              min_dollar_volume=a.min_dv, max_dollar_volume=a.max_dv)
        if a.min_dv < cfg["data"]["min_dollar_volume"]:
            cfg["data"]["min_dollar_volume"] = a.min_dv          # row 76: universe filter lowered with the candidate range
    if a.small_costs:
        cfg["costs"]["half_spread_small"] = 0.0025; cfg["costs"]["half_spread_big"] = 0.0025; cfg["costs"]["slippage"] = 0.0010
    if a.start:
        cfg["data"]["start"] = a.start
        cfg["model"]["first_test_year"] = max(cfg["model"]["first_test_year"], int(a.start[:4]))   # no test years before the data
    if a.pca:
        cfg["pca"]["enabled"] = True
    vc = cfg["validation"]; periods = [tuple(p) for p in vc["periods"]]
    d = cfg["data"]                 # large survivorship-free set: drop stocks that never pass the universe filter (never tradable)
    C, DV = load_prices(cache=a.cache, start=d["start"],
                        ever_tradable=None if a.cache == "data_cache" else (d["min_price"], d["min_dollar_volume"],
                                                                            a.max_dv if (a.neutral or a.single) else float("inf")))
    if a.quick:
        top = DV.mean().sort_values(ascending=False).index[:400]; C, DV = C[top], DV[top]
    log(f"{C.shape[1]:,} stocks × {C.shape[0]:,} days")
    tag = ("_pca" if a.pca else "") + ("_quick" if a.quick else "") + ("_" + a.cache.rstrip("/").split("/")[-1] if a.cache != "data_cache" else "") + ("_neutral" if a.neutral or a.single else "") + (f"_{a.single}" if a.single else "") + (f"_{a.tag}" if a.tag else "")
    pd.set_option("display.width", 230)

    runs = [("real", C)]
    if not a.no_controls:
        runs += [("control: shuffled in time", None), ("control: shifted between stocks", None)]
    reports, real_out = [], None
    for label, data in runs:
        if data is None:
            data = shuffle_time(C, vc["seed"]) if "time" in label else shift_circular(C, vc["seed"])
        out = run(data, DV, cfg, log, label)
        for name, (tr, pnl) in out["results"].items():
            reports.append(report(tr, pnl, periods, vc["bootstrap"], vc["seed"], f"{label} | {name}"))
        if label == "real":
            real_out = out
            out["results"]["chosen"][0].to_csv(f"out/system_d_trades{tag}.csv", index=False)
            pd.DataFrame({k: v[1] for k, v in out["results"].items()}).to_csv(f"out/system_d_daily{tag}.csv")
            out["oos"].to_csv(f"out/system_d_oos_by_horizon{tag}.csv", index=False)
            if out.get("pca") is not None:
                out["pca"].to_csv(f"out/system_d_pca_by_year{tag}.csv")
                print("\nPCA by year (factors above the noise bound, top eigenvalue, its share, variance explained):")
                print(out["pca"].round(3).to_string())
        del data, out; gc.collect()
    REP = pd.concat(reports, ignore_index=True); REP.to_csv(f"out/system_d_report{tag}.csv", index=False)
    fmt = REP.copy()
    for c in ["win_rate", "ann_return", "max_drawdown", "long_share"]:
        fmt[c] = fmt[c].map("{:.1%}".format)
    for c in ["ev_per_trade", "ev_ci_low", "ev_ci_high"]:
        fmt[c] = fmt[c].map("{:+.3%}".format)
    fmt["sharpe"] = fmt.sharpe.map("{:.2f}".format)
    print("\n=== System D (walk-forward, after costs) ===")
    print(fmt.to_string(index=False))
    print(f"\nholding period chosen each year: {real_out['choice']}")
    print(f"candidate stock-days (liquid, not random by Hurst): {real_out['n_candidates']:,}")

    real = REP[REP.run == "real | chosen"]
    ok_ev = bool((real.ev_ci_low > 0).all()); ok_sh = bool((real.sharpe > 0.5).all())
    flags = {}
    for lab in ["control: shuffled in time", "control: shifted between stocks"]:
        r = REP[REP.run == f"{lab} | chosen"]
        flags[lab] = overfit_flag(r) if len(r) else None
    print(f"\nEV lower bound > 0 in both periods: {ok_ev}; Sharpe > 0.5 in both: {ok_sh}")
    for k, v in flags.items():
        print(f"{k}: {'EDGE ON RANDOMIZED DATA → OVERFIT / LEAK FLAG' if v else 'no edge (good)' if v is not None else 'not run'}")
    ok_fund = None
    if not a.no_fund and not a.quick:
        NS = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
        r0, *_ = NS["run6"](a_key="sector cap", fomc=True, return_parts=True); RF = NS["RF"]
        d = real_out["results"]["chosen"][1].reindex(r0.index).fillna(0)
        rows = []
        for name, r in [("Frozen fund", r0), ("Frozen fund + 0.5 × D", r0 + 0.5 * d)]:
            for per in [("2000", "2012"), ("2013", "2026")]:
                x = r[per[0]:per[1]]; e = x - RF.reindex(x.index); eq = (1 + x).cumprod()
                rows.append(dict(version=name, period="-".join(per), ret=eq.iloc[-1] ** (252 / len(x)) - 1,
                                 sharpe=e.mean() / e.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min(),
                                 corr_with_D=x.corr(d[per[0]:per[1]])))
        FD = pd.DataFrame(rows); FD.to_csv(f"out/system_d_fund{tag}.csv", index=False)
        print("\n=== Frozen fund with System D added ==="); print(FD.round(4).to_string(index=False))
        f = FD.set_index(["version", "period"])
        ok_fund = all(f.loc[("Frozen fund + 0.5 × D", p), c] > f.loc[("Frozen fund", p), c]
                      for p in ["2000-2012", "2013-2026"] for c in ["ret", "sharpe"])
    if a.neutral or a.single:              # rows 67–71: judged on 2013–now only
        r13 = REP[(REP.run == "real | chosen") & (REP.period == "2013-2026")].iloc[0]
        cl = []
        for lab in ["control: shuffled in time", "control: shifted between stocks"]:
            c = REP[(REP.run == f"{lab} | chosen") & (REP.period == "2013-2026")]
            cl.append(bool(len(c)) and bool(c.sharpe.iloc[0] < 0.3) and bool(c.ev_ci_low.iloc[0] <= 0))
        ok = (r13.ev_ci_low > 0) and (r13.sharpe > 0.5) and all(cl)
        print(f"\nRow {a.tag or ('67' if not a.single else '68–71 (' + a.single + ')')} verdict (2013–now): EV CI low {r13.ev_ci_low:+.3%} > 0: {r13.ev_ci_low > 0}; "
              f"Sharpe {r13.sharpe:.2f} > 0.5: {r13.sharpe > 0.5}; controls clean: {cl} → {'PASS (shadow book)' if ok else 'reject'}")
    adopt = ok_ev and ok_sh and not any(v for v in flags.values() if v is not None) and bool(ok_fund)
    print(f"\nAdopt rule (row {59 if a.pca else 58}): {'PASS' if adopt else 'reject'}  "
          f"[EV CI {ok_ev}, Sharpe {ok_sh}, controls clean {not any(v for v in flags.values() if v)}, fund {ok_fund}]")
    log("done")

if __name__ == "__main__":
    main()
