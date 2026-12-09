"""Run System D: real data, the two shuffled-data controls, and the fund test (TRIALS.md rows 58, 59, 62).

  PYTHONPATH=. python -m system_d.run_system_d            # everything (~1–2 h)
  PYTHONPATH=. python -m system_d.run_system_d --no-fund  # skip the frozen-fund comparison
  PYTHONPATH=. python -m system_d.run_system_d --quick    # 400 stocks, smoke test
  PYTHONPATH=. python -m system_d.run_system_d --neutral --awareness   # row 62: D-neutral + awareness
"""
import argparse, io, contextlib, time, warnings, gc
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from .data import load_config, load_prices, load_tiingo, clean_tiingo, shuffle_time, shift_circular
from .pipeline_v62 import run   # rows 62/67/68 (blissful-hawking line; now TRIALS rows 77–83)
from .validate import report, overfit_flag, beats_control

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fund", action="store_true"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-controls", action="store_true"); ap.add_argument("--pca", action="store_true")
    ap.add_argument("--neutral", action="store_true"); ap.add_argument("--awareness", action="store_true")
    ap.add_argument("--source", choices=["yahoo", "tiingo"], default="yahoo")      # tiingo: TRIALS.md row 67
    ap.add_argument("--clean", action="store_true")                                  # tiingo + row 68 cleaning rules
    a = ap.parse_args()
    T0 = time.time(); log = lambda m: print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
    cfg = load_config()
    if a.pca:
        cfg["pca"]["enabled"] = True
    if a.neutral:
        cfg["neutral"]["enabled"] = True; cfg["trading"]["max_net"] = cfg["neutral"]["max_net"]
    if a.awareness:
        cfg["awareness"]["enabled"] = True
    row = 62 if (a.neutral or a.awareness) else 59 if a.pca else 58
    vc = cfg["validation"]; periods = [tuple(p) for p in vc["periods"]]
    P = SPYC = None
    if a.source == "tiingo":
        C, DV, P, SPYC = load_tiingo(start=cfg["data"]["start"]); row = 67
        if a.clean:
            C, DV, P = clean_tiingo(C, DV, P, log); row = 68
    else:
        C, DV = load_prices(start=cfg["data"]["start"])
    if a.quick:
        top = DV.mean().sort_values(ascending=False).index[:400]; C, DV = C[top], DV[top]
        P = None if P is None else P[top]
    log(f"{C.shape[1]:,} stocks × {C.shape[0]:,} days")
    tag = ("_tiingo" if a.source == "tiingo" else "") + ("_clean" if a.clean else "") + ("_pca" if a.pca else "") + ("_neutral" if a.neutral else "") + ("_aw" if a.awareness else "") + ("_quick" if a.quick else "")
    aw = None
    if a.awareness:
        from .neutral import load_awareness
        saved = "out/system_d_awareness_neutral_aw.csv"
        if a.source == "tiingo":                              # row 67: reuse row 62's past-only awareness (needs Yahoo/FRED)
            aw = pd.read_csv(saved, index_col=0, parse_dates=True).reindex(C.index)
            aw["protect"] = aw["protect"].fillna(False).astype(bool)
        else:
            _, spy, _ = pd.read_pickle(sorted(__import__("glob").glob("data_cache/market_*.pkl"))[-1])
            aw = load_awareness(C.index, spy.Close.squeeze())
        aw.to_csv(f"out/system_d_awareness{tag}.csv")
        log(f"awareness loaded: composite z available on {aw.comp.notna().mean():.0%} of days, protection {aw.protect.mean():.1%}")
    pd.set_option("display.width", 230)

    runs = [("real", C)]
    if not a.no_controls:
        runs += [("control: shuffled in time", None), ("control: shifted between stocks", None)]
    reports, real_out, trades_by = [], None, {}
    for label, data in runs:
        if data is None:
            data = shuffle_time(C, vc["seed"]) if "time" in label else shift_circular(C, vc["seed"])
        out = run(data, DV, cfg, log, label, aw=aw, P=P)
        trades_by[label] = out["results"]["chosen"][0]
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
    beat = {}
    if row in (62, 67, 68) and not a.no_controls:
        rr = REP[REP.run == "real | chosen"]
        for lab in ["control: shuffled in time", "control: shifted between stocks"]:
            b = beats_control(trades_by["real"], rr, trades_by[lab], REP[REP.run == f"{lab} | chosen"], periods, vc["bootstrap"], vc["seed"])
            b.insert(0, "control", lab); beat[lab] = b
        BC = pd.concat(beat.values(), ignore_index=True); BC.to_csv(f"out/system_d_real_minus_control{tag}.csv", index=False)
        print("\n=== Real minus control (row 62 rule c) ==="); print(BC.round(5).to_string(index=False))
    ok_fund = None
    if not a.no_fund and not a.quick and a.source == "yahoo":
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
    if row in (62, 67, 68):
        ok_ctrl = bool(beat) and all(b.passed.all() for b in beat.values())
        adopt = ok_ev and ok_sh and ok_ctrl and (bool(ok_fund) if row == 62 else True)
        print(f"\nAdopt rule (row {row}{', diagnostic: no fund test' if row in (67, 68) else ''}): {'PASS' if adopt else 'reject'}  "
              f"[EV CI {ok_ev}, Sharpe {ok_sh}, beats both controls {ok_ctrl}, fund {ok_fund}]")
    else:
        adopt = ok_ev and ok_sh and not any(v for v in flags.values() if v is not None) and bool(ok_fund)
        print(f"\nAdopt rule (row {row}): {'PASS' if adopt else 'reject'}  "
              f"[EV CI {ok_ev}, Sharpe {ok_sh}, controls clean {not any(v for v in flags.values() if v)}, fund {ok_fund}]")
    log("done")

if __name__ == "__main__":
    main()
