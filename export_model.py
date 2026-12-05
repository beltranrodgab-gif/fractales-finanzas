"""Export the frozen system's fitted models for the daily paper-trading program.

Runs the frozen version (fund_v6 chosen: v5 settings + Fed-meeting drift) once and saves to
models/frozen_model.pkl:
  * the 6-state HMM fitted each January (means, covariances, transition matrix, feature scaling)
  * the per-state Kelly weight tables for each year
  * which awareness readings tilt which sleeve, bounds, caps
  * the backtest's own daily weights / returns / occupancy — used by replay_test.py to prove the
    daily program reproduces the backtest exactly
Re-run every January (new fits) — takes ~5 minutes:  python export_model.py
"""
import io, contextlib, os, time, pandas as pd
T0 = time.time()
NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
    r, W2, worst, X = NS["run6"](fomc=True, return_parts=True)
V5, g = NS["V5"], NS["g"]
BASE, DATES = NS["BASE"], NS["DATES"]
cols = tuple(g["FEAT_MACRO"].columns)
sl = tuple(X.columns)
hmm = {y: p for (n, c, y), p in g["HMM_STORE"].items() if n == BASE["n"] and c == cols}
kelly = {y: w for (s, c, st, ta, y), w in V5["KELLY_STORE"].items() if s == sl and c == BASE["c"] and not st and ta}
VER = NS["VER"]
tilt_readings = {s: [(row.reading, float(row.design_effect)) for row in VER[(VER.target == s) & VER.fdr_pass & (VER.n_high >= 150)].itertuples()]
                 for s in ["A", "B", "C", "M", "TOM", "AI"]}
X0, a_occ, a_lag, b_exp = NS["make_X"](BASE["a"], BASE["m"])
bundle = dict(
    created=pd.Timestamp.now(), base=BASE, sleeves=list(sl), feature_cols=list(cols), hmm=hmm, kelly=kelly,
    bounds={k: NS["BOUNDS"][k] for k in sl}, tilt_readings=tilt_readings, max_tilt=0.20,
    gross_cap=BASE["gcap"], beta_cap=BASE["bcap"],
    backtest=dict(ret=r, W=W2, X=X, a_occ=a_occ, b_exp=b_exp, ai_occ=NS["ai_occ"], tom_on=NS["TOM_ON"],
                  fomc_on=NS["FOMC_ON"], feat=g["FEAT_MACRO"], Z=NS["Z"], b_gate=g["B_gate"],
                  m_weights=g["Wm"], m_eq=NS["M_VER"][BASE["m"]][1]))
os.makedirs("models", exist_ok=True)
pd.to_pickle(bundle, "models/frozen_model.pkl")
print(f"saved models/frozen_model.pkl: HMM years {min(hmm)}–{max(hmm)}, Kelly years {min(kelly)}–{max(kelly)}, "
      f"sleeves {list(sl)} ({time.time() - T0:.0f}s)")
print("tilt readings:", {k: [x[0] for x in v] for k, v in tilt_readings.items()})
print(f"{max(kelly)} playbook (weights per state):"); print(kelly[max(kelly)].round(2))
print("backtest check: ALL", NS["perf"](r)["CAGR"], "%/yr")
