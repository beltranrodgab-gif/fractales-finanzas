"""Four improvement ideas in one run (shadow; frozen rules untouched).

0. Sleeve check (measurement, not a trial): what each sleeve adds — its share of the fund's return and the fund's
   Sharpe without it (weights of the others unchanged).
1. TRIALS row 34 — trend across many markets: sleeve M's rule on 42 markets instead of 10, same risk budget.
2. TRIALS row 35 — sector-relative dips: sector 5-day return and the stock's drop vs its sector, as clues in the
   probability model (pick + size).
3. TRIALS row 36 — calm-state insurance selling: beta-hedged Cboe PutWrite index, only in calm engine states.
Adopt rules: see TRIALS.md rows 34-36 (written before results).
Run: python fund_v13_batch.py   (~10 min; needs data_cache/fut_*.pkl and vol_iPUT.pkl, see the script's download notes)
"""
import io, glob, time, warnings, contextlib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from prob_model import FEATS
T0 = time.time()
def log(m): print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF, DATES = NS["g"], NS["A_VER"], NS["run6"], NS["RF"], NS["DATES"]
SECT, hu, HPS, BASE, M_VER = g["SECT"], g["hu"], NS["HPS"], NS["BASE"], NS["M_VER"]
SPY_RET = NS["SPY_RET"]
log("engine loaded")
PER = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
def stats(r, a, b):
    x = r[a:b]; ex = x - RF[a:b]; eq = (1 + x).cumprod()
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())

r0, W2, worst0, X = run6(a_key="sector cap", fomc=True, return_parts=True)
BASEROW = {per: stats(r0, a, b) for per, (a, b) in PER.items()}

# ================================================================ 0. sleeve check
rows = []
for s in W2.columns:
    contrib = (W2[s] * X[s]).fillna(0)
    without = r0 - contrib
    for per, (a, b) in list(PER.items())[:2]:
        w = stats(without, a, b); u = X[s][a:b]
        rows.append(dict(sleeve=s, period=per, avg_weight=W2[s][a:b].mean(), adds_per_year=contrib[a:b].mean() * 252,
                         own_sharpe=u.mean() / u.std() * np.sqrt(252) if u.std() > 0 else np.nan,
                         corr_with_rest=contrib[a:b].corr(without[a:b]),
                         fund_sharpe_without=w["sharpe"], sharpe_change_if_removed=w["sharpe"] - BASEROW[per]["sharpe"]))
SLEEVES = pd.DataFrame(rows)
log("sleeve check done")

# ================================================================ 1. trend across many markets (row 34)
NEW = ["6E=F", "6J=F", "6B=F", "6A=F", "6C=F", "6S=F", "CL=F", "HO=F", "RB=F", "NG=F", "SI=F", "HG=F", "PL=F",
       "ZC=F", "ZW=F", "ZS=F", "KC=F", "SB=F", "CT=F", "LE=F", "HE=F", "ZB=F", "ZF=F", "ZT=F",
       "YM=F", "^N225", "^FTSE", "^GDAXI", "^HSI", "^AXJO", "^GSPTSE", "^STOXX50E"]
EQ_NEW = ["YM=F", "^N225", "^FTSE", "^GDAXI", "^HSI", "^AXJO", "^GSPTSE", "^STOXX50E"]
px = {t: pd.read_pickle(f"data_cache/fut_{t.replace('=', '_').replace('^', 'i')}.pkl").Close for t in NEW}
PXN = pd.DataFrame(px).reindex(DATES, method="ffill")
RN = PXN.pct_change(fill_method=None)
cap = 4 * RN.rolling(60, min_periods=20).std().shift(1)
RN = RN.clip(-cap, cap)                                                 # damp roll jumps / bad prints
EXR = pd.concat([g["EXR"][g["MK"]], RN], axis=1)
mom = np.log1p(EXR).rolling(252, min_periods=252).sum()
vol = EXR.rolling(60, min_periods=60).std() * np.sqrt(252)
month = pd.Series(DATES.month, index=DATES); month_end = DATES[(month != month.shift(-1)).values]
w_m = (np.sign(mom) * 0.10 / vol).clip(-2, 2)
w_m = w_m.div(w_m.notna().sum(axis=1).replace(0, np.nan), axis=0)
Wm = w_m.loc[month_end].reindex(DATES).ffill().shift(1).fillna(0)
FUT_DRAG = g["FUT_DRAG"]
raw = (Wm * EXR.fillna(0)).sum(axis=1) - 0.0003 * Wm.diff().abs().sum(axis=1).fillna(0) - Wm.abs().sum(axis=1) * FUT_DRAG
old_unit, old_eq = M_VER[BASE["m"]]
scale = (old_unit.rolling(252, min_periods=126).std() / raw.rolling(252, min_periods=126).std()).shift(1).clip(0.25, 4).fillna(1.0)
WIDE = raw * scale
EQC = ["SPY", "QQQ", "VGTSX", "VEIEX", "VGSIX"] + EQ_NEW
wide_eq = Wm[[c for c in EQC if c in Wm]].sum(axis=1) * scale
M_VER["wide"] = (WIDE, wide_eq)
m_old = BASE["m"]; BASE["m"] = "wide"
r_trend, *_ = run6(a_key="sector cap", fomc=True, return_parts=True)
BASE["m"] = m_old
TREND_ALONE = {}
for per, (a, b) in list(PER.items())[:2]:
    for name, u in [("M now (10 markets)", old_unit), ("M wide (42 markets)", WIDE)]:
        x = u[a:b]; TREND_ALONE[(name, per)] = dict(sharpe=x.mean() / x.std() * np.sqrt(252), vol=x.std() * np.sqrt(252),
                                                    corr_with_fund=x.corr(r0[a:b]), in_2008=(1 + u["2008"]).prod() - 1)
log("trend done")

# ================================================================ 2. sector-relative dips (row 35)
SC = pd.read_pickle("data_cache/v7_scores.pkl")
SA = g["SA"].merge(SC[["ticker", "signal", "ou", "frac", "kappa", "age"]], on=["ticker", "signal"], how="left").reset_index(drop=True)
CLOSE = g["CLOSE"]
R5 = CLOSE / CLOSE.shift(5) - 1
sec_of = CLOSE.columns.map(lambda t: SECT.get(t, "") or "Unknown")
SEC5 = pd.DataFrame({s: R5.loc[:, sec_of == s].median(axis=1) for s in set(sec_of) if s != "Unknown"})
r_ = DATES.get_indexer(SA.signal); sec_sa = SA.ticker.map(lambda t: SECT.get(t, "") or "Unknown")
sec5 = np.full(len(SA), np.nan)
for s in SEC5.columns:
    m = (sec_sa == s).values & (r_ >= 0)
    sec5[m] = SEC5[s].values[r_[m]]
SA["sec5"] = sec5; SA["rel5"] = SA.ret5 - SA.sec5
def walk(feats):
    p = np.full(len(SA), np.nan)
    for y in range(2002, DATES[-1].year + 1):
        start = pd.Timestamp(f"{y}-01-01")
        te = ((SA.signal >= start) & (SA.signal < pd.Timestamp(f"{y + 1}-01-01"))).values
        if te.sum() == 0:
            continue
        trn = SA[SA.filled & (SA.exit < start)]
        med = trn[feats].median(); lo, hi = trn[feats].quantile(0.01), trn[feats].quantile(0.99)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(trn[feats].fillna(med).clip(lo, hi, axis=1), (trn.ret > 0).astype(int))
        p[te] = m.predict_proba(SA.loc[te, feats].fillna(med).clip(lo, hi, axis=1))[:, 1]
    return p, pd.Series(m.named_steps["logisticregression"].coef_[0], index=feats)
SA["p0"], _ = walk(FEATS)
SA["p1"], COEF = walk(FEATS + ["sec5", "rel5"])

def sleeve(order, weight, slots=20, cap=5):
    s = SA.assign(_o=order, _w=weight)
    s = s[s.signal >= "1999-06-01"]
    if hu is not None:
        s = s[s.hurst < hu[1]]
    s = s.sort_values(["signal", "_o"])
    sd = s.signal.values; sec = s.ticker.map(SECT).replace("", "Unknown").fillna("Unknown").values
    filled = s.filled.values; ex = s.exit.values; paths = s.path.values; ws = s._w.values
    pnl = np.zeros(len(DATES)); occ = np.zeros(len(DATES)); open_x = []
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
                open_x.append((ex[k], sec[k]))
                days, pth = paths[k]; idx = DATES.get_indexer(days); ok = idx >= 0
                np.add.at(pnl, idx[ok], ws[k] * pth[ok]); np.add.at(occ, idx[ok], ws[k])
        i = j
    return pd.Series(pnl, index=DATES), pd.Series(occ, index=DATES).clip(upper=1.5), None
for name, c in [("prob model", "p0"), ("prob + sector", "p1")]:
    p = SA[c]
    A_VER[name] = sleeve(np.where(p.notna(), -p, 1e9 + SA.rsi), np.where(p.notna(), 0.05 * np.clip((p - 0.50) / 0.15, 0.5, 1.5), 0.05))
r_p0, *_ = run6(a_key="prob model", fomc=True, return_parts=True)
r_p1, *_ = run6(a_key="prob + sector", fomc=True, return_parts=True)
F = SA[SA.filled & (SA.hurst < 0.5) & (SA.signal >= "2002-01-01")].copy()
F["period"] = np.where(F.signal <= "2012-12-31", "2002-2012", "2013-2026")
SECQ = []
for col in ["sec5", "rel5"]:
    d = F.dropna(subset=[col]).copy()
    d["q"] = d.groupby("period")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    t = d.groupby(["period", "q"]).ret.mean().unstack()
    for per in t.index:
        SECQ.append(dict(clue=col, period=per, **{f"Q{int(q) + 1}": t.loc[per, q] for q in t.columns}))
SECQ = pd.DataFrame(SECQ)
log("sector test done")

# ================================================================ 3. calm-state insurance selling (row 36)
PUT = pd.read_pickle("data_cache/vol_iPUT.pkl").Close.reindex(DATES, method="ffill").pct_change(fill_method=None)
beta = (PUT.rolling(252, min_periods=126).cov(SPY_RET) / SPY_RET.rolling(252, min_periods=126).var()).shift(1).fillna(0.5)
hedged = (PUT - RF) - beta * (SPY_RET - RF) - beta.abs() * FUT_DRAG
HP = HPS[(BASE["n"], BASE["feat"])]
state = pd.concat([pr[pr.index.year == y].idxmax(axis=1) for y, (pr, A) in HP.items()]).astype(int)
calm = (state.reindex(DATES).shift(1) <= 2).astype(float).fillna(0)
VRP = calm * hedged - calm.diff().abs().fillna(0) * 0.001
r_vrp = r0 + 0.5 * VRP.fillna(0)
VRP_ALONE = {}
for per, (a, b) in list(PER.items())[:2]:
    for name, u in [("hedged put-selling, always", hedged), ("hedged put-selling, calm states only", VRP)]:
        x = u[a:b].fillna(0); eq = (1 + x).cumprod()
        VRP_ALONE[(name, per)] = dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=x.mean() / x.std() * np.sqrt(252),
                                      worst_drop=(eq / eq.cummax() - 1).min(), corr_with_fund=x.corr(r0[a:b]), time_on=calm[a:b].mean())
log("insurance test done")

# ================================================================ report
out = []
for name, r in [("Frozen fund", r0), ("34 wide trend", r_trend), ("prob model (A)", r_p0), ("35 prob + sector", r_p1),
                ("36 + calm insurance", r_vrp)]:
    for per, (a, b) in PER.items():
        out.append(dict(version=name, period=per, **stats(r, a, b)))
R = pd.DataFrame(out)
R.to_csv("out/v13_batch_fund.csv", index=False); SLEEVES.to_csv("out/v13_sleeve_check.csv", index=False)
pd.set_option("display.width", 230)
print("\n=== 0. Sleeve check (what each sleeve adds; Sharpe change if removed, others unchanged) ===")
print(SLEEVES.assign(avg_weight=SLEEVES.avg_weight.round(2), adds_per_year=SLEEVES.adds_per_year.map("{:+.2%}".format),
                     own_sharpe=SLEEVES.own_sharpe.round(2), corr_with_rest=SLEEVES.corr_with_rest.round(2),
                     fund_sharpe_without=SLEEVES.fund_sharpe_without.round(3),
                     sharpe_change_if_removed=SLEEVES.sharpe_change_if_removed.map("{:+.3f}".format)).to_string(index=False))
print("\n=== 1. Trend sleeves on their own ===")
print(pd.DataFrame(TREND_ALONE).T.map(lambda v: f"{v:.2f}").to_string())
print("\n=== 2. Sector clues — average A trade by quintile (Q1 = lowest) ===")
print(SECQ.set_index(["clue", "period"]).map("{:+.2%}".format).to_string())
print("2026 model weights for the sector clues:", COEF[["sec5", "rel5"]].round(3).to_dict())
print("\n=== 3. Insurance selling on its own ===")
print(pd.DataFrame(VRP_ALONE).T.map(lambda v: f"{v:.2f}").to_string())
print("\n=== Whole fund ===")
print(R.assign(ret=R.ret.map("{:.1%}".format), sharpe=R.sharpe.map("{:.3f}".format), worst_drop=R.worst_drop.map("{:.1%}".format)).to_string(index=False))
f = R.set_index(["version", "period"]); P2 = ["2000-2012", "2013-2026"]
def up(new, old, cols): return all(f.loc[(new, p), c] > f.loc[(old, p), c] for p in P2 for c in cols)
print("\nAdopt rules:")
print(f"  34 wide trend (return AND Sharpe up vs frozen, both periods): {'PASS' if up('34 wide trend', 'Frozen fund', ['ret', 'sharpe']) else 'reject'}")
print(f"  35 sector clues (return AND Sharpe up vs prob model, both periods): {'PASS' if up('35 prob + sector', 'prob model (A)', ['ret', 'sharpe']) else 'reject'}")
ok36 = up("36 + calm insurance", "Frozen fund", ["ret", "sharpe"]) and all(f.loc[("36 + calm insurance", p), "worst_drop"] >= f.loc[("Frozen fund", p), "worst_drop"] for p in P2)
print(f"  36 calm insurance (return AND Sharpe up, worst drop no worse, both periods): {'PASS' if ok36 else 'reject'}")
log("done")
