"""TRIALS.md rows 64-66 (rules written before results): the frozen fund, System A's account and System C on
survivorship-free stock data (Tiingo, row 62's cleaned set) vs the same frozen code on the Yahoo cache.

  PYTHONPATH=. python fund_v23_fair_fund.py run yahoo      # frozen fund on data_cache (Yahoo)
  PYTHONPATH=. python fund_v23_fair_fund.py run tiingo     # frozen fund with STOCK_CACHE=data_cache/tiingo_fund2
  PYTHONPATH=. python fund_v23_fair_fund.py control        # row 65 control: A's trade rules on time-shuffled Tiingo bars
  PYTHONPATH=. python fund_v23_fair_fund.py compare        # verdicts → out/v23_*.csv
Each "run" is a separate process because the fund engine keeps its data in module globals.
"""
import io, os, sys, glob, pickle, contextlib, re
import numpy as np, pandas as pd
from math import sqrt
from statistics import NormalDist

CACHE = "data_cache"; TI = f"{CACHE}/tiingo_fund2"

def run(tag):
    if tag == "tiingo":
        os.environ["STOCK_CACHE"] = TI
    NS = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
    ret, W2, worst, X = NS["run6"](a_key="sector cap", fomc=True, return_parts=True)
    SIG = NS["V2"]["SIG"]                     # fund_v2's namespace holds the engine's trade list
    pd.to_pickle(dict(ret=ret, W2=W2, X=X, RF=NS["RF"], sig=SIG[SIG.sys.isin(["A full", "C1 short"])]
                      .drop(columns="path")), f"{CACHE}/v23_{tag}.pkl")
    print(f"{tag}: saved fund run ({len(ret)} days)")

def control():
    """A's frozen trade rules on Tiingo bars shuffled in time per stock (each day's O/H/L/C relative to the previous close kept together)."""
    NS = {}
    exec(open("fund_engine.py").read().split("def load_stock_cache")[0], NS)
    stock_pass = NS["stock_pass"]
    global BAD_SERIES, BADSYM
    BADSYM = re.compile(r"-(P|PR|WS|W|WT|U|UN|R|RT)(-|[A-Z]?$)")
    V22 = {}; src = open("fund_v22_fair.py").read()
    exec(src[src.index("def unreliable"):src.index("# ---- convert Tiingo")], {**NS, "glob": glob, "pickle": pickle, "np": np, "pd": pd,
         "CACHE": CACHE, "TI": f"{CACHE}/tiingo"}, V22)
    BAD_SERIES = V22["unreliable"]()
    print(f"control: {len(BAD_SERIES)} series left out (as row 62)")
    rng = np.random.default_rng(7); rows = []
    for f in sorted(glob.glob(f"{CACHE}/tiingo/chunk_*.pkl")):
        for t, df in pickle.load(open(f, "rb")).items():
            if df is None or not isinstance(t, str):
                continue
            if t in BAD_SERIES or BADSYM.search(t):
                continue
            sf = df.splitFactor[~df.index.duplicated()].astype("float64") if "splitFactor" in df else None
            d = df.rename(columns=dict(adjOpen="Open", adjHigh="High", adjLow="Low", adjClose="Close", adjVolume="Volume"))
            d = d[["Open", "High", "Low", "Close", "Volume"]].astype("float64").dropna()
            d = d[~d.index.duplicated()].sort_index()
            d = d[(d.Open > 0) & (d.Close > 0) & (d.Close < 1e5) & (d.Open < 1e5)]
            d["High"] = d[["High", "Open", "Close"]].max(axis=1); d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
            # same hygiene as row 62: cut at a hole > 30 days or an unexplained one-day rise > ×3; pieces are separate stocks
            rise = np.log(d.Close).diff() > np.log(3)
            if sf is not None:
                rise &= sf.reindex(d.index).fillna(1.0).values == 1.0
            piece = ((d.index.to_series().diff().dt.days > 30) | rise).cumsum().values
            for p_ in np.unique(piece):
                rows += shuffled_trades(t, d[piece == p_], rng, stock_pass)
    c = pd.DataFrame(rows, columns=["sys", "ticker", "signal", "rsi", "filled", "entry", "exit", "ret"])
    c.to_pickle(f"{CACHE}/v23_control_A.pkl"); print(f"control: {len(c):,} filled A trades on shuffled bars")

def shuffled_trades(t, d, rng, stock_pass):
    if len(d) <= 300 or not (((d.Close > 5) & ((d.Close * d.Volume).rolling(20).mean() > 10e6)).any()):
        return []
    pc = d.Close.shift(1)
    rel = pd.DataFrame({"o": d.Open / pc, "h": d.High / pc, "l": d.Low / pc, "c": d.Close / pc, "v": d.Volume}).iloc[1:]
    rel = rel.replace([np.inf, -np.inf], np.nan).dropna()
    if len(rel) <= 300:
        return []
    perm = rel.iloc[rng.permutation(len(rel))].set_index(rel.index)
    close = d.Close.iloc[0] * perm.c.cumprod()
    prev = close.shift(1).fillna(d.Close.iloc[0])
    s = pd.DataFrame({"Open": perm.o * prev, "High": perm.h * prev, "Low": perm.l * prev, "Close": close, "Volume": perm.v})
    s["High"] = s[["High", "Open", "Close"]].max(axis=1); s["Low"] = s[["Low", "Open", "Close"]].min(axis=1)
    r, _, _ = stock_pass(t, s)
    return [x[:8] for x in r if x[0] == "A full" and x[4]]

def stats(r, rf=None):
    x = r.dropna(); ex = x - (rf.reindex(x.index).fillna(0) if rf is not None else 0); eq = (1 + x).cumprod()
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())

def ci(df, col="ret", n=2000, seed=7):
    from system_d.validate import edge_ci
    return edge_ci(df.rename(columns={col: "net"}), n, seed, "net")

def deflated(r, n_trials):
    """Bailey–López de Prado deflated Sharpe probability, same formula as fund_engine.py, with the given trial count."""
    ex = r.dropna(); sr = ex.mean() / ex.std(); T = len(ex); sk = ex.skew(); ku = ex.kurt() + 3
    sr_var = (1 - sk * sr + (ku - 1) / 4 * sr ** 2) / (T - 1)
    nd = NormalDist(); g = 0.5772156649
    sr0 = sqrt(sr_var) * ((1 - g) * nd.inv_cdf(1 - 1 / n_trials) + g * nd.inv_cdf(1 - 1 / (n_trials * np.e)))
    return nd.cdf((sr - sr0) / sqrt(sr_var)), sr * sqrt(252), sr0 * sqrt(252)

def compare():
    Y, Ti = pd.read_pickle(f"{CACHE}/v23_yahoo.pkl"), pd.read_pickle(f"{CACHE}/v23_tiingo.pkl")
    RF = Y["RF"]; per = [("2000", "2012"), ("2013", "2026")]
    rows = []
    for name, r in [("fund Yahoo", Y["ret"]), ("fund Tiingo", Ti["ret"]),
                    ("A account Yahoo", Y["X"]["A"] + RF), ("A account Tiingo", Ti["X"]["A"] + RF),
                    ("C sleeve Yahoo", Y["X"]["C"] + RF), ("C sleeve Tiingo", Ti["X"]["C"] + RF)]:
        for a, b in per:
            rows.append(dict(series=name, period=f"{a}-{b}", **stats(r[a:b], RF)))
    F = pd.DataFrame(rows); F.to_csv("out/v23_fund.csv", index=False)
    pd.set_option("display.width", 250)
    print("=== Frozen fund / A account / C sleeve, Yahoo vs Tiingo stock data ==="); print(F.round(4).to_string(index=False))
    f = F.set_index(["series", "period"])
    def g_(s, p, k): return f.loc[(s, p), k]
    p = "2013-2026"
    ok64 = (g_("fund Tiingo", p, "ret") >= 0.8 * g_("fund Yahoo", p, "ret") and g_("fund Tiingo", p, "sharpe") >= 0.8 * g_("fund Yahoo", p, "sharpe")
            and g_("fund Tiingo", p, "worst_drop") >= g_("fund Yahoo", p, "worst_drop") - 0.05)
    n_trials = int(re.search(r"\*\*Total\*\* \| \*\*([\d,]+)\*\*", open("TRIALS.md").read()).group(1).replace(",", ""))
    for nm, r in [("Yahoo", Y["ret"]), ("Tiingo", Ti["ret"])]:
        x = (r - RF.reindex(r.index).fillna(0))["2000":]
        pr, sr, sr0 = deflated(x, n_trials); pr116, _, h116 = deflated(x, 116)
        print(f"deflated Sharpe ({nm} fund, 2000–now): annual Sharpe {sr:.2f}; hurdle {sr0:.2f} after {n_trials:,} trials → P(real) {pr:.3f} "
              f"(with the old 116: hurdle {h116:.2f}, P {pr116:.3f})")
    # row 65 control
    C = pd.read_pickle(f"{CACHE}/v23_control_A.pkl"); C["signal"] = pd.to_datetime(C.signal)
    c13 = C[C.signal >= "2013-01-01"]; cm, clo, chi = ci(c13)
    ok65 = (g_("A account Tiingo", p, "ret") >= 0.8 * g_("A account Yahoo", p, "ret")
            and g_("A account Tiingo", p, "sharpe") >= 0.8 * g_("A account Yahoo", p, "sharpe"))
    ctrl_clean = clo <= 0
    print(f"control (A rules on shuffled Tiingo bars, 2013–now): {len(c13):,} trades, mean {cm:+.2%} [{clo:+.2%}, {chi:+.2%}] → clean: {ctrl_clean}")
    # row 66: C1 per-trade
    rows = []
    for nm, D in [("Yahoo", Y), ("Tiingo", Ti)]:
        s = D["sig"]; s = s[(s.sys == "C1 short") & s.filled].copy(); s["signal"] = pd.to_datetime(s.signal)
        for a in ["2000", "2013"]:
            x = s[s.signal >= f"{a}-01-01"]; m, lo, hi = ci(x)
            rows.append(dict(data=nm, since=a, trades=len(x), win=(x.ret > 0).mean(), mean=m, lo=lo, hi=hi))
    Cc = pd.DataFrame(rows); Cc.to_csv("out/v23_c1_trades.csv", index=False)
    print("=== C1 crash shorts, per filled trade ==="); print(Cc.round(4).to_string(index=False))
    cy = Cc[(Cc.data == "Yahoo") & (Cc.since == "2000")].iloc[0]; ct = Cc[(Cc.data == "Tiingo") & (Cc.since == "2000")].iloc[0]
    ok66 = ct.lo > 0 and ct["mean"] >= 0.5 * cy["mean"]
    print(f"Row 64 verdict: {'CONFIRMED' if ok64 else 'SURVIVORSHIP-INFLATED'}")
    print(f"Row 65 verdict: {'CONFIRMED' if ok65 and ctrl_clean else ('FLAGGED (control)' if ok65 else 'INFLATED')}")
    print(f"Row 66 verdict: {'CONFIRMED' if ok66 else 'NOT CONFIRMED'}")

if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "control": control, "compare": compare}[sys.argv[1]]()
