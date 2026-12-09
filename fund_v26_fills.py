"""TRIALS.md row 86a-b (rules written before results): higher System A fill rate with shallower entries.

  PYTHONPATH=. python fund_v26_fills.py run frozen     # builds the Yahoo cache with A_VARIANTS=1 (first run downloads), frozen fund
  PYTHONPATH=. python fund_v26_fills.py run e25        # 86a: limit at close − 0.25×ATR
  PYTHONPATH=. python fund_v26_fills.py run open       # 86b: buy at the next open
  PYTHONPATH=. python fund_v26_fills.py compare        # verdicts → out/v26_fills_*.csv
Each "run" is a separate process because the fund engine keeps its data in module globals.
"""
import io, os, sys, contextlib
import numpy as np, pandas as pd
from math import sqrt

CACHE = "data_cache"; NAMES = ["frozen", "e25", "open"]
PER = [("2000-2012", "2000-01-01", "2012-12-31"), ("2013-now", "2013-01-01", "2100-01-01")]


def run(name):
    os.environ["A_VARIANTS"] = "1"
    if name != "frozen":
        os.environ["A_ENTRY"] = name
    NS = {}
    with contextlib.redirect_stdout(io.StringIO()) if name != "frozen" else contextlib.nullcontext():
        src = open("fund_v6.py").read().split("VERS = {")[0]
        # skip the W4–W7 block: it only builds unused A variants from data_cache/v6sig_*.pkl (not on Actions);
        # the frozen "sector cap" account does not use them, so the frozen rules are unchanged
        a, b = src.index("# W4–W7"), src.index('BOUNDS["CS"]')
        exec(src[:a] + src[b:], NS)
    ret, W2, worst, X = NS["run6"](a_key="sector cap", fomc=True, return_parts=True)
    SIG = NS["V2"]["SIG"]
    a = SIG[SIG.sys == "A full"].drop(columns="path")
    pd.to_pickle(dict(ret=ret, X=X, RF=NS["RF"], sig=a), f"{CACHE}/v26_{name}.pkl")
    print(f"{name}: saved fund run ({len(ret)} days), {a.filled.mean():.1%} of {len(a):,} A signals filled")


def stats(r, rf, a, b):
    x = r[(r.index >= a) & (r.index <= b)].dropna()
    ex = x - rf.reindex(x.index).fillna(0); eq = (1 + x).cumprod()
    return dict(ret=eq.iloc[-1] ** (252 / len(x)) - 1, sharpe=ex.mean() / ex.std() * sqrt(252), worst_drop=(eq / eq.cummax() - 1).min())


def compare():
    D = {n: pd.read_pickle(f"{CACHE}/v26_{n}.pkl") for n in NAMES}
    RF = D["frozen"]["RF"]; rows, trades = [], []
    for n, d in D.items():
        for p, a, b in PER:
            rows.append(dict(version=n, part="fund", period=p, **stats(d["ret"], RF, a, b)))
            if "A" in d["X"]:
                rows.append(dict(version=n, part="A account", period=p, **stats(d["X"]["A"], RF, a, b)))
            s = d["sig"]; s = s[(s.signal >= a) & (s.signal <= b)]; f = s[s.filled]
            trades.append(dict(version=n, period=p, signals=len(s), fill_rate=s.filled.mean(), filled=len(f),
                               avg_trade=f.ret.mean(), win_rate=(f.ret > 0).mean(), sum_of_trades=f.ret.sum()))
    R = pd.DataFrame(rows); T = pd.DataFrame(trades)
    R.to_csv("out/v26_fills_fund.csv", index=False); T.to_csv("out/v26_fills_trades.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.round(4).to_string(index=False)); print(); print(R.round(4).to_string(index=False)); print()
    F = R[R.part == "fund"].set_index(["version", "period"])
    gains = {}
    for n in ("e25", "open"):
        ok = all(F.loc[(n, p), "ret"] > F.loc[("frozen", p), "ret"] and F.loc[(n, p), "sharpe"] > F.loc[("frozen", p), "sharpe"]
                 and F.loc[(n, p), "worst_drop"] >= F.loc[("frozen", p), "worst_drop"] for p, _, _ in PER)
        gains[n] = sum(F.loc[(n, p), "sharpe"] - F.loc[("frozen", p), "sharpe"] for p, _, _ in PER)
        print(f"86{'a' if n == 'e25' else 'b'} ({n}): {'PASS → shadow book candidate' if ok else 'REJECTED'}  (Sharpe gain sum {gains[n]:+.3f})")


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "compare": compare}[sys.argv[1]]()
