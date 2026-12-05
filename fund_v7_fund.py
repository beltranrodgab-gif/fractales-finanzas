"""Whole-fund returns with System A's new pick orders (shadow test, frozen rules untouched).

Runs the frozen fund (fund_v6: v5 settings + Fed drift) three times; only System A's pick order differs:
frozen (most oversold first), snap-back (OU), snap-back + fractal speed. The engine re-learns its per-state
weights from each A history, walk-forward, exactly as in the frozen backtest.
Run after fund_v7_shadow.py:  python fund_v7_fund.py   (~6 min)
"""
import io, contextlib, numpy as np, pandas as pd
NS = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("fund_v6.py").read().split("VERS = {")[0], NS)
g, A_VER, run6, RF = NS["g"], NS["A_VER"], NS["run6"], NS["RF"]
SC = pd.read_pickle("data_cache/v7_scores.pkl")
SA = g["SA"].merge(SC[["ticker", "signal", "k_ou", "k_frac"]], on=["ticker", "signal"], how="left")
print(f"scores matched for {SA.k_frac.notna().mean():.1%} of A signals")
for name, key in [("OU", "k_ou"), ("FRAC", "k_frac")]:
    s = SA.copy(); s["rsi"] = s[key].fillna(1e9 + SA.rsi)          # capped_sleeve takes the day's signals by this column
    A_VER[name] = g["capped_sleeve"](s)
VERS = {"Frozen (most oversold first)": "sector cap", "Snap-back": "OU", "Snap-back + fractal speed": "FRAC"}
PER = {"2000-2012": ("2000", "2012"), "2013-2026": ("2013", "2026"), "All years": ("2000", "2026")}
rows, yearly = [], {}
for name, key in VERS.items():
    r, W2, worst, X = run6(a_key=key, fomc=True, return_parts=True)
    yearly[name] = (1 + r["2000":]).groupby(r["2000":].index.year).prod() - 1
    for per, (a, b) in PER.items():
        x = r[a:b]; ex = x - RF[a:b]; eq = (1 + x).cumprod(); m = (1 + x).resample("ME").prod() - 1
        rows.append(dict(version=name, period=per, ret=eq.iloc[-1] ** (252 / len(x)) - 1, vol=x.std() * np.sqrt(252),
                         sharpe=ex.mean() / ex.std() * np.sqrt(252), worst_drop=(eq / eq.cummax() - 1).min(),
                         up_months=(m > 0).mean(), up_days=(x > 0).mean(), worst_year=yearly[name][int(a):int(b)].min(),
                         crash_day=worst))
R = pd.DataFrame(rows); R.to_csv("out/v7_fund_results.csv", index=False)
Y = pd.DataFrame(yearly); Y.to_csv("out/v7_fund_yearly.csv")
pd.set_option("display.width", 220)
fmt = {"ret": "{:.1%}", "vol": "{:.1%}", "sharpe": "{:.2f}", "worst_drop": "{:.1%}", "up_months": "{:.0%}", "up_days": "{:.1%}",
       "worst_year": "{:.1%}", "crash_day": "{:.0%}"}
print(R.assign(**{k: R[k].map(v.format) for k, v in fmt.items()}).to_string(index=False))
print("\nReturn by year:"); print(Y.map("{:+.1%}".format).to_string())
