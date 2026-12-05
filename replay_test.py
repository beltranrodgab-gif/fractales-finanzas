"""Replay test: does the daily engine (fund_core.py) reproduce the backtest, day by day?

For every trading day of 2024–now, feed fund_core exactly what was known at that day's close
(features, stress z-scores, slot use, calendar flags) and compare its weights for the next day
with the backtest's weights. Pass = every sleeve within 0.001 on ≥ 99.9% of days.
Run after export_model.py:  python replay_test.py
"""
import numpy as np, pandas as pd, time
import fund_core as FC
T0 = time.time()
M = FC.load_model(); bt = M["backtest"]
W_bt, feat, Z = bt["W"], bt["feat"], bt["Z"]
dates = W_bt.index
days = dates[(dates >= "2024-01-01")]
cache = {}                                   # filter each year's model once (same result as per day)
def probs_at(day):
    y = day.year
    if y not in cache:
        p = M["hmm"][y]
        cache[y] = (FC.hmm_filter(feat[feat.index <= f"{y}-12-31"], p), p["trans"])
    pr, A = cache[y]
    return pr.loc[:day].iloc[-1].values, A

rows = []
for i in range(len(days) - 1):
    d, nxt = days[i], days[i + 1]
    probs, A = probs_at(d)
    W = FC.kelly_weights(M, probs, A, d.year)
    for s, t in FC.tilts(M, Z.loc[d].to_dict()).items():
        W[s] *= t
    a_today = bt["a_occ"].loc[d]
    W2, info = FC.apply_caps(M, W, a_today, bt["b_exp"].loc[nxt], bt["ai_occ"].loc[d], bt["tom_on"].loc[nxt],
                             bt["fomc_on"].loc[nxt], bt["m_eq"].loc[nxt])
    diff = (W2 - W_bt.loc[nxt, W2.index]).abs()
    rows.append(dict(day=nxt, max_diff=diff.max(), worst=diff.idxmax()))
R = pd.DataFrame(rows).set_index("day")
ok = (R.max_diff < 1e-3).mean()
print(f"replayed {len(R)} days ({days[0].date()} → {days[-1].date()}) in {time.time() - T0:.0f}s")
print(f"days with every sleeve within 0.001 of the backtest: {ok:.2%}   largest difference {R.max_diff.max():.2e}")
if ok < 0.999:
    print(R.sort_values("max_diff").tail(10))
print("REPLAY TEST", "PASSED" if ok >= 0.999 else "FAILED")
