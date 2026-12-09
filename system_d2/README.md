# System D v2 — market-neutral monthly composite (TRIALS.md rows 84–85)

**Result: no edge that passes the bar. Not a paper-trading candidate, not even as a shadow book.**

| 2013–now (survivorship-free Tiingo data, brief's costs) | Bar | Result |
|---|---|---|
| Sharpe after costs | ≥ 0.7 | **0.23** ✗ |
| Mean monthly return, 95% CI | above 0 | +0.18% [−0.24%, +0.60%] ✗ |
| Max drawdown | ≥ −25% | −26.0% ✗ |
| Correlation with the frozen fund | < 0.3 | −0.05 ✓ |
| Beats 95% of 20 random books | yes | yes (p95 −1.00) ✓ |
| Time-shuffled data shows no edge | yes | yes ✓ |

**What it is:** each month, rank liquid US stocks (> $5, ≥ $20M/day) within their sector on three published
signals — residual momentum (Blitz, Huij & Martens 2011), 1-month reversal (Jegadeesh 1990) and low volatility
(Blitz & van Vliet 2007) — buy the top fifth, short the bottom fifth in equal dollars, hedge the leftover beta
with SPY, and scale the book to 10%/yr volatility (Barroso & Santa-Clara 2015). Nothing was tuned.

**Why it fails:** the signals still beat every random book, but the edge is small: Sharpe 0.51 *before* costs,
0.18 after trading costs (1.2%/yr) and short borrow (0.8%/yr). Leverage cannot fix that, because costs scale
with it. Row 85: the same score used to filter System A's dip trades does nothing (kept − dropped −0.01%/trade).

Run: `PYTHONPATH=. python -m system_d2.run` (needs the licensed Tiingo cache in `data_cache/tiingo`; writes
portfolio-level results only to `out/system_d2_*.csv`). Tests: `pytest tests/test_d2.py`.
