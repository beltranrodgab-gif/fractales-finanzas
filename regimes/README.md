# regimes — the best strategy for each market condition

New project (started 2026-12-09). The idea: build and tune a separate strategy for each market state, then switch
between them. It starts with **capitulation** (the state where the frozen fund earns most: Sharpe 2.38 in E-state
days; see capitulation/REPORT.md).

Method for every regime:
1. **Measure first** (no trading rule adopted): what is true in this state? → `capitulation/study.py`, `capitulation/REPORT.md`.
2. **Tune as if every day were this regime**: stitch together only the days in that state; the target is fixed in
   advance; use a small grid where every combination counts as a trial; validate leave-one-crisis-out; pick from a
   plateau, never a peak.
3. **Locked final exam**: 2020-01-01 → now is never seen during tuning; it is run once with the frozen choice.
4. **Integration** (later, shadow only): the regime sleeve switches on only in its state, sized against the fund.

| Regime | Status | Files |
|---|---|---|
| Capitulation | step 2: row 106 REJECTED (out-of-fold Sharpe 0.17); next: market-wide only + other countries' crises | `capitulation/tune.py`, `capitulation/chosen.json` |
| Others (healthy uptrend, correction, breakdown, grinding bear, crash) | not started | |

Data: Tiingo daily closes for all US stocks, delisted included (local cache, never committed). Results go to
`out/regimes_*`.
