# Paper trading — daily runbook

Rules: `FROZEN_SYSTEM.md` (no rule changes during paper trading). Engine: `fund_core.py` + `models/frozen_model.pkl`.

## Once
```bash
pip install yfinance exchange_calendars pandas numpy scipy hmmlearn numba xlrd tabulate matplotlib
python export_model.py      # ~5 min; writes models/frozen_model.pkl (re-run every January)
python replay_test.py       # must say PASSED: daily engine = backtest, day by day
```

## Every trading day (after the US close, e.g. 22:30 CET)
```bash
python paper_daily.py       # equity from equity.csv, or --equity 100000
```
1. Read `out/report_<next day>.md`: kill switches, market state, weights, futures, orders, charts.
2. Enter `out/orders_<next day>.csv` in the IBKR **paper** account (until the IBKR link exists):
   * exits (`SELL/COVER at open`) first; stock limits are **day orders** for the next session only
   * futures: change the contract count by `change`
3. After fills, update `positions.csv` (ticker,system,entry_date,entry_price,shares,stop,sector),
   `futures.csv` (contract,qty) and add a row to `equity.csv` (date,equity). Put the stop orders in.
4. `logs/targets.csv` gets one row a day automatically: the paper-vs-backtest log.

## Weekly
`python live_check.py` → `out/live_check.md`: live data vs the backtest's (features, state, z-scores,
weights, A signals). Last run (Dec 2026): features identical, state 100% identical, weights within 0.05 on
98% of days, every backtest A signal found live; the 4% extra live signals are fully explained
(open trades at the data end, recent listings).

## Known gaps vs the backtest (tracked, not fixed — fixing would change the rules)
* whole futures contracts: below ~€250k most futures targets round to 0 (report shows a note)
* the backtest resizes sleeves daily; live positions keep their entry size
* abroad (AI) orders need the size converted to local currency by hand
