# Paper trading — daily runbook

Rules: `FROZEN_SYSTEM.md` (no rule changes during paper trading). Engine: `fund_core.py` + `models/frozen_model.pkl`.

## Once
```bash
pip install yfinance exchange_calendars pandas numpy scipy hmmlearn numba xlrd tabulate matplotlib
python export_model.py      # ~5 min; writes models/frozen_model.pkl (re-run every January)
python replay_test.py       # must say PASSED: daily engine = backtest, day by day
```

## Every trading day — simulated account (no broker needed)
```bash
python paper_sim.py --start 100000    # first time only: opens the paper account (fake money)
python paper_sim.py                   # every evening after the US close (from 22:30 CET)
```
`paper_sim.py` is the broker: it fills yesterday's orders against today's real prices with the backtest's
rules (limits must trade 0.1% through, stops, exits at the open, whole futures contracts, commissions,
interest, borrow fees), updates `positions.csv`, `futures.csv`, `equity.csv`, logs every fill and closed
trade in `logs/`, then runs `paper_daily.py` for tomorrow's orders and report (`out/report_<day>.md`).
Missed a day? The next run settles every missed session and applies the exit rules by itself.
The account files and `out/orders_*.csv` are committed to git, so the account survives a new computer.

Tested on 25 Nov – 4 Dec 2026 orders: every fill decision and exit (day and return) matched the backtest.

## Fully automatic (GitHub Actions, free on this public repository)
`.github/workflows/paper.yml` runs `paper_sim.py` every weekday at 22:30 UTC (23:30 CET) on GitHub's
computers and commits the account, orders and report. Nothing to run yourself: open
`out/report_<next trading day>.md` on GitHub. Run it by hand: Actions tab → "Paper trading (daily)" →
"Run workflow". A failed run shows a red ✗ in the Actions tab (GitHub also emails you); the next run
catches up automatically. Each January: re-run `export_model.py` and commit `models/frozen_model.pkl`.

## Probability shadow book (not traded)
Each day with A candidates, `paper_daily.py` scores them with `models/prob_model.pkl` (from `fund_v7_pressure.py`,
trained on trades closed before 1 January), writes `P(profit)` in the real A orders' notes, and logs to
`logs/shadow_prob.csv` what a book that picks by P and sizes 2.5–7.5% by it would buy (TRIALS row 26). Real
orders are unchanged. Simplification: the shadow picks use the real book's free slots and sector counts.
Live clues were checked against the backtest's (identical on 150 recent signals). Re-run
`fund_v7_pressure.py` each January (after `export_model.py`) so the model learns from the past year.

## Calm index-dip shadow book (not traded)
TRIALS row 48: buy SPY / QQQ dips (RSI(2) < 10) in calm uptrends (yesterday's VIX ≤ 20, close above the 200-day
average), sell at the next open after a close above the 5-day average or after 10 days. `paper_daily.py` rebuilds
the state from price history every day, logs it to `logs/shadow_calm.csv` and shows it in the report. Not traded.

## Later — real broker (age 18+, or an adult's account)
`paper_daily.py` alone, with the orders entered at the broker (or the IBKR link, task 9).

## Weekly
`python live_check.py` → `out/live_check.md`: live data vs the backtest's (features, state, z-scores,
weights, A signals). Last run (Dec 2026): features identical, state 100% identical, weights within 0.05 on
98% of days, every backtest A signal found live; the 4% extra live signals are fully explained
(open trades at the data end, recent listings).

## ETF mode (execution change, 2026-12-07)
Below €/$250,000 of equity the four futures targets (MES, MNQ, MGC, ZN — the netted M, B, TOM, FOMC, T and H exposure) are held as
exact-dollar ETF positions instead of whole contracts: MES → SPY, MNQ → QQQ, MGC → GLD, ZN → IEF. Same weights, same signals; only the
instrument changes. `paper_sim.py` holds them like the trend-sleeve ETF markets (P&L on the notional, 0.05% on every change) and charges
the T-bill rate on their notional, because the backtest's futures earn the excess return (an ETF bought with cash earns the T-bill rate
on top). Why: at €100k every micro-futures target rounded to 0 contracts, so the account missed the sleeves that earn most of the
return (M alone ≈ 4.6 points a year 2013–now in the fair-data backtest, TRIALS row 64). Real broker later: use the UCITS equivalents.

## Known gaps vs the backtest (tracked, not fixed — fixing would change the rules)
* whole futures contracts: below ~€250k most futures targets round to 0 → handled by ETF mode above (from 2026-12-07)
* the backtest resizes sleeves daily; live positions keep their entry size
* abroad (AI) orders need the size converted to local currency by hand
