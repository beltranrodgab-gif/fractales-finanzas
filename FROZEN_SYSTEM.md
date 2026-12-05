# Frozen system — the exact rules for paper trading (frozen 2026-12-05)

These are the rules selected by `fund_v6.py` after 5,571 trials (see `TRIALS.md`). **No rule changes
during paper trading** (minimum 6 months, ideally 12). Only execution details (order types, contract
rounding, data source) may change. Ideas go into shadow books, never straight into the live rules.

## Backtest result (2000 – Dec 2026, free survivor-only data → optimistic)
| | 2000–12 (design) | 2013–now (check) | All years |
|---|---|---|---|
| Return per year | 26.1% | 14.7% | 20.1% |
| Sharpe | 1.24 | 0.82 | 1.03 |
| Worst drop | −22.0% | −25.8% | −25.8% |
Up 24 of 27 years; worst year −10.7% (2016); estimated 1987-style day −35%. Deflated Sharpe 93.7%.
**Expect the check-period level (~15%/yr) minus the survivorship bias, i.e. lower.**

## The systems (sleeves)
| Sleeve | Rule |
|---|---|
| **A — dip buyer (US)** | All US common stocks (Nasdaq, NYSE, NYSE American). Signal at the close when: close > 200-day average, price > $5, 20-day avg $volume > $10M, **yesterday's VIX > 20**, RSI(2) < 15, variance-ratio Hurst (100 days, lag 10) < 0.5. Order: limit buy at close − 0.5×ATR(10), valid next day only (counts as filled only if the low trades 0.1% through). Exit: RSI(2) > 65 or 10 days → sell next open. Stop: entry − 3×ATR. 20 slots × 5% (equal), lowest RSI first, **max 5 slots per sector**. |
| **B — trend** | 50% S&P 500 + 50% Nasdaq-100 futures (MES/MNQ). On when SPY's 12-month return > 0 at the last month-end; off otherwise. Size = weight × (1 − A's slot use yesterday). |
| **C — crash shorts** | Only in the crash regime (SPY < 200-day average AND yesterday's VIX > 25). Short stocks: close < 200-day average, price > $5, $volume ≥ $50M, VIX > 20, RSI(2) > 85. Limit short at close + 0.5×ATR next day (0.1% through); cover RSI(2) < 35 or 10 days; stop entry + 3×ATR. 10 slots × 4%, highest RSI first. Borrow fee assumed 5%/yr. |
| **H — hedge** | Short S&P 500 futures = weight × A's slot use. |
| **T — safe haven** | 50% long-term Treasuries + 50% gold (futures or UCITS ETFs). |
| **M — multi-asset trend** | Month-end, 10 markets (US large caps, Nasdaq-100, world ex-US, emerging, REITs, long and medium Treasuries, gold, commodities, US dollar): long if 12-month excess return > 0, short if < 0; each 10%/yr vol ÷ number of markets (cap ±2×). |
| **TOM — turn of month** | Long S&P futures on the last 2 and first 3 trading days of each month. |
| **AI — A abroad** | Same dip rules (close > 200-day average, yesterday's US VIX > 20, RSI(2) < 15) on ~207 large stocks in 11 markets; 10 slots × 10%. |
| **FOMC — Fed drift** | Long S&P futures the day before and the day of every scheduled Fed decision. |

## The engine (decides how much of each sleeve)
1. **Market state:** 6-state hidden Markov model on SPY 5-day return, 20-day volatility, log VIX,
   distance from the 200-day average, yield curve (10y − 3m), credit (high-yield vs Treasury funds,
   60 days). Refit every January on past data only; filtered daily; tomorrow's state mix via the transition matrix.
2. **Weights per state:** fractional Kelly 0.25 on past excess returns per state (50% shrinkage to
   all-state values, covariance 50% to its diagonal), Kelly cut where a sleeve's left tail is fat
   (× clip(tail α / 3, 0.5, 1)). Bounds: A 0.5–1.5, B 0–1.5, C 0–1.5, H 0–0.6, T 0–0.3, M 0–2,
   TOM 0–1, AI 0–1, FOMC 0–1.
3. **Awareness tilts (±20% max):** readings that passed the 2000–12 tests — A: NFCI, St. Louis
   stress index, jobless claims; C: VIX, MSM volatility, P(high-vol regime), credit spread and its
   change, NFCI, St. Louis stress, claims, policy uncertainty; M: MSM volatility; AI: NFCI.
4. **Caps (yesterday's positions):** gross ≤ 1.5; estimated stock-market exposure ≤ 1.75
   (1987-style −20% day ≈ −35%). Margin loans only if stock longs > 100% (T-bill + 1.5%).

## Kill switches (no new entries, exits still run)
Stale data (SPY bar older than 4 days) · > 20% of downloads failed · two data sources disagree
> 1% on a traded instrument · account −3% in a day · account > 15% below its peak ·
CUSUM alarm on A (monthly) → A at half size until 3 months back on target.

## Pass / fail for paper trading (decided now)
* A fill rate within ±10 points of the backtest's (~38% of limit orders)
* average closed A trade not significantly below the backtest's (≈ +1%) after ≥ 150 trades
* futures/exit slippage < 0.05% per trade on average
* zero rule violations (caps, kill switches, manual overrides)
* paper return tracking: daily paper vs replayed-backtest return correlation > 0.9
