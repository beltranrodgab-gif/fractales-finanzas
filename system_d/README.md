# System D — statistical long/short (shadow research, TRIALS.md row 58)

Same principle as System A: trade only when the **measured expected value after costs is positive**, and
take **many small, independent bets** so results converge to the edge (law of large numbers).
Not part of the frozen fund. Nothing here changes `FROZEN_SYSTEM.md`.

## How D differs from A

| | System A | System D |
|---|---|---|
| Edge | being paid to buy panic: strong stocks after a sharp drop while VIX > 20 | small statistical edges found by 5 techniques, any market |
| When it trades | only in fear (VIX > 20) | every day |
| Direction | long only | long **and** short |
| Universe | stocks above their 200-day average | all liquid US stocks (price > $5, 20-day $volume > $10M) not classed "random" by Hurst |
| Signal | fixed rule: RSI(2) < 15, limit entry 0.5 ATR below the close | walk-forward logistic model → P(up) → EV long / EV short after costs |
| Holding | until RSI(2) > 65 or 10 days, 3-ATR stop | 1, 3, 5, 10 or 20 days; the horizon is chosen each January from past out-of-sample results |
| Sizing | 20 slots × 5% | fixed risk: 0.75% of equity on a 2.5-σ adverse move, ≤ 5% each |
| Risk caps | 5 per sector | ≤ 60 positions, gross ≤ 150%, net ≤ ±50%, ≤ 3 per correlation cluster per side, no pair correlated > 0.7 on the same side |
| Rules | fixed by hand, frozen | learned each January from past data only |

## The 5 techniques (one module each)

| Module | Technique | Used as |
|---|---|---|
| `hurst.py` | rolling Hurst (variance ratio, 100 days, lag 10) | filter (random → skip) + trend / reversal features |
| `leadlag.py` | cross-correlation at lags 1–5 vs the 100 most-traded stocks | leader's visible move × its historical correlation |
| `markov.py` | 3-state chain (down / flat / up at ±0.5σ) per stock | P^h(up) − P^h(down) from today's state |
| `correlation.py` | yearly correlation matrix, clusters, correlation with the market | exposure caps + a feature |
| `patterns.py` | k-means on shape + spread of the last 20 days | each pattern cluster's past forward return |

`ev.py` combines them, `portfolio.py` sizes and caps, `backtest.py` simulates, `validate.py` measures,
`pipeline.py` wires it all, `run_system_d.py` runs real data + controls + the fund test. Settings: `config.toml`.

## Validation

* Walk-forward only: every model, codebook, leader list, transition matrix and cluster is refit each January
  on data whose outcomes were complete **before** that January.
* Trade at the close **after** the signal. Costs per side: 0.01% commission + 0.03% / 0.07% half-spread
  (by liquidity) + 0.02% slippage; shorts pay 1.5%/yr borrow.
* Report: trades, win rate, EV per trade with a 95% bootstrap interval (trades on the same day resampled
  together), Sharpe, max drawdown, long share.
* **Controls**: the whole pipeline re-run on (1) each stock's returns shuffled in time and (2) each stock's
  returns rotated by a random offset. Any edge there = overfit or leak, and the run is rejected.

## Trial 62: D-neutral + awareness (`--neutral --awareness`)

Rows 58–59 failed because free data holds only surviving stocks: every stock drifts up, so a model that just
says "long" looks good, even on shuffled data. Row 62 removes that payoff, so only patterns that unfold over time can pay:
* **market hedge** (`neutral.py`): each trade is hedged against the equal-weight market of the same price set, with
  a beta refit each January; P&L and targets use hedged returns;
* **relative target**: predict whether a stock beats the day's median candidate, not whether it goes up;
* **balanced book**: net exposure ≤ ±10%;
* **awareness as context**: composite stress z, VIX z and their products with the stock features (a pattern may pay
  more in fear); the awareness protection switch blocks new trades;
* **adopt rule compares real with control**: real must beat EACH randomized control (95% CI of the difference > 0)
  in both periods, not just make money.

Runs on GitHub Actions (`.github/workflows/system_d.yml`) because it needs fresh downloads.

## Run

```bash
PYTHONPATH=. python -m system_d.run_system_d --quick --no-controls   # 400 stocks, ~2 min smoke test
PYTHONPATH=. python -m system_d.run_system_d                         # full: all stocks, controls, fund test
PYTHONPATH=. python -m system_d.run_system_d --neutral --awareness  # trial 62 (needs network)
python -m pytest tests -q                                            # unit tests (synthetic data with known answers)
```

Outputs go to `out/system_d_*.csv` (trade log, daily P&L, report, horizon table, fund comparison).

## Caveats

* Free data contains only stocks that still exist (survivorship bias): results are optimistic.
* Holding a long/short book needs a margin account; shorting is not available to a 15-year-old, so live use
  would be paper only until an adult account or age 18.
