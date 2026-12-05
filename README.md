# fractales-finanzas — Demo Quant Engine

A Colab-ready demo: a Hurst + HMM regime filter on a 20-day breakout strategy, backtested walk-forward.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/beltranrodgab-gif/fractales-finanzas/blob/main/quant_engine.ipynb)

(If the repository is private, upload `quant_engine.ipynb` to Colab via *File → Upload notebook*.)

## What it does

| Step | Detail |
|---|---|
| Data | SPY, ^VIX + current S&P 500 members fetched from Wikipedia (`UNIVERSE = "sp500"`, default; falls back to `"sp100"`), ~100 large caps (`"sp100"`) or the original 20 (`"demo20"`), daily 2018-2024, `yfinance` adjusted OHLCV. All lists are today's large caps, so results carry survivorship bias |
| Hurst | Rolling 100-return generalised Hurst (q=2, lags 1-10, drift removed) per stock, plus a small-sample bias offset so random walks read 0.50 |
| HMM | 3-state Gaussian HMM on `[SPY log return, 20d realised vol, log VIX]`; **forward-filtered** (causal) probabilities; expanding refit each test year; states sorted by vol → 0 = calm |
| Signal | 20-day-high breakout, only if `H > 0.55`, `HMM == 0`, `VolumeZ < 2`. `entry_mode="stop"` (default): buy-stop at the 20-day high, filled intraday at `max(open, level)` (early entry). `"next_open"`: close above the high, buy next open (late entry). A cell compares every entry × exit combination |
| Risk | Stop = entry − 2·ATR(20), size = 0.5 % equity / stop distance, ≤20 % per name, ≤2× gross (`max_gross`; 6 %/yr margin interest on borrowed cash). Set `max_gross=1.0` for no leverage |
| Exit | `exit_mode="hybrid"` (default): sell half at +1R, stop on the rest → entry, rest runs until close < 10-day low (small steady wins + big wins). `"winrate"`: +1R target, stop raised to +0.1R once +0.6R is reached, 15-day time stop. `"trend"`: original stop + 10-day-low exit, which lets winners run |
| Extra filter | `ALL + trend`: the three filters plus stock and SPY above their 200-day average |
| Costs | 0.05 % of notional per side |
| Walk-forward | Train 2018-2021 (HMM fit in-sample), test 2022-2024 (HMM fit on past data only) |
| Reliability | Signal-level study: every filtered signal traded on its own (no capital limit), with month-cluster bootstrap 95 % CIs for win rate and EV, P(EV ≤ 0), and a paired bootstrap test of filter vs no filter |
| Output | Trades, signals skipped for lack of capital, win rate, EV (R, $, %), profit factor, CAGR, Sharpe, MaxDD for no filter / each filter alone / all filters / SPY, plus equity and regime charts |

## Files

- `quant_engine.ipynb` — the Colab notebook
- `quant_engine.py` — the same code as a script (`# %%` cells); source of truth
- `tools/build_notebook.py` — regenerates the notebook from the script: `python tools/build_notebook.py`

If Yahoo can't be reached, the engine falls back to **synthetic** regime-switching data and labels every table and chart as SYNTHETIC. Those numbers are not market results.

*Educational demo — not investment advice.*

## Fund engine and paper trading (2026-12)

| File | What it does |
|---|---|
| `system_a_test.py`, `system_a_global_test.py`, `system_a_v3_test.py`, `system_a_v4_us_full.py`, `system_a_v4_account.py` | Step-by-step real-data tests of System A (dip buyer) |
| `fund_engine.py` | Systems A + B + C in one account: T-bill interest on cash, volatility target, leverage rule, deflated Sharpe |
| `fund_v2.py` → `fund_boost.py` → `fund_leverage.py` → `fund_markov2.py` → `fund_markov3.py` → `fund_states6.py` → `fund_states_more.py` | Improvement steps: sizing, Markov chains, hedge, leverage, 6-state regime engine |
| `awareness_data.py`, `fractal_layer.py`, `awareness_engine.py` | Event/stress data (FRED, Cboe, uncertainty, geopolitical risk, Fed calendar; EODHD adapters), Mandelbrot fractal layer (MSM, tail index, MF-DFA, Hurst), awareness engine (pattern-or-coincidence tests, tilts, protection mode, stress Markov chain) |
| `fund_v5.py` | **Current best:** v4 pick + fractal (tail-adjusted) Kelly + soft awareness tilts |
| `fund_v4_search.py` | Previous best: search over 5,184 variations (states, Kelly, A version, trend version, gross cap, crash cap, vol target, brake) with a risk rule and plateau selection on 2000–12 |
| `fund_v3.py` | All free fixes: 6-state engine + strict fills, futures account, multi-asset trend, turn-of-month, System A abroad, macro HMM, ML filter, sector cap, CUSUM monitor, stress tests (`FILLS=loose` env var reruns the old optimistic fills) |
| `tools/fetch_sectors.py` | Downloads sector labels for the sector cap (data_cache/sectors.csv) |
| `TRIALS.md` | Log of every version tested (used by the deflated Sharpe check) |
| `daily_orders.py` | Daily order list with kill switches for paper trading (run after the US close) |

All tests use free yfinance data (survivors only), so results are optimistic until re-run on
survivorship-free data such as Sharadar.

## Paper trading
* `PAPER_TRADING.md` — daily runbook · `paper_daily.py` — orders + report · `paper_sim.py` — simulated broker account · `live_check.py` — live vs backtest data · `fund_core.py` / `replay_test.py` — engine core, proven equal to the backtest
