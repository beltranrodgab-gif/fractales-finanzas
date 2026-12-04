# fractales-finanzas — Demo Quant Engine

A Colab-ready demo: a Hurst + HMM regime filter on a 20-day breakout strategy, backtested walk-forward.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/beltranrodgab-gif/fractales-finanzas/blob/main/quant_engine.ipynb)

(If the repository is private, upload `quant_engine.ipynb` to Colab via *File → Upload notebook*.)

## What it does

| Step | Detail |
|---|---|
| Data | SPY, ^VIX + ~100 S&P 100-style large caps (`UNIVERSE = "sp100"`, default) or the original 20 (`"demo20"`), daily 2018-2024, `yfinance` adjusted OHLCV. Both lists are today's large caps, so results carry survivorship bias |
| Hurst | Rolling 100-return generalised Hurst (q=2, lags 1-10) per stock; calibrated ≈0.49 on random walks |
| HMM | 3-state Gaussian HMM on `[SPY log return, 20d realised vol, log VIX]`; **forward-filtered** (causal) probabilities; expanding refit each test year; states sorted by vol → 0 = calm |
| Signal | Close > prior 20-day high, entered at **next open**, only if `H > 0.55`, `HMM == 0`, `VolumeZ < 2` |
| Risk | Stop = entry − 2·ATR(20), size = 0.5 % equity / stop distance, ≤20 % per name, ≤2× gross (`max_gross`; 6 %/yr margin interest on borrowed cash). Set `max_gross=1.0` for no leverage |
| Exit | Stop hit intraday, or close < prior 10-day low → next open |
| Costs | 0.05 % of notional per side |
| Walk-forward | Train 2018-2021 (HMM fit in-sample), test 2022-2024 (HMM fit on past data only) |
| Output | Trades, signals skipped for lack of capital, win rate, EV (R, $, %), profit factor, CAGR, Sharpe, MaxDD for no filter / each filter alone / all filters / SPY, plus equity and regime charts |

## Files

- `quant_engine.ipynb` — the Colab notebook
- `quant_engine.py` — the same code as a script (`# %%` cells); source of truth
- `tools/build_notebook.py` — regenerates the notebook from the script: `python tools/build_notebook.py`

If Yahoo can't be reached, the engine falls back to **synthetic** regime-switching data and labels every table and chart as SYNTHETIC. Those numbers are not market results.

*Educational demo — not investment advice.*
