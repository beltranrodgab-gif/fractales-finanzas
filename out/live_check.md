# Live-data check

Overlap: 2024-01-02 → 2026-12-04 (735 days)

## 1. HMM features

| feature   |   median_abs_diff |   max_abs_diff |   corr |
|:----------|------------------:|---------------:|-------:|
| r5        |                 0 |         0      | 1      |
| v20       |                 0 |         0      | 1      |
| lvix      |                 0 |         0.1603 | 0.9995 |
| d200      |                 0 |         0      | 1      |
| curve     |                 0 |         0      | 1      |
| credit    |                 0 |         0      | 1      |

Most likely state identical on **100.0%** of days.

## 2. Awareness z-scores

| reading    |   median_abs_diff |   corr |
|:-----------|------------------:|-------:|
| vix        |             0     |      1 |
| vix_term   |             0     |      1 |
| vvix       |             0     |      1 |
| msm_vol    |             0.012 |      1 |
| msm_p_hi   |             0.061 |      1 |
| tail_mkt   |             0     |      1 |
| mf_width   |             0     |      1 |
| credit     |             0     |      1 |
| credit_chg |             0     |      1 |
| nfci       |             0     |      1 |
| stlfsi     |             0     |      1 |
| curve      |             0     |      1 |
| claims_chg |             0     |      1 |
| skew       |             0     |      1 |
| epu        |             0     |      1 |
| gpr        |             0     |      1 |

## 3. Next-day sleeve weights, live inputs vs backtest

|      |   mean |   50% |   95% |   max |
|:-----|-------:|------:|------:|------:|
| A    |  0     | 0     | 0     | 0.054 |
| B    |  0     | 0     | 0     | 0.053 |
| C    |  0     | 0     | 0.001 | 0.01  |
| H    |  0     | 0     | 0     | 0.01  |
| T    |  0     | 0     | 0     | 0.004 |
| M    |  0.003 | 0.002 | 0.009 | 0.039 |
| TOM  |  0     | 0     | 0     | 0.011 |
| AI   |  0     | 0     | 0     | 0.033 |
| FOMC |  0     | 0     | 0     | 0.013 |

Days with every sleeve within 0.05: 99.9%

## 4. System A raw signals (same stock, same day)

Days compared: 15 (2026-07-30 → 2026-12-01)
Backtest signals 1830 · live 1904 · in both 1830 → backtest signals found live: **100.0%**, live signals in backtest: **96.1%**

Missing live (sample): 

Extra live (sample): ANDG 2026-11-19, ANDG 2026-11-20, ANDG 2026-11-30, ANDG 2026-12-01, ARHS 2026-12-01, ASO 2026-12-01, AZO 2026-11-30, AZO 2026-12-01, BETA 2026-11-17, BETA 2026-11-18
### Extra live signals explained

|                                              |   signals |
|:---------------------------------------------|----------:|
| after the backtest's last (unfinished) trade |        54 |
| short history (backtest needs 300 days)      |        20 |
