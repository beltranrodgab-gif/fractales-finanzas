# Trial log — every version tested

Every rule set looked at counts as a trial, including failures. The deflated Sharpe ratio in
`fund_engine.py` uses the total below, so the result is judged against the best that luck could
produce from this many tries. Add a row for every new version before looking at its result.

| # | Date | File / test | Versions | Data | Note |
|---|---|---|---|---|---|
| 1 | 2026-12 | `quant_engine.py` filter sets + entry/exit setups | 15 | synthetic + demo | Hurst/HMM breakout; filters cut EV |
| 2 | 2026-12-05 | `system_a_test.py` v1 + nearby-settings grid | 10 | US Nasdaq-100 2010–26 | 6/8 checks passed |
| 3 | 2026-12-05 | market-state playbook, idle cash in QQQ | 3 | same | design 2010–18 |
| 4 | 2026-12-05 | more trades / wider / leverage | 8 | NDX + 40 ETFs | leverage hurt |
| 5 | 2026-12-05 | win-rate fixes (exits, stops, entry filters, combos) | 19 | NDX + ETFs | VIX>20 best |
| 6 | 2026-12-05 | unseen years 2000–09 | 2 | NDX + ETFs | held, lost in 2002/2008 |
| 7 | 2026-12-05 | `system_a_global_test.py` v2 | 3 | 11 EU/Asia markets | passed, crash brake failed |
| 8 | 2026-12-05 | `system_a_v3_test.py` fix-by-fix + combos | 14 | 13 unseen markets | limit entry best |
| 9 | 2026-12-05 | more trades: 5 triggers, short mirror, limit depth | 8 | all of the above | |
| 10 | 2026-12-05 | `system_a_v4_us_full.py` RSI vs any-of-5 | 2 | ~3,000 US stocks | |
| 11 | 2026-12-05 | `system_a_v4_account.py` slots × idle-cash use | 18 | same | |
| 12 | 2026-12-05 | `fund_engine.py` version choices (A, B, C) + account layers | 8 | same | design 2000–12 |
| 13 | 2026-12-05 | `fund_engine.py` follow-up: B as SPY vs momentum, C1 vs C2, vol target on/off (chosen AFTER seeing results) | 6 | same | B momentum failed 2013–now |
| 14 | 2026-12-05 | `fund_v2.py`: A sizing/heat/fractal, 11 B designs, B weighting, Markov chains, tactical bonds/gold, vol targeting, mild hedge | 34 | same | design 2000–12 |
| 15 | 2026-12-05 | `fund_boost.py`: B leverage cap, account leverage, B = QQQ / 50-50 | 10 | same | QQQ chosen (barely) on design |
| 16 | 2026-12-05 | `fund_leverage.py`: fixed, calm-only, Markov-gated, drawdown brake, B-only leverage | 11 | same | none passed the frozen rule; 1.4x + brake best trade-off |
| 17 | 2026-12-05 | `fund_markov2.py`: fast Markov chain, HMM forward filter, B-only, rebound boost, + drawdown brake | 11 | same | HMM filter (V4) passes the frozen rule |
| 18 | 2026-12-05 | `fund_markov3.py`: HMM 2–5 states × simple / quarter-Kelly / half-Kelly adaptive leverage | 13 | same | 2-state simple chosen |
| 19 | 2026-12-05 | `fund_states6.py`: regime-adaptive per-state Kelly allocation, 2/3/6 states × Kelly 0.25/0.5, + drawdown brake | 9 | same | 3-state K0.5 passes rule; 6-state K0.25 best Sharpe/drop |
| 20 | 2026-12-05 | `fund_states_more.py`: 8 / 9 / 10 states × Kelly 0.25/0.5 × brake (6 repeated for comparison) | 24 | same | 6 states remains best; 10 overfits |
| 21 | 2026-12-05 | `fund_v3.py`: strict fills, futures account, multi-asset trend M, turn-of-month, A abroad, ML filter / ML order on A, macro HMM, sector cap, picked vs all × Kelly 0.25/0.5 × brake | 19 | same + 11 markets abroad + 10 asset classes | strict fills applied to everything |
| 22 | 2026-12-05 | `fund_v4_search.py`: full grid — states 4/6/8 × HMM features × Kelly 0.25/0.35/0.5 × 4 A versions × 2 trend versions × gross cap 1.5/2/2.5 × crash cap none/1.75/1.25 × vol target none/20% × brake | 5,184 | same + 4 extra futures | plateau selection on design |
| 23 | 2026-12-05 | `fund_v5.py`: awareness layer — 16 readings × 7 systems pattern tests, 6 per-trade fractal tests, F1–F7 add-ons + 2 combinations; protection rule fixed once (first-passage probability) | 128 | same + FRED, Cboe, policy uncertainty, geopolitical risk, Fed calendar | 1 of 112 reading tests confirmed; F8 (tail Kelly + tilts) chosen |
| 24 | 2026-12-05 | `fund_v6.py`: weak spots — C sectors, C fast trigger, both, A calm 5 / calm 10, limit 0.25 / 0.75 ATR, Fed-meeting drift, QE in HMM, tilts off in QE, + 2 combinations | 12 | same + WALCL, monetary base | only Fed-meeting drift beat the base; chosen. RULES FROZEN after this |
| 25 | 2026-12-06 | `fund_v7_shadow.py` (shadow test, frozen rules untouched): System A pick order by snap-back (Ornstein-Uhlenbeck) bounce-to-noise, by fractal spreading speed (noise × days^Hurst), by "refraction" (fresh VIX>20 episodes first), and fresh-first + fractal combined. Adopt only if A's average trade AND sleeve return rise in BOTH 2000–12 and 2013–now; even then shadow book only until paper trading ends | 4 | same | OU + fractal speed passed (sleeve 3.4→4.7% / 4.7→5.2%, avg trade +0.30→+0.40% / +0.62→+0.69%), not statistically significant in 2013–now; refraction as a pick order = no effect (same episode age for all signals of a day); first 2 days of a VIX>20 episode weakest in both periods |
| 26 | 2026-12-06 | `fund_v7_prob.py` (shadow): walk-forward probability of profit for every System A signal (logistic model refit each January on closed trades only; clues: drop size, snap-back, fractal speed, Hurst, spring strength, volatility, momentum, $volume, VIX, days of nervousness, market trend). Fund tests: pick by probability, pick + size by probability (2.5–7.5%), pick + skip below 55%. Adopt rule: fund return AND Sharpe up in BOTH 2000–12 and 2013–now; shadow book only | 3 | same | all 3 passed; best = pick + size: 26.1→29.4% / 14.7→17.2% a year, Sharpe 1.24→1.35 / 0.82→0.94, worst drop 2013–now −25.8→−18.9%. AUC only 0.55–0.56; top bucket over-confident (82% predicted, 74% won); model leans on market trend, VIX and the 5-day drop, the physics scores add little |
| 27 | 2026-12-06 | `fund_v7_pressure.py` (shadow): the probability model + 6 pressure clues from daily volume and range (volume spike on the signal day, volume during the drop, up- vs down-day volume, price move per unit of volume, where the close sits in the day's range, its 5-day average). Fund test: pick + size by probability. Adopt rule: fund return AND Sharpe above the probability model WITHOUT pressure in BOTH periods | 1 | same + daily volume, high, low | **rejected**: 29.4→28.8% (2000–12, Sharpe 1.35→1.32), 17.2→17.3% (2013–now, Sharpe 0.94→0.94); worst drop worse (−22.0→−25.3%, −18.9→−23.3%); AUC unchanged or lower (0.551→0.550, 0.563→0.559). On its own, "price moved far on little volume" (impact) marks bigger average trades (top fifth +1.6% / +2.3% vs +0.3% / +0.5%) but not more frequent wins, so a win/lose model cannot use it. The daily shadow book uses the model without pressure (`models/prob_model.pkl`) |
| 28 | 2026-12-06 | `fund_v8_landscape.py` (shadow): Langevin / Fokker–Planck landscape. For each A signal, the past 250 days' volume-by-price profile is the landscape (heavily traded prices = valleys the price is drawn to); the stock's own 60-day volatility gives the random kicks. The Fokker–Planck equation (solved on a price grid) gives 3 clues: expected 5-day move, chance of hitting the stop (3.5 ATR below the close) within 10 days, and the local slope at today's price. They are added to the probability model (no pressure). Fund test: pick + size by probability. Adopt rule: fund return AND Sharpe above the probability model WITHOUT the landscape in BOTH 2000–12 and 2013–now | 1 | same + daily volume, high, low | **rejected**: better in 2000–12 (29.4→29.5%, Sharpe 1.35→1.37) but worse in 2013–now (17.2→16.1%, Sharpe 0.94→0.89); AUC 0.551→0.552 / 0.563→0.559. On their own the clues sort trades in the right direction in 2013–now (expected-move top fifth +1.38% vs bottom +0.60%; lowest stop chance +1.68%), but they overlap with clues the model already has (5-day drop, snap-back), so they add nothing new |
| | | **Total** | **5,580** | | |

**All historical data listed here has been looked at.** The only clean test left is paper
trading from now on (and a re-run on survivorship-free data such as Sharadar).
