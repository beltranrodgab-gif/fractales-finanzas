# Game plan — the most accurate map of all existing market conditions

Status: PLAN (2026-12-09). Measurement study: nothing trades. Every rule below goes into TRIALS.md before any data
is loaded; every method × number of conditions × input set is counted.

## What "accurate" means (there is no answer key, so we fix the tests in advance)
A condition is REAL only if it is:
1. **Found by independent methods**: at least 3 of the 4 discovery methods find it (same dates, overlap ≥ 50%).
2. **Stable**: it reappears when refit on other decades, on resampled history and in other countries.
3. **Repeated**: ≥ 8 separate episodes (country data counts).
4. **Lasting**: average length ≥ 10 trading days.
5. **Distinct**: what happens next (volatility, drawdown, correlation, returns over 20 days) differs clearly from its
   nearest neighbour, out of sample; otherwise the two are merged.
6. **Recognisable live**: the past-only reading matches the hindsight reading; days late and false alarms measured.

The count of conditions = the largest number where every condition passes 1–6.
Baseline to beat: row 80 — with 6 price/macro inputs only 2 regimes (calm / wild) were reliable and ≥ 4 could not be
identified. The new inputs must separate more, reliably, or we accept fewer.

## Phase 1 — Data (GitHub Actions, private repo; results only committed, never prices)
* US stocks 1998 → now, delisted included (Tiingo) → ~60 equal-weight industry groups + 11 sectors.
* Other assets: long Treasuries, gold, dollar, high-yield credit, commodities (ETFs where they exist, FRED series for
  longer history).
* Slow background: yield curve, credit spread, VIX and its term structure, Fed policy direction.
* Replication sets: ~30 country indexes; European and Japanese stock groups.

## Scope (amended): every market and every industry
* 34 markets each get their own catalogue (≥ 15 years of index history), plus a pooled catalogue across markets.
* Industries: an index per market × sector (and finer industry) built from filtered local stocks (rules S1–S6);
  one pooled industry catalogue, and every industry in every market is classified with it.
* Sources: Tiingo first (US stocks with delisted, China A-shares with delisted, US industry funds, country ETFs and
  funds as a second source per market, global sector ETFs); Yahoo for local indexes, volatility indexes and non-US
  stocks; FRED for rates, credit and currencies. Reliability filter: `discovery/clean.py` (R1–R8) + S1–S6.

## Phase 2 — Daily fingerprint (every value known at that day's close)
* **Matrix block**: correlation matrices of the groups and assets over 20 / 60 / 120 days (recent days weighted
  more), cleaned with random matrix theory (noise eigenvalues flattened) and Ledoit–Wolf shrinkage. Summaries:
  absorption ratio (how much moves as one), number of real forces beyond the noise limit, rotation of the main
  eigenvector, eigenvalue entropy, network (minimum spanning tree) length, stock–bond correlation, dispersion.
* **Level block**: trend, drawdown, volatility, breadth, credit, curve, VIX term structure.
* **Behaviour block**: trending vs mean-reverting (autocorrelation, Hurst), dispersion between stocks.

## Phase 3 — Discovery: four independent methods, 2…10 conditions each, refit yearly on past data only
* **D1 Matrix geometry**: Riemannian clustering of the cleaned matrices + level block.
* **D2 Jump model** (M4) on the fingerprint — persistent conditions.
* **D3 Hidden Markov model** (M3) on the fingerprint — 10 random starts per fit, as row 80.
* **D4 Change points → groups**: cut history where behaviour changes, then group similar segments.
* Top-down catalogue (known conditions from history and research, famous episodes, macro seasons) = list of
  hypotheses to check against what D1–D4 find: in both = confirmed; data only = new discovery; list only = folklore.
* Optional counted candidate: wavelet-cleaned inputs (Fourier filtering already failed twice, rows 79–80).

## Phase 4 — Decide how many conditions exist
Apply tests 1–6 to every method and count; consensus across methods decides; compare with row 80's 2 regimes.
Nested check: broad conditions (e.g. calm / stress / crisis) and their sub-conditions reported as two levels.

## Phase 5 — Profile card for each condition
Fingerprint on every dimension; how often and how long; what comes before and after; real dates; returns,
volatility and drawdown during and after; trending or mean-reverting; how each fund sleeve did; a plain-language rule
that approximates it.

## Phase 6 — Final checks
* Other countries: do the same conditions appear?
* Locked 2020-01-01 → now, used once: are COVID 2020 and the 2022 rate shock recognised, how early, how many false
  alarms?

## Deliverables
The condition catalogue (count + profile cards), the past-only detector for each, and the accuracy report. Next step
after this: transition probabilities (H3: M3 probabilities graded by M4) and then strategies per condition.
