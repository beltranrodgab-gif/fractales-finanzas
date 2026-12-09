# Blueprint — market-condition engine + a strategy for each condition

Status: DRAFT blueprint (2026-12-09). Nothing here has been run; every test below is pre-registered in TRIALS.md first.

## The vision
Build several high-return strategies, each made for one market condition, and run the right one at the right time.
That takes two parts:
1. **The engine** (this blueprint, built first): which condition are we in now, how sure are we, and what are the chances
   of moving to each other condition?
2. **The strategies** (one per condition, tuned "as if every day were that condition"; capitulation was first —
   row 106).

Priorities, in order: **returns, reliability, win rate, accuracy**. Simplicity is not a goal.

## The engine
### Condition detector
* **M4 — statistical jump model** (the main candidate): learns conditions from the data like a hidden Markov model,
  but pays a penalty for every switch, so conditions last longer, flicker less and keep their meaning when refit.
* **M3 — hidden Markov model**: the benchmark M4 must beat out of sample, or M3 is used.
* **H1 — hybrid, soft jump model** ("continuous jump model"): M4's switching penalty (steady conditions that keep
  their meaning) + M3's probabilities ("75% X, 20% Y"), so transition probabilities come straight from the model.
* **H2 — hybrid, agreement**: M3 and M4 side by side; a condition is confirmed only when both agree, otherwise
  "uncertain" (strategies smaller or waiting). Fewer false switches, but later at turning points.
* **M1 — the 6 rule-based states**: a reference point only (every past strategy result is measured on them).
* **M6 — outcome-defined conditions**: ON THE SHELF, kept for the returns-testing stage, not part of the engine.

### Inputs
Trend and drawdown; realized volatility, VIX and its term structure; breadth (% above 50-day average, new highs vs
lows); credit spreads, yield curve and rate moves; dollar, gold, bonds; sector rotation. Each input is known at the
day's close; nothing uses the future.

### Live detection
Daily after the close: the current condition, days in it, confidence (the model's probability, and whether M4 and M3
agree), and an early warning when the probability of a change rises.

### Transition probabilities (for the winning detector)
1. Base rates: how often condition X became Y within 1, 5, 21 and 63 days.
2. Duration-aware: chances depend on how long the condition has lasted.
3. Input-aware: today's inputs adjust the base rates (e.g. credit spreads widening).
Each level must beat the one below on unseen data (Brier score and calibration), or it is dropped.

## Scorecard for the engine (what makes a good condition for strategies)
1. **Useful for strategies**: the conditions separate what works — strategy returns differ clearly between them.
2. **Reliable**: the same conditions appear in both halves of history, in other countries and in the locked exam.
3. **Tradeable**: conditions last long enough to deploy a strategy (few switches of only a few days).
4. **Accurate**: the live reading matches the condition seen in hindsight; few days late; few false alarms;
   transition probabilities calibrated (30% means it happens ~30% of the time).

## Guards against fooling ourselves
* Walk-forward only: every model refit each year on past data.
* Locked final exam: 2020-01-01 onwards, used once.
* Every candidate and setting counted in TRIALS.md.
* ~30 country indexes added so rare conditions (crash, capitulation) have enough examples.
* Switching costs and a 1-day delay in every return test.

## Build order
1. Shared inputs + history (US from 1993; country indexes).
2. Pre-register the scorecard; run H1, H2, M4 and M3 (M1 for reference) walk-forward; the scorecard picks the engine.
3. Transition models for the winner.
4. Locked 2020+ exam, once.
5. Live: daily run in the private repo + dashboard.
6. Strategies per condition, starting with the engine's conditions (M6 tested here for returns).
