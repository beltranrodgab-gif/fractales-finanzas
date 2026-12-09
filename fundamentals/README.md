# Fundamental Intelligence & Risk Adjustment Layer

Status: **built, tested on synthetic data, DISABLED** (`integration.ENABLED = False`). Validation = TRIALS.md rows 87–91,
pre-registered before any real result. Nothing here changes paper or live orders without explicit approval.

## Phase 1 — How the engine works and where this layer plugs in

| Part | Where | What it does |
|---|---|---|
| Trade generation | `fund_engine.stock_pass` (backtest), `paper_daily.py` (daily) | System A (US dips): close > 200-day average, > $5, $volume > $10M, yesterday's VIX > 20, RSI(2) < 15, Hurst < 0.5; limit at close − 0.5 ATR. AI (abroad) and C (crash shorts) are similar price rules. Every other sleeve (B, M, T, H, TOM, FOMC) trades indexes/futures — **company fundamentals cannot apply to them** |
| Probability | `prob_model.py` (shadow book only) | Walk-forward model of P(profit) per A trade from 13 price clues (RSI, Hurst, snap-back/OU, fractal spread, returns, liquidity, VIX, VIX age, SPY vs 200-day). Live orders use no probability |
| Market regime / risk | `fund_core.py`, 6-state HMM | State probabilities → per-state quarter-Kelly sleeve weights (tail-α cut) → awareness tilts (stress data) → caps (gross ≤ 1.5, stock exposure ≤ 1.75) → kill switches (stale data, −3% day, −15% from peak, CUSUM on A) |
| Position size | `paper_daily.py`: `w = A_W * W.A` | Each A trade = 5% × the engine's A weight; stop 3 ATR; ≤ 20 slots; ≤ 5 per sector |
| Losing streaks | CUSUM monitor, drawdown kill switch, Kelly shrinkage | A at half size after a CUSUM alarm; no new entries after −15% from peak |

**Integration point:** per-trade, at the size line of A (and later AI/C if ever tested), as a multiplier on the
engine's proposed size, plus an optional per-trade veto (exceptional events). The engine's probability, regime,
sleeve weights and caps are untouched. If the fundamental data is unavailable, the multiplier is 1.

## Phase 2 — Which fundamental information could add something THIS strategy lacks

System A buys a stock after a sharp 2–5 day drop and sells into the bounce within ≤ 10 days. Its edge is short-term
mean reversion; its known weakness is the dip that is not noise but news — a company in real trouble keeps falling
(TRIALS rows 43–46 show big losses are mostly *not* gap-on-news drops, and that tighter stops cost more than they save).
So the useful question is not "is this a good company?" but **"is this dip more likely to be a permanent repricing?"**

| Variable group | Why it could matter for a 10-day dip trade | Expected use |
|---|---|---|
| Distress (Altman Z'', negative equity, repeated losses, cash runway) | distressed firms' drops are more often the start of a collapse (fat left tail) | severe-loss probability → size |
| Financial health (cash flow, margins, leverage, coverage, liquidity) | weak balance sheets amplify bad news | size |
| Business stability (revenue volatility, repeated declines, margin erosion) | unstable businesses reprice more often | size |
| Management (dilution, stock pay, debt and goodwill jumps, auditor changes) | dilution and acquisitive debt are classic slow-burn risks | size |
| Industry (cyclical, commodity, rate-sensitive, binary R&D) | sector shocks move whole groups; binary R&D drops are permanent | size |
| **Exceptional filings** (bankruptcy 8-K 1.03, non-reliance/restatement 8-K 4.02, delisting notice 8-K 3.01, late-filing NT 10-K/Q) | discontinuous events that price patterns cannot model | veto / cap |

**Double counting:** much of this is already in the price (a falling company has a falling price, high volatility,
low 252-day return — all inside the probability model). Row 87 therefore tests fundamentals *on top of* the price
clues, not alone. Prior from this project: value + profitability had no edge as a standalone book (row 72), and a
cross-sectional composite did not help A (row 85) — so the prior for fundamentals as a *return* signal is weak; the
plausible role is *tail risk*.

Not measurable from free point-in-time data and therefore **not scored** (never faked): customer/supplier
concentration, moats, pricing power, recurring revenue, disruption, management credibility, news, litigation,
regulatory investigations, geopolitics, going-concern text.

## Phase 3 — Design

**Data** (`sec_bulk.py`): the SEC's free bulk files — `companyfacts.zip` (every XBRL fact since 2009 with its filing
date) and `submissions.zip` (every filing with form, date, 8-K items, names, SIC). Point-in-time: a fact is usable only
from the day *after* its filing date; for each (company, metric, fiscal year) only the **first filed** value is kept,
so restatements can never leak backwards. Store schema (`schema.py`): company, metric, value, period end, publication
date, retrieval date, source, reliability, confidence. Ticker → company: SEC current ticker with overlapping filing
history, else a unique normalized-name match; anything else is *unmapped* and treated as neutral.

**Scoring** (`scoring.py`, 0–100 = severity of risk): 22 yes/no checks in five groups; each group's score = 100 ×
(risks + ½ × missing) / applicable checks (missing counts as half a risk — it can never look healthy; checks that do
not apply, e.g. a current ratio for a bank, are skipped). Composite = 35% health + 25% distress + 15% business +
15% management + 10% industry (a-priori weights). Bands: < 20 very low, < 40 low, < 60 moderate, < 80 high, else
critical. Also: data confidence (share of applicable checks with data, halved if the report is > 15 months old;
unusable after 24 months), trend (score minus last year's), Altman Z'', exceptional-event flag with reasons.
Distress probability: walk-forward logistic P(failure delisting within 12 months), calibration reported.

**Integration** (`integration.py`): size × (1 + adjustment): very low 0, low 0, moderate −3.5%, high −10%,
critical −22.5% (midpoints of the brief's ranges); positive adjustments (+3% / +2%) exist only to be tested (row 90);
exceptional event → no new entry (the backtest equivalent of "manual review"); no record / low confidence → 1.0.
Probability adjustments only through row 91 (a walk-forward model with fundamentals inside the probability-sized book),
and only if row 87 shows a calibration gain.

Kelly: the engine already applies quarter-Kelly at the sleeve level with tail cuts; per-trade Kelly would need a
reliable per-trade payoff distribution, which the probability model does not yet provide (AUC ≈ 0.55). Not added.

## Phase 4 — Validation (TRIALS rows 87–91)

Run: `.github/workflows/research_fundamentals.yml` in the private repo (SEC + Yahoo + Tiingo reachable there).
Stages: `python -m fundamentals.experiment sec | signals | fund | analyze` → `out/fil_*.csv`.
