# Capitulation research — step 1 (measurement)

Code: `capitulation/study.py` (`us` = US market + 11 US sectors + 6,861 US stocks from Tiingo, delisted included;
`world` = 28 country / broad indexes from Yahoo). Outputs: `out/cap_us_*`, `out/cap_world_*`.

This is **measurement, not trials**. No trading rule is adopted here. Each finding is a candidate for a
pre-registered trial (step 2), judged on data that was not used to choose it.

**Capitulation** means an index closes at least 30% below its running high. An **episode** is a run of such days
(runs less than 126 trading days apart are merged). The entry day is the first day of the episode. Every average
counts each **episode once**, because days inside one crash are not independent.

**Sample.** There are 214 episodes:
- 60 in the US: 5 for the whole market, the rest in sectors;
- 154 in 28 country and broad indexes, going back as far as 1970.

That is about 100 times more than the 2 US market capitulations since 1998.

---

## Test 1 — How do capitulations unfold?

| | US (60) | World (154) |
|---|---|---|
| Further fall after the first −30% close | −15% | −21% |
| Trading days from the first −30% to the bottom | 84 | 163 |
| Return 3 months after the first −30% | +13.6% | +4.3% |
| Return 1 year after the first −30% | **+33%** | **+14%** |
| Episodes up 1 year later | 78% | 66% |

**Learned.**
- Buying the first −30% close works on average, but with a lot more pain first. Prices fall a further 15–21% on
  average, and it takes 4–8 months to reach the bottom.
- Two kinds of capitulation behave very differently. This split uses hindsight (time to the bottom), so it is
  description only:

  | Kind | Further fall after entry (US / world) | 1-year return from entry (US / world) |
  |---|---|---|
  | **Fast crash** (bottom within 3 months) | −10% / −11% | +47% / +33% |
  | **Slow bleed** (bottom later) | −29% / −33% | 0% / −9% |

  Slow bleeds include US energy in 2014–20, healthcare in 2022–25, tech in 2000–02 and Japan in the 1990s.
- This matches System A's market states. Fast crashes are the "capitulation" state, where System A makes +1.5% a
  trade. Slow bleeds are the "grinding bear" state, where it makes 0%.

**Suggestions.**
1. The whole game is to tell a fast crash from a slow bleed before the bottom. Tests 2 and 5 look at signals that
   might do that.
2. In a slow bleed, the best move is to stay out or keep positions small.

---

## Test 2 — Exhaustion signals: do they find the bottom?

Forward index return when a signal is on, against all capitulation days (mean of episode means):

| Signal (on a capitulation day) | 3 months | 1 year | Episodes | First signal vs the bottom (median) |
|---|---|---|---|---|
| All capitulation days (US) | +18.4% | +43.7% | 60 | — |
| Breadth washout: < 10% of stocks above their 50-day average (US) | +19.8% | +48.2% | 52 | 9.5 days **before** |
| Volatility turn: 20-day volatility was > 40 and has fallen 25% from its peak (US) | +11.4% | +46.0% | 32 | 6.5 days before |
| Breadth thrust: from < 10% to > 30% within 10 days (US) | +5.1% | +38.3% | 30 | 45 days before (often a false start) |
| Volatility turn (world) | +5.6% | +31.3% | 88 | 74 days before |

**Learned.**
- No signal finds the exact bottom.
- A **breadth washout**, when almost every stock is below its 50-day average, is the best timing tool in the US.
  It lands about 2 weeks before the bottom and slightly improves forward returns.
- The **volatility turn** in the US lands close to the bottom. Abroad it fires much earlier, because many
  countries' crashes do not reach volatility 40.
- **Breadth thrusts** often come in bear-market rallies, so they are not reliable on their own.
- Signals that wait for prices to rise first ("above the 10-day average", "5% off the low") give up much of the
  rebound. The first 3 months after the low hold a large share of the gain.

**Suggestions.**
1. Use the **breadth washout** as the "capitulation is real" trigger for stocks. It needs stock-level breadth,
   which the Tiingo data provides.
2. Use the volatility turn as a confirmation, not a trigger.

---

## Test 3 — Dip trades during capitulation: how long to hold?

RSI(2) < 15 dips in liquid stocks, entry at the next close, 0.2% round-trip cost (mean of episode means):

| When | 5 days | 10 days (≈ A) | 20 days | 60 days | 120 days |
|---|---|---|---|---|---|
| Market capitulation, stock below its 200-day average | +4.2% | +5.1% | +8.5% | **+18.9%** | **+29.6%** |
| Market capitulation, stock above its 200-day average | +3.8% | +5.3% | +9.6% | +16.2% | +21.1% |
| Sector capitulation, stock below its 200-day average | +3.4% | +5.1% | +8.2% | +16.6% | +23.2% |
| **Normal times** (baseline), below its 200-day average | +0.2% | +0.4% | +0.5% | +2.2% | +3.5% |
| **Normal times** (baseline), above its 200-day average | +0.4% | +0.9% | +1.1% | +2.6% | +4.4% |

Medians are lower (market capitulation: +2.7% at 20 days, +8.3% at 60 days). A minority of very large rebounds
lifts the means.

**Learned.**
- In a capitulation, a dip trade is worth **roughly 8–20 times** a normal-times dip trade at every holding length.
- Returns keep growing for months. **System A's 10-day exit leaves most of the rebound behind.** From 10 days to
  60 days the average goes from +5% to +16–19%.
- In capitulations, stocks **below** their 200-day average do as well or better. System A's rule "close above the
  200-day average" excludes most of the best capitulation trades, because almost everything is below its 200-day
  average at a bottom.
- Sector capitulations, such as banks in 2008 or energy in 2020, work almost as well as market-wide ones, and
  there are many more of them.

**Suggestions (candidate trials).**
1. **A capitulation mode for System A.** When the market or the stock's sector is in capitulation: drop the
   200-day-average rule, and hold 60 days instead of exiting on RSI or 10 days.
2. Use sector capitulations as triggers too. That gives about 7 times more episodes than market-wide ones.

---

## Test 4 — Which stocks rebound most?

Month-ends during market or sector capitulation, liquid stocks ranked by drawdown from their 52-week high. Failures
are included (bankrupt stocks keep their last OTC price):

| Group | 3 months | 1 year (mean) | 1 year (median) | Lost half or more within a year | Died within a year |
|---|---|---|---|---|---|
| Most beaten down (fifth 1; average −56%) | +11.5% | **+46.8%** | +22.5% | 8.3% | 0.4% |
| Fifth 2 | +8.2% | +38.5% | +19.9% | 5.0% | 0.1% |
| Fifth 3 | +8.8% | +31.3% | +18.0% | 3.8% | 0.1% |
| Fifth 4 | +4.4% | +27.0% | +15.3% | 2.9% | 0.0% |
| Least beaten down (fifth 5; average −7%) | +4.3% | +19.2% | +13.2% | 2.6% | 0.1% |
| Most beaten down & bigger (more $ volume) | +10.3% | **+50.2%** | +26.1% | 7.0% | 0.3% |
| Most beaten down & smaller | +13.4% | +45.6% | +19.5% | 9.2% | 0.5% |
| Most beaten down & calmer (lower volatility) | +7.2% | +43.7% | +20.8% | **2.0%** | 0.2% |
| Most beaten down & wilder | +12.1% | +47.6% | +23.0% | 9.0% | 0.4% |

**Learned.**
- **The biggest losers rebound the most.** Returns rise steadily from the least to the most beaten-down fifth:
  +19% → +47% a year. This matches the "momentum crash" literature (Daniel & Moskowitz 2016): after crashes, past
  losers lead.
- Among the biggest losers, the **larger, more traded** ones give the best mean and median. The **calmer** ones
  rarely blow up (2% lose half, against 9% for the wilder ones) at only a small cost in return.
- Outright failures are rare among liquid stocks (0.4%). The real risk is the 8–9% that lose half again.

**Suggestions.**
1. **A capitulation basket.** At a capitulation month-end, buy the most beaten-down fifth of liquid stocks, favour
   larger ones, hold 6–12 months.
2. Add the **fundamentals layer** to cut the "lose half again" tail. Financially weak beaten-down stocks are the
   ones that keep falling. This needs the SEC data (the `SEC_USER_AGENT` secret).

---

## Test 5 — Lump sum, ladder, or wait for a signal?

Index bought from the episode start, judged 1 and 2 years later (uninvested money earns 0):

| Method | US 1 year | US worst drop | World 1 year | World worst drop | Share invested (US / world) |
|---|---|---|---|---|---|
| All in at the first −30% close | **+32.9%** | −25.4% | **+13.9%** | −25.5% | 100% |
| Four equal buys, 21 days apart | +24.6% | −23.1% | +11.7% | −22.6% | 100% |
| Price ladder at −30 / −40 / −50 / −60% | +17.5% | −10.8% | +7.7% | −10.8% | 45–48% |
| **All in at the first exhaustion signal** (volatility turn or breadth thrust) | +27.8% | **−7.4%** | +10.7% | **−2.9%** | 93% / 73% |

**Learned.**
- Buying everything at the first −30% earns the most on average, because some crashes bottom immediately.
- **Waiting for an exhaustion signal keeps about 80–85% of the return with about a third of the worst drop in the
  US, and about a tenth abroad.** In return per unit of pain it is far better: about 3.8 against 1.3 in the US.
- Waiting beats buying at once in only 28% (US) / 38% (world) of episodes. It wins **by avoiding the slow bleeds**,
  not by buying lower.
- The price ladder is too cautious: half the money never gets invested.

**Suggestions.**
1. Size capitulation positions in two steps: a **starter position at the first −30% close** (about a third), and
   the rest when an **exhaustion signal** confirms.
2. Pre-register that as a trial against "all in at once".

---

## Test 6 — Trend-following near bottoms

From the episode start to one year after it ends, holding long when the trend is up and short when it is down:

| Signal | US mean | US median | World mean | World median |
|---|---|---|---|---|
| Buy and hold | **+35.9%** | **+31.6%** | +30.2% | +23.3% |
| 12-month trend (like the fund's trend sleeve, M) | −6.5% | −9.0% | +5.1% | −0.3% |
| 3-month trend | −7.4% | −4.6% | +12.8% | −1.2% |
| 1-month trend | −3.5% | −10.1% | +30.0% | +7.3% |

**Learned.**
- **Trend-following is the wrong tool in capitulations.** It is short or flat at the bottom and turns long late,
  so it misses the rebound and gets whipsawed. This explains the fund's trend sleeve losing 9.1 points in 2009.
- Faster trend signals are less bad, especially abroad.

**Suggestion.** In capitulation, **switch the trend sleeve's short side off**, or hand its weight to the
dip-buying sleeves until the index recovers to −15%. Pre-register as a trial on the whole fund.

---

## Summary — the capitulation system these findings point to

1. **Detect:** the market or a sector closes ≥ 30% below its high.
2. **Starter position:** about a third of the capitulation allocation at once.
3. **Confirm:** a breadth washout (< 10% of stocks above their 50-day average) or a volatility turn → invest the
   rest. Without confirmation (a slow bleed), stay at the starter size.
4. **What to buy:**
   - dip trades in liquid stocks, without the 200-day-average rule, held about 60 days;
   - a basket of the most beaten-down, larger, financially sound stocks, held 6–12 months.
5. **Fund level:** pause the trend sleeve's shorts during capitulation.
6. **Exit:** when the index recovers to −15% from its high, or after 12 months.

**Caveats.**
- Index results are price-only (no dividends).
- Stock results enter at the close and ignore spreads beyond 0.2%.
- Mean returns are lifted by a minority of huge rebounds, so medians are lower.
- The capitulation basket's 1-year horizon means few independent observations per episode.
- Step 2 must judge every rule on data not used to choose it. Proposal: choose on sectors and countries, judge on the
  US market episodes, and keep the most recent episodes (2020, 2022) unseen until the final check.
