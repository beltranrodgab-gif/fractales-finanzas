"""Live-data check: does today's freshly downloaded data give the same engine inputs and stock signals
as the data the backtest was built on?  Run after paper_daily.py (it reuses its stock download):
    python live_check.py
Compares, on the days both cover:
  1. HMM features (6) — and the resulting market state, day by day
  2. awareness z-scores (16 readings)
  3. sleeve weights for the next day (live inputs vs the backtest's)
  4. System A raw signals (before the Hurst filter and sector cap) — same stocks on the same days?
Differences come from Yahoo revising adjusted prices (dividends/splits), late data fixes and delisted stocks.
"""
import glob, numpy as np, pandas as pd
import fund_core as FC, paper_daily as PD

M = FC.load_model(); bt = M["backtest"]
mk = PD.dl(["SPY", "^VIX", "^IRX", "^TNX", "VWEHX", "VFITX"])
DATES = mk["SPY"].dropna().index
FEAT, Z, COMP, lr = PD.engine_inputs(mk, DATES, M)
days = bt["W"].index.intersection(FEAT.index)
days = days[days >= "2024-01-01"]
out = ["# Live-data check", "", f"Overlap: {days[0].date()} → {days[-1].date()} ({len(days)} days)", ""]

# 1. features and state
f_bt, f_lv = bt["feat"].loc[days], FEAT.loc[days]
rows = []
for c in f_bt:
    d = (f_lv[c] - f_bt[c]).abs(); rows.append(dict(feature=c, median_abs_diff=d.median(), max_abs_diff=d.max(),
                                                    corr=f_lv[c].corr(f_bt[c])))
out += ["## 1. HMM features", "", pd.DataFrame(rows).round(4).to_markdown(index=False), ""]
agree, wdiff = [], []
for y in sorted(set(days.year)):
    p = M["hmm"][y]
    pb = FC.hmm_filter(bt["feat"][bt["feat"].index <= f"{y}-12-31"], p)
    pl = FC.hmm_filter(FEAT[FEAT.index <= f"{y}-12-31"], p)
    dy = days[days.year == y]
    agree += list(pb.loc[dy].values.argmax(1) == pl.loc[dy].values.argmax(1))
    for i in range(len(dy) - 1):
        d, nxt = dy[i], dy[i + 1]
        W = FC.kelly_weights(M, pl.loc[d].values, p["trans"], y)
        for s, t in FC.tilts(M, Z.loc[d].to_dict()).items():
            W[s] *= t
        W2, _ = FC.apply_caps(M, W, bt["a_occ"].loc[d], bt["b_exp"].loc[nxt], bt["ai_occ"].loc[d], bt["tom_on"].loc[nxt],
                              bt["fomc_on"].loc[nxt], bt["m_eq"].loc[nxt])
        wdiff.append((W2 - bt["W"].loc[nxt, W2.index]).abs().rename(nxt))
agree = np.mean(agree); WD = pd.DataFrame(wdiff)
out += [f"Most likely state identical on **{agree:.1%}** of days.", ""]

# 2. awareness z
zb, zl = bt["Z"].reindex(days), Z.reindex(days)
zr = [dict(reading=c, median_abs_diff=(zl[c] - zb[c]).abs().median(), corr=zl[c].corr(zb[c])) for c in zb if c in zl]
out += ["## 2. Awareness z-scores", "", pd.DataFrame(zr).round(3).to_markdown(index=False), ""]

# 3. weights
out += ["## 3. Next-day sleeve weights, live inputs vs backtest", "",
        (WD.describe(percentiles=[0.5, 0.95]).T[["mean", "50%", "95%", "max"]]).round(3).to_markdown(), "",
        f"Days with every sleeve within 0.05: {(WD.max(axis=1) < 0.05).mean():.1%}", ""]

# 4. System A raw signals
sig = pd.concat([pd.DataFrame(pd.read_pickle(f)[0], columns=["sys", "ticker", "signal", "rsi", "filled", "entry", "exit",
                                                               "ret", "path"]) for f in sorted(glob.glob("data_cache/fund2_*.pkl"))])
sig = sig[sig.sys == "A full"]
live_pkl = sorted(glob.glob("data_cache/paper_*.pkl"))[-1]
data, _ = pd.read_pickle(live_pkl)
VIX = mk["^VIX"].Close.dropna()
live = []
for t, df in data.items():
    if "." in t:
        continue
    c, v = df.Close, df.Volume
    vix_y = VIX.shift(1).reindex(c.index, method="ffill")
    m = (c > c.rolling(200).mean()) & (c > 5) & ((c * v).rolling(20).mean() > 10e6) & (vix_y > 20) & (PD.rsi(c) < 15)
    live += [(t, d) for d in m[m].index]
live = pd.DataFrame(live, columns=["ticker", "signal"])
sig_days = sorted(set(sig.signal))
first_live = min(df.index[199] for df in data.values() if len(df) > 200)
check_days = [d for d in sig_days if first_live <= d <= DATES[-1]]
# the backtest takes no new signal on a stock while its earlier trade is open (filled trades only)
busy = {}
for r in sig[sig.filled].itertuples():            # resumes scanning on the exit (sale) day
    busy.setdefault(r.ticker, []).append((r.signal, r.exit))
live = live[[not any(s0 < d < s1 for s0, s1 in busy.get(t, [])) for t, d in zip(live.ticker, live.signal)]]
bset = set(map(tuple, sig[sig.signal.isin(check_days)][["ticker", "signal"]].values))
lset = set(map(tuple, live[live.signal.isin(check_days)][["ticker", "signal"]].values))
both = len(bset & lset)
out += ["## 4. System A raw signals (same stock, same day)", "",
        f"Days compared: {len(check_days)} ({check_days[0].date() if check_days else '-'} → {check_days[-1].date() if check_days else '-'})",
        f"Backtest signals {len(bset)} · live {len(lset)} · in both {both} "
        f"→ backtest signals found live: **{both / max(len(bset), 1):.1%}**, live signals in backtest: **{both / max(len(lset), 1):.1%}**", "",
        "Missing live (sample): " + ", ".join(f"{t} {d.date()}" for t, d in sorted(bset - lset)[:10]),
        "", "Extra live (sample): " + ", ".join(f"{t} {d.date()}" for t, d in sorted(lset - bset)[:10]), ""]
open("out/live_check.md", "w").write("\n".join(out))
print("\n".join(out))

# explain the extras: (a) stock has < 300 days of history (the backtest skips it), (b) the backtest's last trade
# in that stock is still open at the data end (its simulator drops unfinished trades and stops scanning the stock)
extra = pd.DataFrame(sorted(lset - bset), columns=["ticker", "signal"])
short = {t for t, df in data.items() if len(df) < 300}
bt_names = set(sig.ticker)
last_sig = sig.groupby("ticker").signal.max()
cat = np.where(extra.ticker.isin(short) | ~extra.ticker.isin(bt_names), "short history (backtest needs 300 days)",
      np.where(extra.signal > extra.ticker.map(last_sig).fillna(pd.Timestamp("1900-01-01")),
               "after the backtest's last (unfinished) trade", "unexplained"))
tab = pd.Series(cat).value_counts()
txt = ["### Extra live signals explained", "", tab.to_frame("signals").to_markdown(), ""]
if (cat == "unexplained").any():
    txt += ["Unexplained: " + ", ".join(f"{t} {d.date()}" for t, d in extra[cat == "unexplained"].values[:15]), ""]
open("out/live_check.md", "a").write("\n".join(txt)); print("\n".join(txt))
