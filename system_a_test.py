# %% [markdown]
# # System A — free real-data edge test (Round 1)
#
# Frozen rules (decided BEFORE looking at results — do not tune on the final period):
# * Universe: current Nasdaq-100 members (free yfinance data). Caveat: today's
#   members only, so stocks that dropped out or went bust are missing
#   (survivorship bias → results look somewhat better than reality).
# * Filter: close > 200-day average, price > $5, 20-day avg dollar volume > $5M.
# * Entry: RSI(2) < 10 at the close → buy at the NEXT day's open.
# * Exit: first close above the 5-day average → sell next open;
#   or after 5 days → sell next open; or disaster stop at entry − 3×ATR(10).
# * Costs: 0.10% per side (commission + slippage), 0.20% round trip.
# * Portfolio: max 10 positions, 10% of equity each, most oversold first.
#
# Periods: design 2010–2018 · check 2019–2021 · final exam 2022–today.
#
# Run in Colab: `!pip install yfinance` then Run all.

# %%
import numpy as np, pandas as pd, yfinance as yf, warnings
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)

CFG = dict(start="2009-01-01", end=None, rsi_n=2, rsi_max=10, sma_exit=5,
           max_hold=5, stop_atr=3.0, cost_side=0.001, slots=10,
           min_price=5.0, min_dollar_vol=5e6, seed=7)
PERIODS = {"design 2010-18": ("2010-01-01", "2018-12-31"),
           "check 2019-21": ("2019-01-01", "2021-12-31"),
           "FINAL 2022-now": ("2022-01-01", "2100-01-01")}
OOS = ("2019-01-01", "2100-01-01")

NDX = """AAPL MSFT NVDA AMZN GOOGL META AVGO TSLA COST NFLX ASML AMD PEP LIN CSCO
TMUS ADBE INTU QCOM TXN AMGN ISRG CMCSA BKNG HON AMAT PDD ARM PANW ADP VRTX GILD
MU ADI SBUX MELI LRCX KLAC INTC MDLZ CRWD CTAS REGN PYPL SNPS CDNS MAR ABNB ORLY
FTNT CEG MRVL ADSK WDAY DASH ROP CSX NXPI CHTR PCAR AEP CPRT TTD MNST PAYX FANG
ROST KDP FAST ODFL EA BKR VRSK CTSH EXC GEHC XEL CCEP KHC DDOG IDXX LULU TEAM AZN
ZS ON CSGP TTWO DXCM CDW WBD GFS BIIB MDB MCHP APP PLTR AXON SHOP MSTR""".split()

# %% Data
def download(tickers, start, end):
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="ticker", threads=True)
    out = {}
    for t in tickers:
        try:
            df = raw[t].dropna()
        except KeyError:
            continue
        if len(df) > 300:
            out[t] = df[["Open", "High", "Low", "Close", "Volume"]]
    return out

data = download(NDX + ["QQQ"], CFG["start"], CFG["end"])
qqq = data.pop("QQQ")
print(f"{len(data)} stocks downloaded | {qqq.index[0].date()} → {qqq.index[-1].date()}")

# %% Indicators
def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def prep(df, cfg):
    c = df.Close
    x = pd.DataFrame(index=df.index)
    x["rsi"] = rsi(c, cfg["rsi_n"])
    x["sma200"] = c.rolling(200).mean()
    x["sma_exit"] = c.rolling(cfg["sma_exit"]).mean()
    tr = pd.concat([df.High - df.Low, (df.High - c.shift()).abs(),
                    (df.Low - c.shift()).abs()], axis=1).max(axis=1)
    x["atr"] = tr.rolling(10).mean()
    x["dvol"] = (c * df.Volume).rolling(20).mean()
    x["ok"] = (c > x.sma200) & (c > cfg["min_price"]) & (x.dvol > cfg["min_dollar_vol"])
    return x

# %% Signal-level trades (every signal, one trade at a time per stock)
def trades_for(t, df, x, cfg, entry_mask=None):
    o, h, l, c = (df[k].values for k in ["Open", "High", "Low", "Close"])
    sma_e, atr = x.sma_exit.values, x.atr.values
    if entry_mask is None:
        entry_mask = (x.ok & (x.rsi < cfg["rsi_max"])).values
    idx, n, out, i = df.index, len(df), [], 0
    rs = x.rsi.values
    while i < n - 2:
        if not entry_mask[i] or np.isnan(atr[i]):
            i += 1; continue
        e = i + 1; entry = o[e]; stop = entry - cfg["stop_atr"] * atr[i]
        exit_px, j, reason = None, e, None
        while j < n:
            if l[j] <= stop:
                exit_px, reason = (min(o[j], stop) if j > e else stop), "stop"; break
            held = j - e + 1
            if (c[j] > sma_e[j] or held >= cfg["max_hold"]) and j + 1 < n:
                exit_px, reason = o[j + 1], ("target" if c[j] > sma_e[j] else "time"); j += 1; break
            j += 1
        if exit_px is None:
            break
        ret = exit_px / entry - 1 - 2 * cfg["cost_side"]
        out.append((t, idx[i], idx[e], idx[j], entry, exit_px, ret, reason, rs[i], e, j))
        i = j  # next trade only after exit
    return out

COLS = ["ticker", "signal", "entry_date", "exit_date", "entry", "exit", "ret",
        "reason", "rsi", "ei", "xi"]

def all_trades(cfg, masks=None):
    rows = []
    for t, df in data.items():
        x = PREP[t]
        rows += trades_for(t, df, x, cfg, None if masks is None else masks[t])
    return pd.DataFrame(rows, columns=COLS)

PREP = {t: prep(df, CFG) for t, df in data.items()}
T = all_trades(CFG)
print(f"{len(T):,} signal-level trades")

# %% Trade stats
def stats(tr):
    if len(tr) == 0:
        return dict(trades=0)
    w, ls = tr.ret[tr.ret > 0], tr.ret[tr.ret <= 0]
    return dict(trades=len(tr), winrate=round((tr.ret > 0).mean(), 3),
                avg_win=round(w.mean() * 100, 2), avg_loss=round(ls.mean() * 100, 2),
                loss_to_win=round(abs(ls.mean()) / w.mean(), 2) if len(w) and len(ls) else np.nan,
                EV_pct=round(tr.ret.mean() * 100, 3))

def in_period(tr, a, b):
    return tr[(tr.entry_date >= a) & (tr.entry_date <= b)]

print("\n=== 1. Signal-level results by period (after 0.2% round-trip cost) ===")
print(pd.DataFrame({k: stats(in_period(T, *v)) for k, v in PERIODS.items()}))

# %% Portfolio simulation (10 slots, most oversold first)
def portfolio(tr, cfg):
    dates = qqq.index
    tr = tr.sort_values(["entry_date", "rsi"])
    daily = pd.Series(0.0, index=dates)
    taken, busy_until = [], []
    for d, grp in tr.groupby("entry_date"):
        busy_until = [x for x in busy_until if x > d]
        for _, r in grp.iterrows():
            if len(busy_until) >= cfg["slots"]:
                break
            taken.append(r); busy_until.append(r.exit_date)
    w = 1.0 / cfg["slots"]
    for r in taken:
        df = data[r.ticker]
        seg = df.Close.iloc[r.ei:r.xi]                    # closes while held (may be empty)
        prev = r.entry
        for d_, c_ in seg.items():
            daily.loc[d_] += w * (c_ / prev - 1)
            prev = c_
        daily.loc[df.index[r.xi]] += w * ((r.exit / prev - 1) - 2 * cfg["cost_side"])
    return daily, pd.DataFrame(taken)

def perf(daily, a, b):
    d = daily[(daily.index >= a) & (daily.index <= b)]
    eq = (1 + d).cumprod()
    yrs = len(d) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    sharpe = d.mean() / d.std() * np.sqrt(252) if d.std() > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    yearly = (1 + d).groupby(d.index.year).prod() - 1
    return dict(CAGR=round(cagr * 100, 1), Sharpe=round(sharpe, 2),
                MaxDD=round(mdd * 100, 1), worst_year=round(yearly.min() * 100, 1),
                pct_years_up=round((yearly > 0).mean() * 100))

daily, P = portfolio(T, CFG)
qret = qqq.Close.pct_change().fillna(0)
print("\n=== 2. Portfolio (10 slots) vs buy-and-hold QQQ ===")
rows = {}
for k, (a, b) in PERIODS.items():
    rows[f"System A {k}"] = perf(daily, a, b)
    rows[f"QQQ      {k}"] = perf(qret, a, b)
print(pd.DataFrame(rows).T)
print(f"portfolio trades taken: {len(P):,}  |  win rate {(P.ret > 0).mean():.3f}")

yr = (1 + daily).groupby(daily.index.year).prod() - 1
yq = (1 + qret).groupby(qret.index.year).prod() - 1
print("\nYear by year (%):")
print(pd.DataFrame({"System A": (yr * 100).round(1), "QQQ": (yq * 100).round(1)}).loc[2010:])

# %% Test 3: nearby settings (2019–now only)
print("\n=== 3. Nearby settings, 2019-now: EV % per trade | win rate ===")
grid = {}
for rmax in [5, 10, 15]:
    for hold in [3, 5, 7]:
        cfg = {**CFG, "rsi_max": rmax, "max_hold": hold}
        g = in_period(all_trades(cfg), *OOS)
        s = stats(g)
        grid[(rmax, hold)] = f"{s['EV_pct']:+.3f} | {s['winrate']:.2f} (n={s['trades']})"
G = pd.Series(grid).unstack()
G.index.name, G.columns.name = "RSI<", "max hold"
print(G)

# %% Test 4: random entries with same exits (2019–now)
print("\n=== 4. Random entries vs System A, 2019-now ===")
rng = np.random.default_rng(CFG["seed"])
real = in_period(T, *OOS)
p_sig = len(T) / sum(PREP[t].ok.sum() for t in data)    # signal rate among eligible days
rand_ev, rand_wr = [], []
for s in range(50):
    masks = {t: (PREP[t].ok.values & (rng.random(len(data[t])) < p_sig)) for t in data}
    r = in_period(all_trades(CFG, masks), *OOS)
    rand_ev.append(r.ret.mean()); rand_wr.append((r.ret > 0).mean())
rand_ev, rand_wr = np.array(rand_ev), np.array(rand_wr)
print(f"System A : EV {real.ret.mean()*100:+.3f}%  win {(real.ret>0).mean():.3f}")
print(f"Random   : EV {rand_ev.mean()*100:+.3f}% (best of 50: {rand_ev.max()*100:+.3f}%)  "
      f"win {rand_wr.mean():.3f}")
print(f"Share of random runs beating System A EV: {(rand_ev >= real.ret.mean()).mean():.2f}")

# %% Test 5: month-block bootstrap (2019–now)
print("\n=== 5. Month bootstrap, 2019-now ===")
m = real.groupby(real.exit_date.dt.to_period("M")).ret.agg(["sum", "count"])
B = 5000
idx = rng.integers(0, len(m), (B, len(m)))
boot = m["sum"].values[idx].sum(1) / m["count"].values[idx].sum(1)
print(f"months={len(m)}  EV={real.ret.mean()*100:+.3f}%  "
      f"95% CI [{np.percentile(boot,2.5)*100:+.3f}%, {np.percentile(boot,97.5)*100:+.3f}%]  "
      f"P(EV>0)={(boot > 0).mean():.3f}")

# %% Verdict (pass marks frozen in advance)
fin = in_period(T, *PERIODS["FINAL 2022-now"])
chk = in_period(T, *PERIODS["check 2019-21"])
grid_pos = np.mean([float(v.split("|")[0]) > 0 for v in grid.values()])
pf = perf(daily, *OOS)
checks = {
    "EV > 0 in check 2019-21": chk.ret.mean() > 0,
    "EV > 0 in FINAL 2022-now": fin.ret.mean() > 0,
    "Win rate > 55% (2019-now)": (real.ret > 0).mean() > 0.55,
    "Avg loss / avg win < 1.5": stats(real)["loss_to_win"] < 1.5,
    ">= 7 of 9 nearby settings profitable": grid_pos >= 7 / 9,
    "Beats >= 95% of random entries": (rand_ev < real.ret.mean()).mean() >= 0.95,
    "Bootstrap P(EV>0) > 95%": (boot > 0).mean() > 0.95,
    "Portfolio MaxDD better than -15% (2019-now)": pf["MaxDD"] > -15,
}
print("\n=== VERDICT ===")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print(f"\n{sum(checks.values())}/{len(checks)} passed → "
      + ("edge looks real: go to Round 2 (survivorship-free data)" if all(checks.values())
         else "not proven yet: read the failures before changing anything"))
