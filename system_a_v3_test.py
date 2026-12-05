# %% [markdown]
# # System A v3 — all loss-reducing fixes, tested on never-seen markets
#
# Everything below was FROZEN on 2026-12-05 BEFORE downloading the unseen data.
#
# v2 (previous rules): stock > 200-day average, RSI(2) < 15, yesterday's US VIX > 20,
#   exit RSI(2) > 65 or 10 days (next open), disaster stop entry − 3×ATR(10).
#
# v3 = v2 + these fixes (parameters set a priori, not tuned):
#  1. Earnings filter (proxy, no paid calendar): "event days" = overnight gap > 2.5×ATR%
#     on volume > 2.5× its 50-day average. Reports repeat ~every 63 trading days, so skip
#     entries 50–72 trading days after the last event (a report is likely during the trade).
#  2. Market dip, not company dip: skip if the stock fell more than 2×ATR% below its own
#     market's 3-day move, if an event day happened in the last 3 days, or if the signal
#     day's volume > 3× its 50-day average (news-driven selling).
#  3. Fast crash alarm: no new entries when yesterday's VIX > VIX3M (panic), or (before
#     VIX3M exists) VIX > 1.3× its 20-day average.
#  4. Cut slow losers: after 3 days, if the close is below entry → sell next open.
#  5. Volatility sizing: reported as risk-weighted EV (each trade weighted to equal risk).
#  6. Crowding cap: max 5 new entries per market per day (3 when VIX > 30), most oversold first.
#  7. Better entry: limit buy at signal close − 0.5×ATR, valid next day only.
#  8. Sell half, let half run: half sold at RSI(2) > 65, other half at 10 days or stop.
#  9/10. Realistic per-market costs (per side, frozen): US 0.05%, Canada 0.10%,
#     Nordics/Belgium/Singapore/Brazil 0.15%, India/S.Africa/Mexico 0.20%, Taiwan 0.25%.
# 11. System C (crash hedge) is a separate system — not part of this test.
#
# Pass marks (frozen): on the unseen markets, v3 EV per trade > v2 EV, v3 EV > 0,
# v3 win rate > 55%, and v3 better than v2 in at least 60% of markets.

# %%
import numpy as np, pandas as pd, yfinance as yf, warnings, io, contextlib
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

NDX = """AAPL MSFT NVDA AMZN GOOGL META AVGO TSLA COST NFLX ASML AMD PEP LIN CSCO
TMUS ADBE INTU QCOM TXN AMGN ISRG CMCSA BKNG HON AMAT PDD ARM PANW ADP VRTX GILD
MU ADI SBUX MELI LRCX KLAC INTC MDLZ CRWD CTAS REGN PYPL SNPS CDNS MAR ABNB ORLY
FTNT CEG MRVL ADSK WDAY DASH ROP CSX NXPI CHTR PCAR AEP CPRT TTD MNST PAYX FANG
ROST KDP FAST ODFL EA BKR VRSK CTSH EXC GEHC XEL CCEP KHC DDOG IDXX LULU TEAM AZN
ZS ON CSGP TTWO DXCM CDW WBD GFS BIIB MDB MCHP APP PLTR AXON SHOP MSTR"""

DESIGN = {"": ("US Nasdaq-100 (design)", 0.0005, NDX)}
UNSEEN = {
    "":    ("US non-Nasdaq S&P 500", 0.0005, """JPM BAC WFC C GS MS BLK SCHW AXP V MA BRK-B UNH JNJ LLY PFE MRK ABBV TMO ABT
            DHR BMY CVS CI ELV HUM MDT SYK BSX ZTS XOM CVX COP EOG SLB OXY PSX MPC VLO KMI WMB HD LOW NKE MCD
            TGT TJX DG DLTR YUM CMG F GM DIS T VZ KO PG CL KMB GIS HSY MO PM WMT CAT DE GE MMM BA LMT RTX NOC
            GD UPS FDX UNP NSC WM RSG ETN EMR ITW PH ROK IBM ORCL CRM ACN NOW UBER SPGI MCO ICE CME AMT PLD
            CCI EQIX SPG O PSA NEE DUK SO D SRE ECL SHW APD DD NUE FCX NEM"""),
    ".TO": ("Canada", 0.0010, "RY TD BNS BMO CM ENB CNQ SU TRP CP CNR BCE T MFC SLF NTR ATD WCN CSU BN FTS EMA POW GIB-A WPM AEM FNV IMO CVE QSR L DOL MG"),
    ".TW": ("Taiwan", 0.0025, "2330 2317 2454 2308 2412 2882 2881 2303 1303 1301 2002 2891 3711 2886 2884 1216 2207 2357 3008 2382"),
    ".NS": ("India", 0.0020, "RELIANCE TCS HDFCBANK INFY ICICIBANK HINDUNILVR ITC SBIN BHARTIARTL KOTAKBANK LT AXISBANK ASIANPAINT MARUTI SUNPHARMA TITAN BAJFINANCE WIPRO ULTRACEMCO NESTLEIND HCLTECH TECHM POWERGRID NTPC ONGC TATASTEEL JSWSTEEL M&M ADANIPORTS"),
    ".ST": ("Sweden", 0.0015, "VOLV-B ERIC-B ATCO-A SEB-A SHB-A SWED-A INVE-B HM-B SAND ASSA-B ESSITY-B ALFA SKF-B TELIA HEXA-B BOL"),
    ".CO": ("Denmark", 0.0015, "NOVO-B MAERSK-B DSV ORSTED CARL-B COLO-B GMAB DANSKE VWS PNDORA"),
    ".OL": ("Norway", 0.0015, "EQNR DNB TEL NHY MOWI ORK YAR AKRBP SALM"),
    ".HE": ("Finland", 0.0015, "NOKIA SAMPO KNEBV UPM FORTUM NESTE STERV"),
    ".BR": ("Belgium", 0.0015, "ABI KBC UCB SOLB AGS"),
    ".SA": ("Brazil", 0.0015, "PETR4 VALE3 ITUB4 BBDC4 ABEV3 BBAS3 B3SA3 WEGE3 SUZB3 GGBR4 RENT3 LREN3 RADL3 EQTL3 ELET3"),
    ".SI": ("Singapore", 0.0015, "D05 O39 U11 Z74 C6L"),
    ".JO": ("South Africa", 0.0020, "NPN FSR SBK NED MTN SOL AGL SHP"),
    ".MX": ("Mexico", 0.0020, "WALMEX FEMSAUBD GFNORTEO CEMEXCPO GMEXICOB BIMBOA"),
}

# %% Data
def dl(tickers, start="1998-01-01"):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        raw = yf.download(tickers, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
    out = {}
    for t in tickers:
        try:
            df = raw[t].dropna()
        except KeyError:
            continue
        df = df[(df.Open > 0) & (df.High >= df.Low)]
        if len(df) > 300:
            out[t] = df[["Open", "High", "Low", "Close", "Volume"]]
    return out

def load(markets):
    data, meta = {}, {}
    for suf, (name, cost, names) in markets.items():
        tick = [n + suf for n in names.split()]
        d = dl(tick)
        for t, df in d.items():
            data[t] = df; meta[t] = (name, cost)
    return data, meta

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    vix = yf.download("^VIX", start="1998-01-01", progress=False, auto_adjust=True)["Close"].squeeze()
    vix3m = yf.download("^VIX3M", start="1998-01-01", progress=False, auto_adjust=True)["Close"].squeeze()

# %% Features (all use information available at the signal-day close)
def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

v_y = vix.shift(1)
alarm_all = (v_y > vix3m.shift(1).reindex(vix.index)) | (v_y > 1.3 * vix.rolling(20).mean().shift(1))

def features(data, meta):
    # each market's own equal-weight 3-day move (proxy for "the market")
    mkt3 = {}
    for name in set(m[0] for m in meta.values()):
        rets = pd.concat({t: data[t].Close.pct_change() for t in data if meta[t][0] == name}, axis=1)
        mkt3[name] = (1 + rets.mean(axis=1)).rolling(3).apply(np.prod, raw=True) - 1
    F = {}
    for t, df in data.items():
        c, o = df.Close, df.Open
        x = pd.DataFrame(index=df.index)
        x["rsi"] = rsi(c)
        x["sma5"] = c.rolling(5).mean()
        x["trend"] = c > c.rolling(200).mean()
        tr = pd.concat([df.High - df.Low, (df.High - c.shift()).abs(), (df.Low - c.shift()).abs()], axis=1).max(axis=1)
        x["atr"] = tr.rolling(10).mean()
        atrp = x.atr / c
        x["atrp"] = atrp
        x["vix"] = v_y.reindex(df.index, method="ffill")
        x["alarm"] = alarm_all.reindex(df.index, method="ffill").fillna(False)
        vol50 = df.Volume.rolling(50).mean().shift(1)
        x["volspike"] = df.Volume > 3 * vol50
        gap = (o / c.shift() - 1).abs()
        event = (gap > 2.5 * atrp.shift(1)) & (df.Volume > 2.5 * vol50)
        pos = np.arange(len(df))
        last_ev = pd.Series(np.where(event, pos, np.nan), index=df.index).ffill()
        since = pos - last_ev
        x["earn_window"] = (since >= 50) & (since <= 72)
        x["recent_event"] = since <= 3
        r3 = c.pct_change(3)
        x["rel_drop"] = (r3 - mkt3[meta[t][0]].reindex(df.index)) < -2 * atrp
        x["market"], x["cost"] = meta[t]
        F[t] = x
    return F

# %% Entry rules
def v2_mask(x):
    return x.trend & (x.rsi < 15) & (x.vix > 20)

FIXES = {
    "1 earnings filter": lambda x: ~x.earn_window,
    "2 market dip only": lambda x: ~(x.rel_drop | x.recent_event | x.volspike),
    "3 fast crash alarm": lambda x: ~x.alarm,
}

def apply_cap(F, masks):
    """6. max 5 new entries per market per day (3 when VIX > 30), most oversold first."""
    rows = []
    for t, m in masks.items():
        x = F[t]; s = x[m.fillna(False)]
        rows.append(pd.DataFrame({"t": t, "d": s.index, "rsi": s.rsi.values, "mkt": s.market.values, "vix": s.vix.values}))
    if not rows:
        return masks
    R = pd.concat(rows).sort_values(["mkt", "d", "rsi"])
    R["rank"] = R.groupby(["mkt", "d"]).cumcount()
    keep = R[R["rank"] < np.where(R.vix > 30, 3, 5)]
    out = {t: pd.Series(False, index=F[t].index) for t in masks}
    for t, g in keep.groupby("t"):
        out[t].loc[g.d.values] = True
    return out

# %% Simulator
def sim(data, F, masks, limit=False, slow=False, half=False, hold=10, stop=3.0):
    rows = []
    for t, df in data.items():
        x = F[t]; o, l, c = df.Open.values, df.Low.values, df.Close.values
        atr, r2 = x.atr.values, x.rsi.values
        cost = x.cost.iloc[0]; m = masks[t].fillna(False).values; d = df.index; n = len(df); i = 0
        while i < n - 2:
            if not m[i] or np.isnan(atr[i]):
                i += 1; continue
            e = i + 1
            if limit:
                lim = c[i] - 0.5 * atr[i]
                if l[e] > lim:            # not filled
                    i += 1; continue
                en = min(o[e], lim)
            else:
                en = o[e]
            st = en - stop * atr[i]
            parts = []                    # (fraction, exit price)
            remaining = 1.0; half_done = False; j = e; last = None
            while j < n and remaining > 0:
                held = j - e + 1
                if l[j] <= st:
                    parts.append((remaining, min(o[j], st) if j > e else st)); remaining = 0; last = j; break
                if j + 1 >= n:
                    break
                bounce = r2[j] > 65
                if half and bounce and not half_done:
                    parts.append((0.5, o[j + 1])); remaining -= 0.5; half_done = True
                elif not half and bounce:
                    parts.append((remaining, o[j + 1])); remaining = 0; last = j + 1; break
                if slow and held >= 3 and c[j] < en and not half_done:
                    parts.append((remaining, o[j + 1])); remaining = 0; last = j + 1; break
                if held >= hold:
                    parts.append((remaining, o[j + 1])); remaining = 0; last = j + 1; break
                j += 1
            if remaining > 0 or last is None:
                break
            ret = sum(f * (p / en - 1) for f, p in parts) - 2 * cost
            rows.append((t, x.market.iloc[0], d[i], ret, x.atrp.iloc[i]))
            i = last
    return pd.DataFrame(rows, columns=["ticker", "market", "date", "ret", "atrp"])

def stats(tr):
    r = tr.ret
    if len(r) == 0:
        return pd.Series(dict(trades=0))
    w, lo = r[r > 0], r[r <= 0]
    wgt = (tr.atrp.median() / tr.atrp).clip(0.5, 2.0)          # 5. equal-risk weighting
    return pd.Series(dict(trades=len(r), win=round((r > 0).mean() * 100, 1), EV=round(r.mean() * 100, 3),
                          EV_riskwt=round((r * wgt).sum() / wgt.sum() * 100, 3),
                          avg_win=round(w.mean() * 100, 2), avg_loss=round(lo.mean() * 100, 2),
                          breakeven_win=round(abs(lo.mean()) / (w.mean() + abs(lo.mean())) * 100, 1)))

def run(data, F, fixes=(), limit=False, slow=False, half=False, cap=False):
    masks = {}
    for t in data:
        m = v2_mask(F[t])
        for f in fixes:
            m = m & FIXES[f](F[t])
        masks[t] = m
    if cap:
        masks = apply_cap(F, masks)
    return sim(data, F, masks, limit=limit, slow=slow, half=half)

V3 = dict(fixes=tuple(FIXES), limit=True, slow=True, half=True, cap=True)

# %% Part 1 — what each fix does on the DESIGN data (US Nasdaq-100, 2010-2018)
dd, dm = load(DESIGN); DF = features(dd, dm)
def per(tr, a, b): return tr[(tr.date >= a) & (tr.date <= b)]
variants = {"v2 (before)": {}}
for f in FIXES: variants["+ " + f] = dict(fixes=(f,))
variants["+ 4 cut slow losers"] = dict(slow=True)
variants["+ 6 crowding cap"] = dict(cap=True)
variants["+ 7 limit entry"] = dict(limit=True)
variants["+ 8 sell half, let half run"] = dict(half=True)
variants["v3 = ALL fixes"] = V3
print("=== Part 1: each fix alone on DESIGN data (US Nasdaq-100, 2010-2018) ===")
print(pd.DataFrame({k: stats(per(run(dd, DF, **kw), "2010-01-01", "2018-12-31")) for k, kw in variants.items()}).T)

# %% Part 2 — UNSEEN markets, 2000-now: v2 vs v3
ud, um = load(UNSEEN); UF = features(ud, um)
print(f"\nUnseen data: {len(ud)} stocks in {len(set(m[0] for m in um.values()))} markets")
T2 = per(run(ud, UF), "2000-01-01", "2100-01-01")
T3 = per(run(ud, UF, **V3), "2000-01-01", "2100-01-01")
print("\n=== Part 2: UNSEEN markets, 2000-now ===")
print(pd.DataFrame({"v2 (before)": stats(T2), "v3 (all fixes)": stats(T3)}))

by = pd.DataFrame({"v2_win": T2.groupby("market").ret.apply(lambda r: (r > 0).mean() * 100),
                   "v2_EV": T2.groupby("market").ret.mean() * 100,
                   "v3_win": T3.groupby("market").ret.apply(lambda r: (r > 0).mean() * 100),
                   "v3_EV": T3.groupby("market").ret.mean() * 100,
                   "v3_trades": T3.groupby("market").size()}).round(2)
by["v3_better"] = by.v3_EV > by.v2_EV
print("\nBy market:"); print(by.sort_values("v3_EV", ascending=False))

CR = [("2000-02 dot-com", "2000-03-01", "2002-12-31"), ("2007-09 financial crisis", "2007-07-01", "2009-03-31"),
      ("2011 euro crisis", "2011-07-01", "2011-12-31"), ("2015-16 China/oil", "2015-06-01", "2016-02-29"),
      ("2020 covid", "2020-02-15", "2020-04-30"), ("2022 rate shock", "2022-01-01", "2022-10-31")]
f = lambda s: f"{(s > 0).mean():.0%} / {s.mean()*100:+.2f}% (n={len(s)})" if len(s) else "no trades"
print("\nCrash periods (win / EV per trade):")
print(pd.DataFrame({lab: {"v2": f(per(T2, a, b).ret), "v3": f(per(T3, a, b).ret)} for lab, a, b in CR}).T)

yr = pd.DataFrame({"v2_EV": T2.groupby(T2.date.dt.year).ret.mean() * 100,
                   "v3_EV": T3.groupby(T3.date.dt.year).ret.mean() * 100,
                   "v3_win": T3.groupby(T3.date.dt.year).ret.apply(lambda r: (r > 0).mean() * 100),
                   "v3_n": T3.groupby(T3.date.dt.year).size()}).round(2)
print("\nBy year:"); print(yr.T)

# %% Verdict (frozen pass marks)
checks = {"v3 EV > v2 EV": T3.ret.mean() > T2.ret.mean(),
          "v3 EV > 0": T3.ret.mean() > 0,
          "v3 win rate > 55%": (T3.ret > 0).mean() > 0.55,
          "v3 better in >= 60% of markets": by.v3_better.mean() >= 0.6}
print("\n=== VERDICT (unseen markets) ===")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")

# %% [markdown]
# ## Part 3 — added AFTER seeing Parts 1–2 (second look at unseen data, logged as a trial)
# "All fixes at once" cut trades 4× and the win rate to 45%. Keep only the fixes that raised
# EV on the DESIGN data in Part 1: 7 limit entry (+0.56% EV) and 8 sell half (+0.13% EV).
# Also report total profit = trades × EV, the number that actually pays.

# %%
def total(tr): return round(tr.ret.sum(), 1)
V3S = dict(limit=True, half=True)
D2 = per(run(dd, DF), "2010-01-01", "2018-12-31")
D7 = per(run(dd, DF, limit=True), "2010-01-01", "2018-12-31")
D3s = per(run(dd, DF, **V3S), "2010-01-01", "2018-12-31")
T7 = per(run(ud, UF, limit=True), "2000-01-01", "2100-01-01")
T3s = per(run(ud, UF, **V3S), "2000-01-01", "2100-01-01")
tab = pd.DataFrame({"design v2": stats(D2), "design limit only": stats(D7), "design v3-select": stats(D3s),
                    "UNSEEN v2": stats(T2), "UNSEEN v3-all": stats(T3), "UNSEEN limit only": stats(T7),
                    "UNSEEN v3-select": stats(T3s)})
tab.loc["total_profit_%"] = [total(x) for x in (D2, D7, D3s, T2, T3, T7, T3s)]
print("\n=== Part 3: selected fixes (limit entry + sell half) ==="); print(tab)
bm = pd.DataFrame({"v2_EV": T2.groupby("market").ret.mean() * 100,
                   "limit_EV": T7.groupby("market").ret.mean() * 100,
                   "limit_win": T7.groupby("market").ret.apply(lambda r: (r > 0).mean() * 100),
                   "v2_total": T2.groupby("market").ret.sum(), "limit_total": T7.groupby("market").ret.sum()}).round(2)
print("\nLimit entry by market:"); print(bm.sort_values("limit_EV", ascending=False))
print(f"limit entry better EV in {(bm.limit_EV > bm.v2_EV).mean():.0%} of markets")
print("\nCrash periods, limit entry:")
print(pd.DataFrame({lab: {"v2": f(per(T2, a, b).ret), "limit": f(per(T7, a, b).ret)} for lab, a, b in CR}).T)
