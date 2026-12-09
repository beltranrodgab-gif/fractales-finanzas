"""TRIALS.md rows 87–91: does the Fundamental Intelligence Layer improve System A? (rules fixed before results)

Stages (each caches its output in data_cache/fil/; run in order, normally by .github/workflows/research_fundamentals.yml):
  python -m fundamentals.experiment sec        SEC bulk files → point-in-time annual facts, events, companies
  python -m fundamentals.experiment signals    Tiingo OHLC per ticker → the FROZEN A trade list (filled and unfilled,
                                               with daily paths) + the existing quant clues + delisting outcomes
  python -m fundamentals.experiment fund       ticker → SEC company mapping, fundamental snapshot at every signal
  python -m fundamentals.experiment analyze    rows 87–91 → out/fil_*.csv (results only, no prices)
  add --fake-market --limit N to smoke-test the price stages without Yahoo (synthetic VIX; never for results)
"""
import os, sys, time, json, re, argparse
import numpy as np, pandas as pd, requests
from . import scoring as SC, integration as IG

D = "data_cache/fil"; os.makedirs(D, exist_ok=True); os.makedirs("out", exist_ok=True)
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)

CLUES_Q = ["rsi", "hurst", "vol_d", "ret5", "ret21", "ret252", "ldv", "ou", "frac", "kappa", "vix", "age", "spy_d200"]
CLUES_F = ["frs", "score_health", "score_distress", "score_business", "score_management", "score_industry",
           "confidence", "altman_z_c", "exceptional", "financial", "mapped"]
SEVERE = -0.15
JUDGE = ("2013-01-01", "2100-01-01"); FIRST_TEST_YEAR = 2013; FIRST_TRAIN = "2010-01-01"
MIN_TRAIN = int(os.environ.get("FIL_SMOKE_MIN_TRAIN", 2000))   # smoke tests only; 2000 for every result


# ------------------------------------------------------------------------------------------------ market + simulator
def market(fake=False):
    """The frozen engine's own market data and trade simulator (fund_engine.py prefix, as fund_v22_fair.py)."""
    if fake:
        src = open("fund_engine.py").read()
        ns = {"np": np, "pd": pd, "FILL_PEN": 0.001, "C_DV": 50e6, "C_BORROW": 0.05, "A_VARIANTS": False}
        exec(src[src.index("def rsi("):src.index("def load_all(")], ns)
        dates = pd.bdate_range("1998-01-01", pd.Timestamp.today().normalize())
        rng = np.random.default_rng(0)
        vix = pd.Series(np.exp(np.log(19) + np.cumsum(rng.normal(0, 0.05, len(dates))) * 0.3), index=dates).clip(9, 80)
        ns.update(VIX_Y=vix.shift(1), VIX=vix, SPY=pd.Series(100 * np.exp(np.cumsum(rng.normal(3e-4, 0.01, len(dates)))), index=dates),
                  DATES=dates, RF=pd.Series(0.0, index=dates))
        return ns
    ns = {}
    exec(open("fund_engine.py").read().split("def load_stock_cache")[0], ns)
    return ns


# ------------------------------------------------------------------------------------------------ prices (Tiingo)
FETCH_FAILED = []          # tickers that could not be fetched (not "no data"): a run with many is not a valid result


def rate_limited(r):
    """Tiingo's hourly / daily request allowance: HTTP 429, or a JSON 'detail' about the allocation."""
    if r.status_code == 429:
        return True
    try:
        js = r.json()
    except ValueError:
        return False
    return isinstance(js, dict) and any(w in str(js.get("detail", "")).lower() for w in ("allocation", "rate limit", "too many"))


def tiingo(t, start="1998-01-01"):
    """Daily prices; None only when Tiingo has no data. Waits out request limits (up to ~3 hours) instead of skipping."""
    h = {"Content-Type": "application/json"}
    if os.environ.get("TIINGO_API_KEY"):
        h["Authorization"] = f"Token {os.environ['TIINGO_API_KEY']}"
    errors = 0
    for _ in range(40):
        try:
            r = requests.get(f"https://api.tiingo.com/tiingo/daily/{t.lower()}/prices", params={"startDate": start}, headers=h, timeout=60)
            if rate_limited(r):
                time.sleep(300); continue
            if r.status_code == 200:
                js = r.json()
                if not js:
                    return None
                df = pd.DataFrame(js); df.index = pd.to_datetime(df.date).dt.tz_localize(None).dt.normalize()
                return df
            if r.status_code in (404, 400):
                return None
        except (requests.RequestException, ValueError):
            pass
        errors += 1
        if errors >= 6:
            break
        time.sleep(5 * errors)
    FETCH_FAILED.append(t)
    return None


def clean_bars(df):
    """Row 83's price rules on daily bars: drop impossible prices, spike-and-revert days (twice), remaining jumps ×10."""
    d = df.rename(columns=dict(adjOpen="Open", adjHigh="High", adjLow="Low", adjClose="Close", adjVolume="Volume"))
    raw = df["close"].astype(float)
    d = d[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    bad = (raw <= 0.01) | (raw > 10_000) | (d.Close <= 0) | (d.Open <= 0) | (d.High < d.Low)
    L = np.log(d.Close.where(~bad)); ln3, ln10 = np.log(3), np.log(10)
    for _ in range(2):
        r = L.diff(); nx = r.shift(-1)
        sp = ((r > ln3) & (nx < -ln3)) | ((r < -ln3) & (nx > ln3)); bad |= sp; L = L.where(~sp)
    bad |= L.diff().abs() > ln10
    keep = ~bad
    return d[keep].dropna(), raw[keep]


def per_stock(t, df, raw, ns, data_end):
    """Frozen A signals (filled + unfilled, with paths) + quant clues at each signal + delisting outcome."""
    import prob_model as PM
    rows, _, _ = ns["stock_pass"](t, df)
    rows = [r for r in rows if r[0] == "A full"]
    c = df.Close; lp = np.log(c); lr = lp.diff()
    hurst = (0.5 * np.log(lp.diff(10).rolling(100).var() / (10 * lr.rolling(100).var())) / np.log(10) + 0.5).clip(0, 1)
    vol_d = c.pct_change().rolling(20).std(); ldv = np.log((c * df.Volume).rolling(20).mean() + 1)
    out = []
    pos = {d: i for i, d in enumerate(c.index)}
    for r in rows:
        i = pos.get(pd.Timestamp(r[2]))
        if i is None:
            continue
        ou, frac, kap = PM.snapback(lp.values[:i + 1], hurst.iloc[i])
        out.append(dict(sys=r[0], ticker=t, signal=pd.Timestamp(r[2]), rsi=r[3], filled=bool(r[4]), entry=r[5], exit=r[6],
                        ret=r[7], path=r[8], hurst=hurst.iloc[i], vol_d=vol_d.iloc[i], ldv=ldv.iloc[i],
                        ret5=c.iloc[i] / c.iloc[i - 5] - 1 if i >= 5 else np.nan, ret21=c.iloc[i] / c.iloc[i - 21] - 1 if i >= 21 else np.nan,
                        ret252=c.iloc[i] / c.iloc[i - 252] - 1 if i >= 252 else np.nan, ou=ou, frac=frac, kappa=kap,
                        dv20=float((raw.iloc[max(0, i - 19):i + 1] * df.Volume.iloc[max(0, i - 19):i + 1]).mean())))
    last = c.index[-1]
    gone = last < data_end - pd.Timedelta(days=14)
    p60 = c.iloc[-61] if len(c) > 61 else np.nan
    fail = bool(gone and ((raw.iloc[-1] < 3) or (np.isfinite(p60) and c.iloc[-1] / p60 - 1 < -0.5)))
    info = dict(ticker=t, first=c.index[0], last=last, delisted=bool(gone), failure=fail, fail_date=last if fail else pd.NaT)
    return out, info


def stage_signals(fake=False, limit=None):
    ns = market(fake)
    tr = pd.read_csv("out/v22_fair_A_trades_tiingo.csv")
    tickers = sorted(tr.ticker.dropna().unique())[: limit or None]
    data_end = pd.Timestamp(ns["DATES"][-1])
    sig, info, miss = [], [], 0
    for k, t in enumerate(tickers):
        df = tiingo(t)
        if df is None or len(df) <= 300:
            miss += 1; continue
        bars, raw = clean_bars(df)
        if len(bars) <= 300:
            miss += 1; continue
        s, i = per_stock(t, bars, raw, ns, data_end)
        sig += s; info.append(i)
        if k % 250 == 0:
            log(f"signals: {k:,}/{len(tickers):,} tickers, {len(sig):,} A signals, {miss} without data")
    if len(FETCH_FAILED) > 0.01 * len(tickers):
        raise SystemExit(f"{len(FETCH_FAILED)} tickers could not be fetched (network / limits) — not a valid result")
    S = pd.DataFrame(sig); I = pd.DataFrame(info)
    vix_y = ns["VIX_Y"]; spy = ns["SPY"]
    hi = (vix_y > 20).astype(int); age = hi.groupby((hi == 0).cumsum()).cumsum()
    d200 = spy / spy.rolling(200).mean() - 1
    S["vix"] = vix_y.reindex(S.signal).values; S["age"] = age.reindex(S.signal).values; S["spy_d200"] = d200.reindex(S.signal).values
    pd.to_pickle(dict(S=S, I=I, RF=ns["RF"], dates=ns["DATES"], fake=fake), f"{D}/signals.pkl")
    log(f"signals saved: {len(S):,} A signals ({S.filled.mean():.1%} filled) on {S.ticker.nunique():,} tickers; {miss} tickers without data")


# ------------------------------------------------------------------------------------------------ SEC + mapping
def stage_sec():
    from . import sec_bulk as SB
    SB.build_annual(SB.download("companyfacts"), out=f"{D}/sec_annual.pkl")
    SB.build_submissions(SB.download("submissions"), out_events=f"{D}/sec_events.pkl", out_comp=f"{D}/sec_companies.pkl")


SUFFIX = re.compile(r"\b(the|inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|lp|llc|sa|nv|ag|class [a-z]|new|del|de)\b")
def norm(name):
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower().replace("&", " and "))
    return re.sub(r"\s+", " ", SUFFIX.sub(" ", s)).strip()


def tiingo_names(tickers):
    h = {"Content-Type": "application/json"}
    if os.environ.get("TIINGO_API_KEY"):
        h["Authorization"] = f"Token {os.environ['TIINGO_API_KEY']}"
    out = {}
    for i in range(0, len(tickers), 100):
        part = tickers[i:i + 100]
        try:
            r = requests.get("https://api.tiingo.com/tiingo/fundamentals/meta", params={"tickers": ",".join(t.lower() for t in part)}, headers=h, timeout=60)
            for m in r.json() if r.status_code == 200 else []:
                if m.get("name"):
                    out[m["ticker"].upper()] = m["name"]
        except (requests.RequestException, ValueError):
            continue
    return out


def map_tickers(I, comp, names):
    """ticker → (cik, method, confidence). 1) SEC current ticker whose filing span overlaps the stock's price span;
    2) unique normalized-name match (current or former SEC name) with overlapping spans. Otherwise unmapped (neutral)."""
    comp = comp.copy()
    by_t = {}
    for r in comp.itertuples():
        for t in r.tickers:
            by_t.setdefault(str(t).upper(), []).append(r)
    by_n = {}
    for r in comp.itertuples():
        for n in [r.name] + [f[0] for f in (r.former or [])]:
            by_n.setdefault(norm(n), set()).add(r.cik)
    span = comp.set_index("cik")[["first_filing", "last_filing"]]
    ov = lambda cik, a, b: cik in span.index and pd.notna(span.loc[cik, "first_filing"]) and span.loc[cik, "first_filing"] <= b and span.loc[cik, "last_filing"] >= a
    res = {}
    for x in I.itertuples():
        t = x.ticker.upper(); got = None
        cands = [r.cik for r in by_t.get(t, []) if ov(r.cik, x.first, x.last)]
        if len(cands) == 1:
            got = (cands[0], "ticker", 1.0)
        elif t in names:
            cs = [c for c in by_n.get(norm(names[t]), set()) if ov(c, x.first, x.last)]
            if len(cs) == 1:
                got = (cs[0], "name", 0.8)
        res[t] = got
    return res


def stage_fund():
    P = pd.read_pickle(f"{D}/signals.pkl"); S, I = P["S"], P["I"]
    A = pd.read_pickle(f"{D}/sec_annual.pkl"); E = pd.read_pickle(f"{D}/sec_events.pkl"); C = pd.read_pickle(f"{D}/sec_companies.pkl")
    names = tiingo_names(sorted(I.ticker.unique()))
    M = map_tickers(I, C, names)
    I["cik"] = I.ticker.map(lambda t: M.get(t.upper(), (np.nan,))[0] if M.get(t.upper()) else np.nan)
    I["map_method"] = I.ticker.map(lambda t: M[t.upper()][1] if M.get(t.upper()) else "unmapped")
    log(f"mapping: {I.cik.notna().mean():.1%} of tickers mapped ({(I.map_method == 'ticker').sum()} by ticker, {(I.map_method == 'name').sum()} by name); "
        f"delisted tickers mapped {I[I.delisted].cik.notna().mean():.1%}, survivors {I[~I.delisted].cik.notna().mean():.1%}")
    sic = C.set_index("cik").sic
    Ag = {cik: g for cik, g in A[A.cik.isin(I.cik.dropna().astype(int))].groupby("cik")}
    Eg = {cik: g for cik, g in E[E.cik.isin(I.cik.dropna().astype(int))].groupby("cik")}
    cik_of = I.set_index("ticker").cik
    feats = []
    for k, r in enumerate(S.itertuples()):
        cik = cik_of.get(r.ticker, np.nan)
        if not np.isfinite(cik):
            feats.append(dict(mapped=0.0)); continue
        cik = int(cik); g = Ag.get(cik); day = r.signal
        f = snapshot_at(g, Eg.get(cik), sic.get(cik, np.nan), day)
        f["mapped"] = 1.0; f["financial"] = float(SC.is_financial(sic.get(cik, np.nan)))
        feats.append(f)
        if k % 20000 == 0:
            log(f"snapshots: {k:,}/{len(S):,}")
    F = pd.DataFrame(feats, index=S.index)
    F["altman_z_c"] = F.get("altman_z", pd.Series(np.nan, index=F.index)).clip(-5, 10)
    pd.to_pickle(dict(F=F, I=I), f"{D}/fund.pkl")
    log(f"fundamental snapshots saved; exceptional flags on {F.exceptional.fillna(False).astype(bool).mean():.2%} of signals")


def snapshot_at(g, ev, sic, day):
    """Fundamental snapshot for one company on `day` from facts published strictly before day."""
    if g is None or not len(g):
        exc, gov = SC.event_flags(ev, day)
        return dict(frs=np.nan, band="unknown", confidence=0.0, exceptional=bool(exc), exceptional_reasons="; ".join(exc))
    k = g[g.published < day]
    if not len(k):
        exc, _ = SC.event_flags(ev, day)
        return dict(frs=np.nan, band="unknown", confidence=0.0, exceptional=bool(exc), exceptional_reasons="; ".join(exc))
    ends = sorted(k.period_end.unique())
    fy = ends[-1]
    val = lambda e: dict(zip(k[k.period_end == e].metric, k[k.period_end == e].value))
    prev_e = [e for e in ends if 300 <= (fy - e).days <= 430]
    cur, prev = val(fy), (val(prev_e[-1]) if prev_e else {})
    hist_e = [e for e in ends if (fy - e).days <= 5 * 380]
    hist = [val(e).get("revenue", np.nan) for e in hist_e]
    s = SC.snapshot_scores(cur, prev, hist, sic, fy, day, ev)
    # trend: score now minus the score from the previous fiscal year's report
    if prev_e:
        pp = [e for e in ends if 300 <= (prev_e[-1] - e).days <= 430]
        s0 = SC.snapshot_scores(prev, val(pp[-1]) if pp else {}, [h for e, h in zip(hist_e, hist) if e <= prev_e[-1]], sic, prev_e[-1], day - (fy - prev_e[-1]), None)
        s["trend"] = s["frs"] - s0["frs"] if np.isfinite(s["frs"]) and np.isfinite(s0["frs"]) else np.nan
    s.pop("checks", None)
    return s


# ------------------------------------------------------------------------------------------------ analysis
def wf_logit(X, y, years, test_years, C=1.0):
    """Walk-forward logistic regression: refit each January on all earlier rows; standardized inputs, missing →
    training median (+ the 'mapped' / 'confidence' columns already say when data is missing)."""
    from sklearn.linear_model import LogisticRegression
    p = np.full(len(y), np.nan)
    for Y in test_years:
        tr = years < Y; te = years == Y
        if tr.sum() < MIN_TRAIN or te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        med = np.nanmedian(X[tr], 0); med = np.where(np.isfinite(med), med, 0)
        Xt = np.where(np.isfinite(X), X, med)
        lo, hi = np.nanpercentile(Xt[tr], 1, 0), np.nanpercentile(Xt[tr], 99, 0); Xt = np.clip(Xt, lo, hi)
        mu, sd = Xt[tr].mean(0), Xt[tr].std(0); sd = np.where(sd > 0, sd, 1)
        Z = (Xt - mu) / sd
        m = LogisticRegression(C=C, max_iter=2000).fit(Z[tr], y[tr])
        p[te] = m.predict_proba(Z[te])[:, 1]
    return p


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def month_boot(diff, months, n=10_000, seed=0):
    g = pd.Series(diff).groupby(np.asarray(months)).agg(["sum", "count"])
    rng = np.random.default_rng(seed); s, c = g["sum"].values, g["count"].values
    idx = rng.integers(0, len(g), (n, len(g)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 50 and len(np.unique(y[ok])) == 2 else np.nan


def a_account(S, mult, dates, sectors, slots=20, base_w=0.05, cap=5):
    """Replica of the frozen A account (fund_v3.capped_sleeve, sector cap, Hurst < 0.5 already applied to S):
    signals in order of day then RSI; every order uses one of the day's free slots whether it fills or not; a trade
    skipped by the layer (multiplier 0) or by the sector cap uses no slot. Size = base_w × multiplier."""
    s = S.sort_values(["signal", "rsi"]); sd = s.signal.values; idx_all = s.index.values
    sec = s.ticker.map(sectors).replace("", "Unknown").fillna("Unknown").values
    pos = pd.Series(np.arange(len(dates)), index=dates)
    pnl = np.zeros(len(dates)); occ = np.zeros(len(dates)); open_x = []; taken = []
    i, n = 0, len(s)
    while i < n:
        d = sd[i]; j = i
        while j < n and sd[j] == d:
            j += 1
        open_x = [x for x in open_x if x[0] > d]; orders = slots - len(open_x)
        for k in range(i, j):
            if orders <= 0:
                break
            if sec[k] != "Unknown" and sum(x[1] == sec[k] for x in open_x) >= cap:
                continue
            m = mult[idx_all[k]]
            if m <= 0:
                continue
            orders -= 1
            r = s.iloc[k]
            if r.filled:
                w = base_w * m
                open_x.append((r.exit, sec[k])); days, p = r.path
                ii = dates.get_indexer(days); ok = ii >= 0
                np.add.at(pnl, ii[ok], w * p[ok]); np.add.at(occ, ii[ok], w)
                taken.append((idx_all[k], w))
        i = j
    return pd.Series(pnl, index=dates), pd.Series(occ, index=dates), taken


def acct_stats(r, occ, rf, trades, a="2013-01-01", b="2100-01-01"):
    x = r[(r.index >= a) & (r.index <= b)]; o = occ.reindex(x.index); ex = x - rf.reindex(x.index).fillna(0)
    eq = (1 + x).cumprod(); dd = (eq / eq.cummax() - 1).min(); yrs = len(x) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1; neg = ex[ex < 0]
    t = trades
    pf = t[t > 0].sum() / -t[t < 0].sum() if (t < 0).any() else np.nan
    return dict(cagr=cagr, sharpe=ex.mean() / ex.std() * np.sqrt(252), sortino=ex.mean() / np.sqrt((neg ** 2).mean()) * np.sqrt(252) if len(neg) else np.nan,
                max_dd=dd, calmar=cagr / -dd if dd < 0 else np.nan, avg_exposure=float(o.mean()),
                return_per_exposure=cagr / o.mean() if o.mean() > 0 else np.nan, trades=len(t), profit_factor=pf,
                expectancy=t.mean() if len(t) else np.nan, avg_win=t[t > 0].mean(), avg_loss=t[t < 0].mean(),
                worst_1pct_trade=t.quantile(0.01) if len(t) else np.nan, catastrophic_lt_30=int((t < -0.30).sum()),
                win_rate=(t > 0).mean() if len(t) else np.nan)


def stage_analyze():
    P = pd.read_pickle(f"{D}/signals.pkl"); Fd = pd.read_pickle(f"{D}/fund.pkl")
    S, RF, dates = P["S"], P["RF"], pd.DatetimeIndex(P["dates"])
    S = S.join(Fd["F"])
    for c in CLUES_F:
        if c not in S:
            S[c] = np.nan
    S["exceptional"] = S.exceptional.fillna(False).astype(float); S["mapped"] = S.mapped.fillna(0.0); S["financial"] = S.financial.fillna(0.0)
    S["confidence"] = S.confidence.fillna(0.0)
    S = S[(S.signal >= FIRST_TRAIN) & (S.hurst < 0.5)].copy()           # the frozen A sleeve only takes Hurst < 0.5
    sectors = pd.read_csv("data_cache/sectors.csv", keep_default_na=False).set_index("ticker").sector if os.path.exists("data_cache/sectors.csv") else pd.Series(dtype=str)
    rep = {}
    # -------- row 87: information (filled trades)
    T = S[S.filled & S.ret.notna()].copy()
    yrs = T.signal.dt.year.values; months = T.signal.dt.to_period("M").astype(str).values
    tests = list(range(FIRST_TEST_YEAR, int(yrs.max()) + 1))
    XQ, XF = T[CLUES_Q].astype(float).values, T[CLUES_F].astype(float).values
    res87 = []
    for target, y in [("profit (net > 0)", (T.ret > 0).astype(int).values), (f"severe loss (net < {SEVERE:.0%})", (T.ret < SEVERE).astype(int).values)]:
        pq = wf_logit(XQ, y, yrs, tests); pf = wf_logit(XF, y, yrs, tests); pqf = wf_logit(np.hstack([XQ, XF]), y, yrs, tests)
        ok = np.isfinite(pq) & np.isfinite(pqf) & np.isfinite(pf) & (T.signal >= JUDGE[0]).values
        base = np.array([y[(yrs < Y)].mean() for Y in yrs])
        d = ll(y[ok], pqf[ok]) - ll(y[ok], pq[ok]); lo, hi = month_boot(d, months[ok])
        res87.append(dict(target=target, n=int(ok.sum()), rate=y[ok].mean(), logloss_base=ll(y[ok], base[ok]).mean(),
                          logloss_Q=ll(y[ok], pq[ok]).mean(), logloss_F=ll(y[ok], pf[ok]).mean(), logloss_QF=ll(y[ok], pqf[ok]).mean(),
                          QF_minus_Q=d.mean(), ci_low=lo, ci_high=hi, auc_Q=auc(y[ok], pq[ok]), auc_F=auc(y[ok], pf[ok]), auc_QF=auc(y[ok], pqf[ok]),
                          brier_Q=np.mean((pq[ok] - y[ok]) ** 2), brier_QF=np.mean((pqf[ok] - y[ok]) ** 2), passed=bool(hi < 0)))
        T[f"p_Q_{target[:6]}"] = pq; T[f"p_QF_{target[:6]}"] = pqf
    R87 = pd.DataFrame(res87); R87.to_csv("out/fil_87_information.csv", index=False); rep["87"] = R87
    # information by band and exceptional flag (descriptive)
    J = T[T.signal >= JUDGE[0]]
    by = J.groupby(J.band.fillna("unknown")).ret.agg(["count", "mean", lambda r: (r > 0).mean(), lambda r: (r < SEVERE).mean()])
    by.columns = ["trades", "mean_net", "win_rate", "severe_rate"]
    ex = J.groupby(J.exceptional.astype(bool)).ret.agg(["count", "mean", lambda r: (r < SEVERE).mean()]); ex.columns = ["trades", "mean_net", "severe_rate"]
    by.to_csv("out/fil_bands.csv"); ex.to_csv("out/fil_exceptional.csv")
    n_exc = int(J.exceptional.astype(bool).sum())
    # distress probability (an OUTPUT of the layer, not a trading rule): walk-forward P(failure delisting within
    # 365 days of the signal | fundamental features), calibration reported by decile
    I = Fd["I"].set_index("ticker")
    fd = T.ticker.map(I.fail_date); y_d = ((fd.notna()) & (fd > T.signal) & ((fd - T.signal).dt.days <= 365)).astype(int).values
    p_d = wf_logit(XF, y_d, yrs, tests)
    okd = np.isfinite(p_d) & (T.signal >= JUDGE[0]).values
    dist = pd.DataFrame(dict(p=p_d[okd], y=y_d[okd]))
    if len(dist) > 100 and dist.y.nunique() == 2:
        dist["decile"] = pd.qcut(dist.p.rank(method="first"), 10, labels=False)
        cal = dist.groupby("decile").agg(mean_p=("p", "mean"), failure_rate=("y", "mean"), n=("y", "size"))
        cal.loc["all", ["mean_p", "failure_rate", "n"]] = [dist.p.mean(), dist.y.mean(), len(dist)]
        cal["auc"] = auc(dist.y.values, dist.p.values)
        cal.to_csv("out/fil_distress.csv")
    # -------- rows 88–91: the A account
    fund = {i: dict(frs=r.frs, band=r.band if isinstance(r.band, str) else "unknown", confidence=r.confidence, exceptional=bool(r.exceptional),
                    exceptional_reasons="") if r.mapped else None for i, r in S.iterrows()}
    def mults(**kw):
        return {i: IG.adjust(1.0, fundamental=f, enabled=True, **kw).multiplier for i, f in fund.items()}
    configs = {"frozen (no fundamentals)": {i: 1.0 for i in S.index},
               "88 bands + exceptional": mults(),
               "89 exceptional only": mults(use_bands=False),
               "90 bands + positives + exceptional": mults(allow_positive=True)}
    rows, accts = [], {}
    for name, m in configs.items():
        r, o, taken = a_account(S, m, dates, sectors)
        tk = pd.Series([S.loc[i, "ret"] for i, _ in taken], index=[S.loc[i, "signal"] for i, _ in taken])
        rows.append(dict(config=name, **acct_stats(r, o, RF, tk[tk.index >= JUDGE[0]])))
        accts[name] = (r, o, taken)
    R = pd.DataFrame(rows).set_index("config")
    base = R.loc["frozen (no fundamentals)"]
    def passes(row):
        return bool(row.cagr > base.cagr and row.sharpe > base.sharpe and row.max_dd >= base.max_dd)
    # placebo for row 88: fundamental records shuffled across signals within the same month (20 draws)
    pl = []
    mon = S.signal.dt.to_period("M")
    for seed in range(1, 21):
        rng = np.random.default_rng(seed); perm = {}
        for _, g in S.groupby(mon):
            ids = g.index.values; perm.update(dict(zip(ids, rng.permutation(ids))))
        m = {i: IG.adjust(1.0, fundamental=fund[perm[i]], enabled=True).multiplier for i in S.index}
        r, o, taken = a_account(S, m, dates, sectors)
        tk = pd.Series([S.loc[i, "ret"] for i, _ in taken], index=[S.loc[i, "signal"] for i, _ in taken])
        pl.append(acct_stats(r, o, RF, tk[tk.index >= JUDGE[0]])["sharpe"] - base.sharpe)
    p95 = float(np.quantile(pl, 0.95))
    R["sharpe_gain"] = R.sharpe - base.sharpe
    R["passes_rule"] = [None] + [passes(R.loc[c]) for c in R.index[1:]]
    R.loc["88 bands + exceptional", "placebo_p95_gain"] = p95
    R.to_csv("out/fil_88_91_accounts.csv"); rep["acct"] = R
    v88 = passes(R.loc["88 bands + exceptional"]) and R.loc["88 bands + exceptional", "sharpe_gain"] > p95
    v89 = passes(R.loc["89 exceptional only"]) if n_exc >= 30 else None          # < 30 flagged trades: not judgeable
    v90 = v88 and passes(R.loc["90 bands + positives + exceptional"]) and R.loc["90 bands + positives + exceptional", "sharpe"] > R.loc["88 bands + exceptional", "sharpe"]
    # -------- row 91 (only if row 87 passed for 'profit'): probability-sized A book with Q vs Q+F probabilities
    v91 = None
    if bool(R87.iloc[0].passed):
        import prob_model as PM
        S2 = S.join(T[[c for c in T if c.startswith("p_")]], how="left")
        out91 = {}
        for lab in ("Q", "QF"):
            p = S2[f"p_{lab}_profit"]
            m = {i: (float(PM.size(p[i]) / 0.05) if np.isfinite(p[i]) else 1.0) for i in S2.index}
            r, o, taken = a_account(S2, m, dates, sectors)
            tk = pd.Series([S2.loc[i, "ret"] for i, _ in taken], index=[S2.loc[i, "signal"] for i, _ in taken])
            out91[lab] = acct_stats(r, o, RF, tk[tk.index >= JUDGE[0]])
        R91 = pd.DataFrame(out91).T; R91.to_csv("out/fil_91_probability.csv")
        v91 = bool(R91.loc["QF", "cagr"] > R91.loc["Q", "cagr"] and R91.loc["QF", "sharpe"] > R91.loc["Q", "sharpe"] and R91.loc["QF", "max_dd"] >= R91.loc["Q", "max_dd"])
    # -------- regimes, sizes, sectors (frozen vs 88), descriptive
    seg = []
    for name in ["frozen (no fundamentals)", "88 bands + exceptional"]:
        _, _, taken = accts[name]
        tk = pd.DataFrame([dict(i=i, w=w) for i, w in taken]).set_index("i").join(S[["signal", "ret", "vix", "dv20", "ticker"]])
        tk = tk[tk.signal >= JUDGE[0]]; tk["pnl"] = tk.w * tk.ret
        tk["regime"] = pd.cut(tk.vix, [0, 25, 35, 1000], labels=["VIX 20-25", "VIX 25-35", "VIX > 35"])
        tk["size"] = pd.qcut(tk.dv20.rank(method="first"), 3, labels=["small $vol", "mid $vol", "large $vol"])
        tk["sector"] = tk.ticker.map(sectors).replace("", "Unknown").fillna("Unknown")
        for col in ("regime", "size", "sector"):
            for k, g in tk.groupby(col, observed=True):
                seg.append(dict(config=name, by=col, group=k, trades=len(g), mean_net=g.ret.mean(), pnl_sum=g.pnl.sum(), worst=g.ret.min()))
    pd.DataFrame(seg).to_csv("out/fil_segments.csv", index=False)
    pd.DataFrame(dict(verdict=[R87.iloc[0].passed, R87.iloc[1].passed, v88, v89, v90, v91]),
                 index=["87 profit info", "87 severe-loss info", "88 sizing", "89 exceptional only", "90 positives", "91 probability"]).to_csv("out/fil_verdicts.csv")
    pd.set_option("display.width", 220)
    print(R87.round(4).to_string(index=False)); print(by.round(4)); print(ex.round(4)); print(R.round(4).T.to_string())
    print(f"placebo Sharpe gains: median {np.median(pl):+.3f}, p95 {p95:+.3f}")
    print(f"exceptional-flagged filled signals 2013-now: {n_exc}")
    print(f"VERDICTS: 87 profit {R87.iloc[0].passed}, 87 severe {R87.iloc[1].passed}, 88 {v88}, 89 {v89}, 90 {v90}, 91 {v91}")
    if P.get("fake"):
        print("WARNING: fake market data — smoke test only, not a result")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--fake-market", action="store_true"); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"sec": stage_sec, "signals": lambda: stage_signals(a.fake_market, a.limit), "fund": stage_fund, "analyze": stage_analyze}[a.stage]()
