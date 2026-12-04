# %% [markdown]
# # Fractales Finanzas — Demo Quant Engine
#
# **Pipeline**
# 1. Download SPY + VIX + ~100 large caps (or the original 20 via `UNIVERSE`), daily 2018-2024, with `yfinance`
# 2. Rolling **Hurst exponent (100 d)** per stock + **3-state Gaussian HMM** on
#    `[SPY log return, SPY 20d realized vol, log VIX]` — **no lookahead**
#    (forward-filtered probabilities only, HMM fitted on past data only)
# 3. Strategy: **20-day breakout**, taken only if `H > 0.55` and `HMM state == 0`
#    (calm regime) and `VolumeZ < 2`
# 4. Walk-forward backtest: **train 2018-2021, test 2022-2024**, cost 0.05 % per side,
#    risk 0.5 % of equity per trade
# 5. Report: trades, win rate, EV, Sharpe, MaxDD — **with vs without filter**
#
# ### Lookahead safeguards
# * Every indicator at day *t* uses data up to the close of *t* only.
# * Signals at close *t* are executed at the **open of t+1**.
# * HMM: `hmmlearn`'s `predict`/`predict_proba` use Viterbi / forward-backward,
#   which look at the future. We instead run our own **forward filter**
#   P(state_t | obs_1..t).
# * Walk-forward HMM: fit on 2018-2021 → filter 2022; refit on 2018-2022 → 2023;
#   refit on 2018-2023 → 2024 (expanding window). Feature scaling uses fit-window stats.
# * States are relabelled after every fit by mean volatility: **0 = calm,
#   1 = normal, 2 = stress**.
#
# *Educational demo — not investment advice.*

# %%
# !pip -q install yfinance hmmlearn   # <- uncomment in Colab
import sys, subprocess
for pkg in ("yfinance", "hmmlearn"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 0. Configuration

# %%
# Universe choice. The filters are unchanged across universes: more stocks give the same rules
# more chances to fire, so the trade count grows without loosening H>0.55 / HMM=0 / VolumeZ<2.
# NOTE: both lists are *today's* large caps → survivorship bias (2018 investors could not know them).
UNIVERSES = {
    "demo20": ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "JNJ", "V", "PG",
               "XOM", "UNH", "HD", "MA", "BAC", "KO", "PEP", "CSCO", "INTC", "WMT"],
    "sp100": [  # S&P 100-style large caps with full 2018-2024 history
        "AAPL", "ABBV", "ABT", "ACN", "ADBE", "AIG", "AMD", "AMGN", "AMT", "AMZN", "AVGO", "AXP",
        "BA", "BAC", "BK", "BKNG", "BLK", "BMY", "C", "CAT", "CHTR", "CL", "CMCSA", "COF", "COP",
        "COST", "CRM", "CSCO", "CVS", "CVX", "DE", "DHR", "DIS", "DUK", "EMR", "F", "FDX", "GD",
        "GE", "GILD", "GM", "GOOGL", "GS", "HD", "HON", "IBM", "INTC", "INTU", "ISRG", "JNJ", "JPM",
        "KHC", "KO", "LLY", "LMT", "LOW", "MA", "MCD", "MDLZ", "MDT", "MET", "META", "MMM", "MO",
        "MRK", "MS", "MSFT", "NEE", "NFLX", "NKE", "NVDA", "ORCL", "PEP", "PFE", "PG", "PM", "PYPL",
        "QCOM", "RTX", "SBUX", "SCHW", "SO", "SPG", "T", "TGT", "TMO", "TMUS", "TSLA", "TXN", "UNH",
        "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM", "ADP", "BKR", "MU"],
}
UNIVERSE = "sp500"          # "sp500" (~500, most trades) | "sp100" (~100) | "demo20" (original 20)


def get_sp500():
    """Current S&P 500 members from Wikipedia (survivorship-biased: today's members)."""
    import io, requests
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "Mozilla/5.0 (research notebook)"}, timeout=20).text
    tbl = pd.read_html(io.StringIO(html))[0]
    return sorted(tbl["Symbol"].astype(str).str.replace(".", "-", regex=False).unique())


if UNIVERSE == "sp500":
    try:
        UNIVERSES["sp500"] = get_sp500()
    except Exception as exc:
        print(f"⚠️  Could not fetch S&P 500 list ({type(exc).__name__}); falling back to sp100")
        UNIVERSE = "sp100"
print(f"Universe: {UNIVERSE} ({len(UNIVERSES[UNIVERSE])} tickers)")

CFG = dict(
    start="2018-01-01",
    end="2024-12-31",
    train=("2018-01-01", "2021-12-31"),
    test=("2022-01-01", "2024-12-31"),
    tickers=UNIVERSES[UNIVERSE],
    hurst_window=100,       # returns in each Hurst window
    hurst_lags=range(1, 11),
    hurst_min=0.55,
    breakout=20,            # 20-day high breakout
    entry_mode="stop",      # "stop": buy-stop order AT the 20-day high, filled intraday (early entry)
                            # "next_open": wait for a close above the high, buy next open (late entry)
    exit_channel=10,        # trend mode: exit when close < lowest low of previous 10 days
    exit_mode="hybrid",     # "hybrid":  sell half at +1R, stop → entry, let the rest run (small + big wins)
                            # "winrate": sell all at +1R, lock-in + time stop (most winners, small)
                            # "trend":   original exits (stop + 10-day-low channel, let winners run)
    partial_frac=0.5,       # hybrid: fraction sold at the +1R target
    be_after_partial_R=0.0, # hybrid: stop on the rest moves to entry + 0R (trade can't lose anymore)
    take_profit_R=1.0,      # winrate mode: sell at +1R (R = entry − initial stop)
    lock_at_R=0.6,          # winrate mode: once price has reached +0.6R ...
    lock_to_R=0.1,          # ... raise the stop to +0.1R so the trade can no longer lose
    time_stop=15,           # winrate mode: exit at next open after 15 days without a result
    trend_sma=200,          # trend filter: stock AND SPY above their 200-day average
    atr_n=20,
    stop_atr=2.0,           # initial stop = entry - 2*ATR
    volz_n=20,
    volz_max=2.0,
    hmm_states=3,
    hmm_seeds=5,            # best-of-N EM restarts
    cost=0.0005,            # 0.05 % per side, on notional
    risk=0.005,             # 0.5 % of equity at risk per trade
    max_pos_pct=0.20,       # cap notional per position
    max_gross=2.00,         # max gross exposure (2.0 = Reg-T margin; 1.0 = no leverage)
    margin_rate=0.06,       # annual interest charged on borrowed cash (negative balance)
    capital=100_000.0,
    allow_synthetic=True,   # only used if the download fails (no internet)
)

# %% [markdown]
# ## 1. Data

# %%
def download_yf(cfg):
    import yfinance as yf
    syms = ["SPY", "^VIX"] + cfg["tickers"]
    raw = yf.download(syms, start=cfg["start"], end=pd.Timestamp(cfg["end"]) + pd.Timedelta(days=1),
                      auto_adjust=True, progress=False, group_by="ticker", threads=True)
    data = {}
    for s in syms:
        if s not in raw.columns.get_level_values(0):
            continue
        df = raw[s][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        if len(df) > 250 + CFG["hurst_window"]:   # need >1y after the Hurst warm-up
            data[s.replace("^", "")] = df
    if "SPY" not in data or "VIX" not in data:
        raise RuntimeError("SPY / VIX download failed")
    return data


def synthetic_data(cfg, seed=7):
    """Regime-switching GBM so the notebook still runs offline. NOT real prices."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(cfg["start"], cfg["end"])
    n = len(idx)
    P = np.array([[0.985, 0.013, 0.002], [0.03, 0.95, 0.02], [0.01, 0.07, 0.92]])
    mu, sig = np.array([0.0007, 0.0002, -0.0015]), np.array([0.007, 0.012, 0.028])
    reg = np.zeros(n, int)
    for t in range(1, n):
        reg[t] = rng.choice(3, p=P[reg[t - 1]])
    mkt = mu[reg] + sig[reg] * rng.standard_normal(n)
    data = {}

    def ohlcv(r, base, vol_scale):
        c = base * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, 0.003, n))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.006, n)))
        lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.006, n)))
        v = vol_scale * np.exp(rng.normal(0, 0.35, n) + 8 * np.abs(r))
        return pd.DataFrame(dict(Open=o, High=h, Low=lo, Close=c, Volume=v), index=idx)

    data["SPY"] = ohlcv(mkt, 270, 8e7)
    vix = 12 + 900 * pd.Series(sig[reg]).ewm(span=10).mean().values + rng.normal(0, 1, n)
    data["VIX"] = pd.DataFrame(dict(Open=vix, High=vix, Low=vix, Close=vix, Volume=0.0), index=idx)
    for i, tk in enumerate(cfg["tickers"]):
        beta = rng.uniform(0.7, 1.4)
        # idiosyncratic AR(1) momentum component gives some trending stocks
        phi = rng.uniform(-0.05, 0.15)
        e = rng.normal(0, 0.012, n)
        idio = np.zeros(n)
        for t in range(1, n):
            idio[t] = phi * idio[t - 1] + e[t]
        data[tk] = ohlcv(beta * mkt + idio + 0.0001, rng.uniform(30, 300), 2e7)
    return data


try:
    DATA = download_yf(CFG)
    SYNTHETIC = False
except Exception as exc:
    if not CFG["allow_synthetic"]:
        raise
    print(f"⚠️  Download failed ({type(exc).__name__}: {str(exc)[:80]}).")
    print("⚠️  USING SYNTHETIC DATA — results below are NOT real market results.")
    DATA = synthetic_data(CFG)
    SYNTHETIC = True

CAL = DATA["SPY"].index                               # master trading calendar
for k in DATA:
    DATA[k] = DATA[k].reindex(CAL).ffill()
STOCKS = [t for t in CFG["tickers"] if t in DATA]
print(f"{len(STOCKS)} stocks | {CAL[0].date()} → {CAL[-1].date()} | {len(CAL)} days | synthetic={SYNTHETIC}")

# %% [markdown]
# ## 2a. Rolling Hurst exponent (100 days)
#
# Generalised Hurst (q = 2) on log prices: `std(p[t+L] - p[t]) ∝ L^H` for lags 1-10,
# fitted by OLS on log-log scale inside each trailing window of 100 returns.
# `std` removes each window's average move, so H measures *persistence*, not "already went up a lot"
# (an earlier version used RMS, which let extended stocks through and hurt the win rate).
# The estimator reads low on short windows, so a fixed offset measured on simulated random walks
# is added: random walks then have median H = 0.50.
# H ≈ 0.5 random walk, H > 0.5 persistent / trending, H < 0.5 mean-reverting.
# (Chosen over classic R/S because R/S is biased upward in short windows.)

# %%
def _hurst_raw(logp, window, lags):
    """Slope of log std(p[t+L]-p[t]) vs log L in each trailing window. std() removes the
    window's average move, so a stock that simply went up a lot does NOT get a high H."""
    W = sliding_window_view(logp, window + 1)                 # (N, window+1), ends at t
    tau = np.stack([np.std(W[:, L:] - W[:, :-L], axis=1) for L in lags], axis=1)
    x = np.log(lags)
    y = np.log(np.maximum(tau, 1e-12))
    xc = x - x.mean()
    return (y - y.mean(axis=1, keepdims=True)) @ xc / (xc @ xc)  # OLS slope per row


def hurst_offset(window, lags, n=20_000, seed=0):
    """Small-sample bias: on pure random walks the raw estimate is < 0.5. Measure it once."""
    rw = np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n))
    return 0.5 - np.median(_hurst_raw(rw, window, np.asarray(list(lags))))


HURST_OFFSET = hurst_offset(CFG["hurst_window"], CFG["hurst_lags"])
print(f"Hurst small-sample bias correction: +{HURST_OFFSET:.3f}")


def rolling_hurst(close, window=100, lags=range(1, 11)):
    logp = np.log(close.values.astype(float))
    out = np.full(len(logp), np.nan)
    if len(logp) < window + 1:
        return pd.Series(out, index=close.index)
    out[window:] = _hurst_raw(logp, window, np.asarray(list(lags))) + HURST_OFFSET
    return pd.Series(out, index=close.index)


HURST = pd.DataFrame({t: rolling_hurst(DATA[t]["Close"], CFG["hurst_window"], CFG["hurst_lags"])
                      for t in STOCKS})
print(HURST.describe().T[["mean", "std", "min", "max"]].round(3))

# %% [markdown]
# ## 2b. 3-state HMM regime, walk-forward, forward-filtered (no lookahead)

# %%
spy_c = DATA["SPY"]["Close"]
FEAT = pd.DataFrame({
    "ret": np.log(spy_c).diff(),
    "vol": np.log(spy_c).diff().rolling(20).std() * np.sqrt(252),
    "lvix": np.log(DATA["VIX"]["Close"]),
}).dropna()


def fit_hmm(X, n_states, seeds):
    best, best_ll = None, -np.inf
    for s in range(seeds):
        m = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=300,
                        tol=1e-4, random_state=s, min_covar=1e-4)
        try:
            m.fit(X)
            ll = m.score(X)
        except Exception:
            continue
        if ll > best_ll:
            best, best_ll = m, ll
    return best


def forward_filter(model, X):
    """P(state_t | x_1..x_t) — causal, unlike predict_proba (forward-backward)."""
    K = model.n_components
    logB = np.column_stack([multivariate_normal(model.means_[k], model.covars_[k],
                                                allow_singular=True).logpdf(X) for k in range(K)])
    logA = np.log(model.transmat_ + 1e-300)
    la = np.log(model.startprob_ + 1e-300) + logB[0]
    la -= logsumexp(la)
    out = np.empty_like(logB)
    out[0] = la
    for t in range(1, len(X)):
        la = logsumexp(la[:, None] + logA, axis=0) + logB[t]
        la -= logsumexp(la)
        out[t] = la
    return np.exp(out)


def walk_forward_regime(feat, train_end, test_years, cfg):
    """Expanding-window refit each year. Returns state (0 calm, 1 normal, 2 stress) & P(calm)."""
    segments = [(feat.index[0], pd.Timestamp(train_end), None)]       # in-sample block
    for y in test_years:
        segments.append((pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31"),
                         pd.Timestamp(f"{y - 1}-12-31")))
    state = pd.Series(np.nan, index=feat.index)
    p_calm = pd.Series(np.nan, index=feat.index)
    fits = []
    for seg_start, seg_end, fit_end in segments:
        fit_end = fit_end or seg_end
        fit_X = feat.loc[:fit_end]
        mu, sd = fit_X.mean(), fit_X.std()
        model = fit_hmm(((fit_X - mu) / sd).values, cfg["hmm_states"], cfg["hmm_seeds"])
        order = np.argsort(model.means_[:, 1])                    # sort by vol feature
        # filter from the start of history up to seg_end — only past data at each t
        hist = feat.loc[:seg_end]
        prob = forward_filter(model, ((hist - mu) / sd).values)[:, order]
        prob = pd.DataFrame(prob, index=hist.index)
        seg = prob.loc[seg_start:seg_end]
        state.loc[seg.index] = seg.values.argmax(1)
        p_calm.loc[seg.index] = seg[0].values
        means = pd.DataFrame(model.means_[order] * sd.values + mu.values,
                             columns=feat.columns, index=["calm", "normal", "stress"])
        means["ret"] *= 252
        fits.append((f"fit ≤{fit_end.date()} → {seg_start.date()}..{seg_end.date()}", means))
    return state, p_calm, fits


test_years = range(pd.Timestamp(CFG["test"][0]).year, pd.Timestamp(CFG["test"][1]).year + 1)
REGIME, P_CALM, HMM_FITS = walk_forward_regime(FEAT, CFG["train"][1], test_years, CFG)
REGIME = REGIME.reindex(CAL)
for name, means in HMM_FITS:
    print(name, "\n", means.rename(columns={"ret": "ann_ret", "vol": "ann_vol", "lvix": "log_vix"}).round(3), "\n")
print("Regime frequency:\n", REGIME.value_counts(normalize=True).sort_index().round(3))

# %% [markdown]
# ## 3. Signals: 20-day breakout + filters
#
# **Two entry modes** (`CFG["entry_mode"]`), both lookahead-free:
# * `"next_open"`: close on day t above the prior 20-day high, and the filters pass at close t
#   → buy at the open of t+1. You buy *after* the breakout, often after an overnight gap.
# * `"stop"` (default, early entry): at close t, for every stock whose filters pass, place a
#   **buy-stop at the 20-day high** (known at close t). If day t+1 trades through it, fill at
#   `max(open, level)`, i.e. at the breakout price, or at the open if it gapped above.
#   The filters (incl. VolumeZ) use data up to close t, because the breakout day's volume
#   isn't known when the order fills. If the stop is also hit on the entry day, we assume the
#   worst case: stopped out.

# %%
def build_signals(df, hurst, regime, cfg):
    h, l, c, v = df["High"], df["Low"], df["Close"], df["Volume"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(cfg["atr_n"]).mean()
    hh = h.shift(1).rolling(cfg["breakout"]).max()            # previous 20 days, excl. today
    ll = l.shift(1).rolling(cfg["exit_channel"]).min()
    vmu = v.shift(1).rolling(cfg["volz_n"]).mean()
    vsd = v.shift(1).rolling(cfg["volz_n"]).std()
    volz = (v - vmu) / vsd                                     # today's volume vs prior 20 days
    breakout = (c > hh) & atr.notna()
    f_h = hurst > cfg["hurst_min"]
    f_r = regime == 0
    f_v = volz < cfg["volz_max"]
    spy = DATA["SPY"]["Close"]
    f_t = (c > c.rolling(cfg["trend_sma"]).mean()) & (spy > spy.rolling(cfg["trend_sma"]).mean())
    return pd.DataFrame(dict(
        breakout=breakout, f_hurst=f_h, f_regime=f_r, f_volz=f_v, f_trend=f_t,
        exit_sig=c < ll, atr=atr, volz=volz, hurst=hurst,
        level=hh,            # breakout level for day t, known at close t-1 (buy-stop price)
    ))


SIG = {t: build_signals(DATA[t], HURST[t], REGIME, CFG) for t in STOCKS}
_s = pd.concat(SIG.values())
print(f"breakouts: {_s.breakout.sum()} | pass Hurst: {(_s.breakout & _s.f_hurst).sum()} | "
      f"pass HMM: {(_s.breakout & _s.f_regime).sum()} | pass VolZ: {(_s.breakout & _s.f_volz).sum()} | "
      f"pass all: {(_s.breakout & _s.f_hurst & _s.f_regime & _s.f_volz).sum()}")

# %% [markdown]
# ## 4. Event-driven portfolio backtest
#
# * Entry per `entry_mode` (see section 3); stop = entry − 2·ATR(t)
# * Size: `shares = 0.5 % · equity / (entry − stop)`, capped at 20 % notional per name and
#   `max_gross` (default 2× equity, margin interest 6 %/yr on borrowed cash)
# * When more signals fire than capital allows, the highest-Hurst names are taken first;
#   the `skipped` column counts filtered signals lost to capital limits
# * Exit, `exit_mode="hybrid"` (default): sell **half at +1R**, move the stop on the rest to the
#   entry price (the trade can no longer lose), let the rest run until close < 10-day low.
#   Before +1R: initial stop, 10-day-low exit, 15-day time stop.
# * Exit, `exit_mode="winrate"`: sell at **+1R** target; once +0.6R is reached the stop
#   moves to **+0.1R** (trade can't lose anymore); after **15 days** sell at next open; initial stop
#   as usual. `exit_mode="trend"`: original exits (stop, or close < 10-day low → sell next open)
# * Cost: 0.05 % of notional on every entry and exit; open positions are closed at the end of each window
# * Train and test windows are run independently, each from fresh capital

# %%
FILTER_SETS = {
    "no filter": [],
    "Hurst only": ["f_hurst"],
    "HMM only": ["f_regime"],
    "VolZ only": ["f_volz"],
    "ALL filters": ["f_hurst", "f_regime", "f_volz"],
    "Trend only": ["f_trend"],
    "ALL + trend": ["f_hurst", "f_regime", "f_volz", "f_trend"],
}


def open_position(px, stop, cfg):
    r1 = px - stop
    tp = px + cfg["take_profit_R"] * r1 if cfg["exit_mode"] in ("winrate", "hybrid") else np.inf
    return dict(px=px, stop=stop, r1=r1, target=tp, peak=px, bars=0, partial_done=False)


def step_position(p, o, h, l, c, channel_exit, entry_day, cfg):
    """Advance one open position by one daily bar (shared by portfolio and signal study).
    Returns (exit_price, reason, partial_price):
      exit_price set   → close the (remaining) position today at that price
      exit_price None, reason set → close at the next open
      partial_price set → (hybrid) sell `partial_frac` of the position today at that price
    With daily bars the order of high/low is unknown, so the stop is always assumed to be hit
    before the target (worst case)."""
    p["bars"] += 1
    hybrid = cfg["exit_mode"] == "hybrid"
    partial = None
    if not entry_day:                                  # overnight gaps
        if o <= p["stop"]:
            return o, "stop" if p["stop"] < p["px"] else "lock", None
        if o >= p["target"]:
            if not hybrid:
                return o, "target", None
            partial = o
    if partial is None and l <= p["stop"]:
        return p["stop"], "stop" if p["stop"] < p["px"] else "lock", None
    if partial is None and h >= p["target"] and (not entry_day or c >= p["target"]):
        if not hybrid:
            return p["target"], "target", None
        partial = p["target"]
    if partial is not None:                            # hybrid: bank part, protect the rest
        p["partial_done"] = True
        p["target"] = np.inf
        p["stop"] = max(p["stop"], p["px"] + cfg["be_after_partial_R"] * p["r1"])  # from tomorrow
    p["peak"] = max(p["peak"], h)
    if hybrid:
        if not p["partial_done"] and p["bars"] >= cfg["time_stop"]:
            return None, "time", partial
        if channel_exit:
            return None, "channel" if not p["partial_done"] else "runner", partial
        return None, None, partial
    if cfg["exit_mode"] == "winrate":
        if p["peak"] >= p["px"] + cfg["lock_at_R"] * p["r1"]:      # takes effect from tomorrow
            p["stop"] = max(p["stop"], p["px"] + cfg["lock_to_R"] * p["r1"])
        if p["bars"] >= cfg["time_stop"]:
            return None, "time", None
    elif channel_exit:
        return None, "channel", None
    return None, None, None


def backtest(data, sig, start, end, filters, cfg):
    dates = CAL[(CAL >= start) & (CAL <= end)]
    tks = list(sig)
    col = {tk: j for j, tk in enumerate(tks)}
    grab = lambda f: pd.DataFrame({t: f(t) for t in tks}).loc[dates].to_numpy()
    O = grab(lambda t: data[t]["Open"])
    L = grab(lambda t: data[t]["Low"])
    C = grab(lambda t: data[t]["Close"])
    stop_mode = cfg["entry_mode"] == "stop"

    def entry_ok(t):
        ok = pd.Series(True, index=sig[t].index) if stop_mode else sig[t]["breakout"].astype(bool)
        for f in filters:
            ok = ok & sig[t][f].fillna(False).astype(bool)
        return ok
    ENTRY = grab(entry_ok).astype(bool)        # stop mode: "filters pass → place buy-stop tomorrow"
    HI = grab(lambda t: data[t]["High"])
    LEVEL = grab(lambda t: sig[t]["level"])
    EXIT = grab(lambda t: sig[t]["exit_sig"]).astype(bool)
    ATR = grab(lambda t: sig[t]["atr"])
    RANK = np.nan_to_num(grab(lambda t: sig[t]["hurst"]))

    cash, pos, trades, equity = cfg["capital"], {}, [], []
    pend_in, pend_out = [], {}
    last_eq = cfg["capital"]
    skipped = 0                                   # filtered signals not taken (no capital room)

    def close_pos(tk, px, d, reason):
        nonlocal cash
        p = pos.pop(tk)
        fee = px * p["sh"] * cfg["cost"]
        cash += px * p["sh"] - fee
        pnl = p["realized"] + (px - p["px"]) * p["sh"] - fee - p["fee"]
        trades.append(dict(ticker=tk, entry_date=p["d"], entry=p["px"], exit_date=d, exit=px,
                           shares=p["sh0"], pnl=pnl, R=pnl / p["risk"],
                           ret=pnl / (p["px"] * p["sh0"]), bars=p["bars"],
                           reason=("partial+" if p["partial_done"] else "") + reason))

    def sell_partial(tk, px):
        nonlocal cash
        p = pos[tk]
        n_sell = np.floor(p["sh"] * cfg["partial_frac"])
        if n_sell < 1:
            return
        fee = px * n_sell * cfg["cost"]
        cash += px * n_sell - fee
        p["realized"] += (px - p["px"]) * n_sell - fee
        p["sh"] -= n_sell

    for i, d in enumerate(dates):
        o, lo, c = O[i], L[i], C[i]
        # --- at the open: exits first, then entries (decided at yesterday's close)
        for tk, why in list(pend_out.items()):
            if tk in pos:
                close_pos(tk, o[col[tk]], d, why)
        pend_out = {}
        for tk, atr, lvl in pend_in:
            if tk in pos:
                continue
            j = col[tk]
            if lvl is None:                       # next_open mode
                px = o[j]
            else:                                 # buy-stop: needs today's high to reach the level
                if not HI[i, j] >= lvl:
                    continue
                px = max(o[j], lvl)
            stop = px - cfg["stop_atr"] * atr
            if not np.isfinite(px) or stop <= 0 or stop >= px:
                continue
            gross = sum(p["sh"] * o[col[t]] for t, p in pos.items())
            buying_power = cash + max(cfg["max_gross"] - 1, 0) * last_eq   # margin above 1x
            room = min(cfg["max_pos_pct"] * last_eq, cfg["max_gross"] * last_eq - gross, buying_power)
            sh = np.floor(min(cfg["risk"] * last_eq / (px - stop), room / (px * (1 + cfg["cost"]))))
            if sh < 1:
                skipped += 1
                continue
            fee = px * sh * cfg["cost"]
            cash -= px * sh + fee
            pos[tk] = dict(open_position(px, stop, cfg), sh=sh, sh0=sh, realized=0.0, d=d, fee=fee,
                           risk=(px - stop) * sh)
        pend_in = []
        # --- intraday stops / targets, end-of-day stop updates, next-open exit decisions
        for tk in list(pos):
            j = col[tk]
            xp, why, part = step_position(pos[tk], o[j], HI[i, j], lo[j], c[j], EXIT[i, j],
                                          pos[tk]["d"] == d, cfg)
            if part is not None:
                sell_partial(tk, part)
            if xp is not None:
                close_pos(tk, xp, d, why)
            elif why is not None:
                pend_out[tk] = why
        # --- at the close: margin interest, mark to market, then decide tomorrow's orders
        if cash < 0:
            cash += cash * cfg["margin_rate"] / 252
        last_eq = cash + sum(p["sh"] * c[col[t]] for t, p in pos.items())
        equity.append(last_eq)
        if i == len(dates) - 1:
            for tk in list(pos):
                close_pos(tk, c[col[tk]], d, "end")
            break
        js = [j for j in np.flatnonzero(ENTRY[i]) if tks[j] not in pos and np.isfinite(ATR[i, j])
              and (not stop_mode or np.isfinite(LEVEL[i + 1, j]))]
        js.sort(key=lambda j: -RANK[i, j])         # strongest trend first when capital is scarce
        pend_in = [(tks[j], ATR[i, j], LEVEL[i + 1, j] if stop_mode else None) for j in js]

    trades = pd.DataFrame(trades, columns=["ticker", "entry_date", "entry", "exit_date", "exit",
                                           "shares", "pnl", "R", "ret", "bars", "reason"])
    return trades, pd.Series(equity, index=dates), skipped


def metrics(trades, eq, skipped=0):
    r = eq.pct_change().dropna()
    yrs = len(eq) / 252
    dd = eq / eq.cummax() - 1
    n = len(trades)
    win = (trades["pnl"] > 0).mean() if n else np.nan
    gw = trades.loc[trades.pnl > 0, "pnl"].sum() if n else 0
    gl = -trades.loc[trades.pnl <= 0, "pnl"].sum() if n else 0
    return pd.Series({
        "trades": n,
        "winrate": win,
        "EV_R": trades["R"].mean() if n else np.nan,          # expectancy in R multiples
        "EV_$": trades["pnl"].mean() if n else np.nan,
        "EV_%": trades["ret"].mean() if n else np.nan,        # avg return per trade on notional
        "profit_factor": gw / gl if gl > 0 else np.nan,
        "total_ret": eq.iloc[-1] / eq.iloc[0] - 1,
        "CAGR": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1,
        "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
        "MaxDD": dd.min(),
        "avg_bars": trades["bars"].mean() if n else np.nan,
        "skipped": skipped,                                    # signals lost to capital limits
    })


RESULTS, TRADES, EQUITY = {}, {}, {}
for period, (s, e) in {"TRAIN 2018-21": CFG["train"], "TEST 2022-24": CFG["test"]}.items():
    for name, flt in FILTER_SETS.items():
        tr, eq, skipped = backtest(DATA, SIG, pd.Timestamp(s), pd.Timestamp(e), flt, CFG)
        RESULTS[(period, name)] = metrics(tr, eq, skipped)
        TRADES[(period, name)] = tr
        EQUITY[(period, name)] = eq
    spy = DATA["SPY"]["Close"].loc[s:e]
    spy_eq = CFG["capital"] * spy / spy.iloc[0]
    RESULTS[(period, "SPY buy&hold")] = metrics(pd.DataFrame(columns=["pnl", "R", "ret", "bars"]), spy_eq)
    EQUITY[(period, "SPY buy&hold")] = spy_eq

# %% [markdown]
# ## 5. Results — with vs without filter

# %%
RES = pd.DataFrame(RESULTS).T
RES.index.names = ["period", "variant"]
fmt = RES.copy()
for col in ["winrate", "EV_%", "total_ret", "CAGR", "MaxDD"]:
    fmt[col] = (RES[col] * 100).map(lambda x: f"{x:6.2f}%" if pd.notna(x) else "")
for col in ["EV_R", "profit_factor", "Sharpe", "avg_bars"]:
    fmt[col] = RES[col].map(lambda x: f"{x:6.2f}" if pd.notna(x) else "")
fmt["EV_$"] = RES["EV_$"].map(lambda x: f"{x:8.1f}" if pd.notna(x) else "")
fmt["trades"] = RES["trades"].astype(int)
fmt["skipped"] = RES["skipped"].astype(int)
if SYNTHETIC:
    print("⚠️  SYNTHETIC DATA — illustrative only\n")
print(fmt.to_string())

# %%
print(f"HEADLINE (out-of-sample TEST 2022-24) | entry={CFG['entry_mode']} exit={CFG['exit_mode']}")
head = RES.loc["TEST 2022-24"].loc[["no filter", "ALL filters", "ALL + trend"], ["trades", "winrate", "EV_R", "EV_%", "Sharpe", "MaxDD"]]
print(head.T.to_string())

# %%
print("Last 15 trades, TEST, ALL filters")
print(TRADES[("TEST 2022-24", "ALL filters")].tail(15).to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=False)
styles = {"ALL filters": dict(color="#257de0", lw=2), "no filter": dict(color="#f47230", lw=2),
          "SPY buy&hold": dict(color="#999999", lw=1.5, ls="--")}
for ax, period in zip(axes, ["TRAIN 2018-21", "TEST 2022-24"]):
    for name, st in styles.items():
        eq = EQUITY[(period, name)]
        ax.plot(eq.index, eq / 1000, label=name, **st)
        ax.annotate(name, (eq.index[-1], eq.iloc[-1] / 1000), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color="#191919", va="center")
    ax.set_title(period + (" (SYNTHETIC DATA)" if SYNTHETIC else ""), loc="left", fontsize=11)
    ax.set_ylabel("Equity ($k)")
    ax.grid(alpha=0.25, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
plt.tight_layout()
plt.savefig("equity_curves.png", dpi=110)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(14, 3))
ax.plot(spy_c.index, spy_c, color="#191919", lw=1)
cols = {0: "#00b894", 1: "#f2a600", 2: "#ec4647"}
names = {0: "calm (0)", 1: "normal (1)", 2: "stress (2)"}
for k, col in cols.items():
    m = (REGIME == k).values
    ax.fill_between(spy_c.index, spy_c.min(), spy_c.max(), where=m, color=col, alpha=0.18,
                    lw=0, label=names[k])
ax.axvline(pd.Timestamp(CFG["test"][0]), color="#666666", ls=":", lw=1)
ax.set_title("SPY with forward-filtered HMM regime (walk-forward)" + (" — SYNTHETIC" if SYNTHETIC else ""),
             loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig("hmm_regimes.png", dpi=110)
plt.show()

# %% [markdown]
# ## 6. Reliability — signal-level study with confidence intervals
#
# The portfolio backtest above can only take trades it has capital for, so its trade count is
# capped. To judge whether the *edge* is real, every filtered signal is traded **on its own**
# here (same entry, stop, exit and costs; one open trade per stock at a time; trades closed at
# the end of each period). That gives far more trades.
#
# Trades on the same days are correlated (they share market moves), so ordinary t-tests
# overstate certainty. Confidence intervals therefore use a **bootstrap that resamples whole
# months** (cluster bootstrap), which is more honest.

# %%
def signal_trades(df, sg, filters, cfg, start, end):
    d = df.loc[start:end]
    g = sg.loc[start:end]
    stop_mode = cfg["entry_mode"] == "stop"
    ok = pd.Series(True, index=g.index) if stop_mode else g["breakout"].astype(bool)
    for f in filters:
        ok = ok & g[f].fillna(False).astype(bool)
    o, lo, c = d["Open"].to_numpy(), d["Low"].to_numpy(), d["Close"].to_numpy()
    hi, lvl = d["High"].to_numpy(), g["level"].to_numpy()
    atr, ext = g["atr"].to_numpy(), g["exit_sig"].fillna(False).to_numpy(bool)
    n, out, free = len(d), [], 0
    for s_ in np.flatnonzero(ok.to_numpy()[:-1]):
        if s_ < free:
            continue                                     # already in a trade on this stock
        e = s_ + 1
        if stop_mode:
            if not hi[e] >= lvl[e]:
                continue                                 # buy-stop not triggered
            px = max(o[e], lvl[e])
        else:
            px = o[e]
        stop = px - cfg["stop_atr"] * atr[s_]
        if not (np.isfinite(px) and np.isfinite(stop)) or stop <= 0 or stop >= px:
            continue
        p = open_position(px, stop, cfg)
        left, acc = 1.0, 0.0                             # fraction still held, banked P&L per share
        j = e
        while True:
            xp, why, part = step_position(p, o[j], hi[j], lo[j], c[j], ext[j], j == e, cfg)
            if part is not None:
                f = cfg["partial_frac"]
                acc += f * (part - px) - cfg["cost"] * f * part
                left -= f
            if xp is not None:
                xi = j
                break
            if j == n - 1:
                xp, xi = c[j], j
                break
            if why is not None:
                xp, xi = o[j + 1], j + 1
                break
            j += 1
        r = (acc + left * (xp - px) - cfg["cost"] * (px + left * xp)) / (px - stop)
        out.append((d.index[e], r))
        free = xi + 1
    return out


def cluster_boot(month_groups, n_boot=2000, seed=0):
    """Resample months with replacement; returns array of pooled means."""
    rng = np.random.default_rng(seed)
    sums = np.array([g.sum() for g in month_groups])
    cnts = np.array([len(g) for g in month_groups])
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    return sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)


SIGSTUDY = {}
for period, (s0, e0) in {"TRAIN 2018-21": CFG["train"], "TEST 2022-24": CFG["test"]}.items():
    for name, flt in FILTER_SETS.items():
        rows = []
        for t in STOCKS:
            rows += [(t, d, r) for d, r in signal_trades(DATA[t], SIG[t], flt, CFG, s0, e0)]
        SIGSTUDY[(period, name)] = pd.DataFrame(rows, columns=["ticker", "date", "R"])

rel = {}
for key, df in SIGSTUDY.items():
    if df.empty:
        continue
    m = df.groupby(df["date"].dt.to_period("M"))
    win_boot = cluster_boot([(g.R > 0).to_numpy(float) for _, g in m])
    ev_boot = cluster_boot([g.R.to_numpy() for _, g in m])
    rel[key] = {
        "trades": len(df),
        "winrate": (df.R > 0).mean(),
        "win_lo95": np.percentile(win_boot, 2.5), "win_hi95": np.percentile(win_boot, 97.5),
        "EV_R": df.R.mean(),
        "EV_lo95": np.percentile(ev_boot, 2.5), "EV_hi95": np.percentile(ev_boot, 97.5),
        "P(EV<=0)": (ev_boot <= 0).mean(),
    }
REL = pd.DataFrame(rel).T
REL.index.names = ["period", "variant"]
if SYNTHETIC:
    print("⚠️  SYNTHETIC DATA — illustrative only\n")
print(REL.to_string(float_format=lambda x: f"{x:,.3f}"))

# %%
# Does the filter improve EV? Paired month-cluster bootstrap of EV(ALL filters) − EV(no filter).
for period in ["TRAIN 2018-21", "TEST 2022-24"]:
    a, b = SIGSTUDY[(period, "ALL filters")], SIGSTUDY[(period, "no filter")]
    if a.empty or b.empty:
        continue
    a = a.assign(m=a.date.dt.to_period("M")); b = b.assign(m=b.date.dt.to_period("M"))
    months = sorted(set(b.m))
    ga, gb = a.groupby("m").R, b.groupby("m").R
    sa = np.array([ga.sum().get(k, 0.0) for k in months]); na = np.array([ga.size().get(k, 0) for k in months])
    sb = np.array([gb.sum().get(k, 0.0) for k in months]); nb = np.array([gb.size().get(k, 0) for k in months])
    idx = np.random.default_rng(1).integers(0, len(months), size=(2000, len(months)))
    diff = sa[idx].sum(1) / np.maximum(na[idx].sum(1), 1) - sb[idx].sum(1) / np.maximum(nb[idx].sum(1), 1)
    print(f"{period}: EV_R filter − no filter = {a.R.mean() - b.R.mean():+.3f} R  "
          f"95% CI [{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]  "
          f"P(filter not better) = {(diff <= 0).mean():.3f}")
print("\nRule of thumb: the filter is reliably better only if the CI is above 0 in the TEST period.")

# %% [markdown]
# ### Win-rate breakdown (all signal-level trades)
# Win rate only means something next to the size of wins and losses:
# a 35 % win rate is profitable if the average win is > ~1.9× the average loss.

# %%
rows = []
for (period, name), df in SIGSTUDY.items():
    if df.empty:
        continue
    for label, g in [("ALL", df)] + list(df.groupby(df["date"].dt.year)):
        w, l = g.R[g.R > 0], g.R[g.R <= 0]
        rows.append(dict(period=period, variant=name, year=label, trades=len(g),
                         winrate=(g.R > 0).mean(), avg_win_R=w.mean(), avg_loss_R=l.mean(),
                         payoff=w.mean() / -l.mean() if len(l) and l.mean() < 0 else np.nan,
                         breakeven_winrate=1 / (1 + w.mean() / -l.mean()) if len(l) and l.mean() < 0 else np.nan,
                         EV_R=g.R.mean()))
WINRATE = pd.DataFrame(rows).set_index(["period", "variant", "year"])
if SYNTHETIC:
    print("⚠️  SYNTHETIC DATA — illustrative only\n")
print("Totals per variant:")
print(WINRATE.xs("ALL", level="year").to_string(float_format=lambda x: f"{x:,.3f}"))
print("\nBy year, ALL filters vs no filter:")
print(WINRATE.loc[(slice(None), ["no filter", "ALL filters"], slice(None)), :]
      .drop(index="ALL", level="year").to_string(float_format=lambda x: f"{x:,.3f}"))

# %% [markdown]
# ### Strategy setups compared: entry (early buy-stop vs next open) × exit (trend / win-rate / hybrid)
# Same filters and initial stop; only entry and exit rules change (signal-level, all trades).
# `winrate` exits aim for >50 % winners by banking +1R and locking in gains; `trend` exits let
# winners run (low win rate, bigger wins); `hybrid` sells half at +1R and lets the rest run. Compare win rate **and** EV_R in the TEST period.

# %%
cmp_rows = []
for entry_m in ["next_open", "stop"]:
    for exit_m in ["trend", "winrate", "hybrid"]:
        cfg_m = {**CFG, "entry_mode": entry_m, "exit_mode": exit_m}
        for period, (s0, e0) in {"TRAIN 2018-21": CFG["train"], "TEST 2022-24": CFG["test"]}.items():
            for name in ["no filter", "ALL filters", "ALL + trend"]:
                r = np.array([x for t in STOCKS
                              for _, x in signal_trades(DATA[t], SIG[t], FILTER_SETS[name], cfg_m, s0, e0)])
                if len(r) == 0:
                    continue
                w, l = r[r > 0], r[r <= 0]
                cmp_rows.append(dict(period=period, variant=name, entry=entry_m, exit=exit_m,
                                     trades=len(r), winrate=(r > 0).mean(),
                                     avg_win_R=w.mean() if len(w) else np.nan,
                                     avg_loss_R=l.mean() if len(l) else np.nan, EV_R=r.mean()))
SETUP_CMP = pd.DataFrame(cmp_rows).set_index(["period", "variant", "entry", "exit"]).sort_index()
if SYNTHETIC:
    print("⚠️  SYNTHETIC DATA — illustrative only\n")
print(SETUP_CMP.to_string(float_format=lambda x: f"{x:,.3f}"))
