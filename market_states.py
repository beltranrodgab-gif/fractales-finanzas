"""Solid / liquid / gas market states — an OBSERVATION-ONLY research layer (TRIALS.md row 66).

The states of matter are an ANALOGY for volatility, not physics:
    SOLID  = low volatility · LIQUID = moderate volatility · GAS = high volatility.
Direction (rising / falling) is tracked SEPARATELY: a GAS market can rise or fall.

Definition (fixed before testing):
  * v20 = 20-day standard deviation of SPY's daily log returns × √252 — the frozen engine's own `v20` input, whose
    6 HMM states are ordered by it (calm → wild), so this is the same axis at a coarser grain.
  * Boundaries: the 50th and 85th percentiles of v20 over ALL days before 1 January of the year (training data only),
    held FIXED for the whole year (the 50 / 85 cut-offs reuse the awareness engine's stress-level convention).
  * Sensors: 5-day vs 20-day volatility, volume vs its previous 60 days, days in the current state, spectral entropy
    (spectral.py), Hurst (system_d/hurst.py). Bid-ask spread is UNAVAILABLE in daily bars and is never invented.
  * Change warning: two-sided CUSUM on standardized log squared returns — a WARNING, not proof of a transition.

What the probabilities are NOT: a state probability is not the probability of a crash, of a winning trade, or of the
market rising. Multi-day forecasts come from the transition matrix alone and ASSUME transitions do not depend on future
sensor values (time-homogeneous Markov chain).

SAFETY: this module never places, sizes or changes orders. paper_daily.py calls `run_if_enabled` only AFTER all of its
orders, logs and report are written; the call is a no-op unless the flag is on (off by default), and any error inside
is caught and printed, so the trading program behaves exactly as before.
Flag: market_states.toml `enabled = false` (default) or environment variable MARKET_STATES_OBSERVE=1.
"""
import os, tomllib, warnings
import numpy as np, pandas as pd

SOLID, LIQUID, GAS = 0, 1, 2
NAMES = ["SOLID", "LIQUID", "GAS"]
Q_LO, Q_HI, MIN_TRAIN = 0.50, 0.85, 500
HERE = os.path.dirname(os.path.abspath(__file__))
ASSUMPTIONS = ("state = SPY 20-day volatility vs training-only yearly percentiles (50/85); prediction made after day t's close "
               "using data up to t; multi-day probabilities assume a time-homogeneous transition matrix (no future sensor values); "
               "state probabilities are not crash, win or rise probabilities")

# ---------------------------------------------------------------- flag
def is_enabled(config_path=None):
    """OFF by default. On only if MARKET_STATES_OBSERVE=1 or market_states.toml says enabled = true."""
    env = os.environ.get("MARKET_STATES_OBSERVE")
    if env is not None:
        return env.strip() == "1"
    path = config_path or os.path.join(HERE, "market_states.toml")
    if not os.path.exists(path):
        return False
    with open(path, "rb") as f:
        return bool(tomllib.load(f).get("enabled", False))

# ---------------------------------------------------------------- states and direction
def ann_vol(logret, n):
    return logret.rolling(n, min_periods=n).std() * np.sqrt(252)

def yearly_boundaries(v20, q_lo=Q_LO, q_hi=Q_HI, min_train=MIN_TRAIN):
    """For every day: (q_lo, q_hi) percentiles of v20 over all days BEFORE 1 January of that day's year. NaN if fewer
    than `min_train` earlier values. Constant within a year → boundaries never move during an evaluation year."""
    v = v20.dropna(); out = pd.DataFrame(np.nan, index=v20.index, columns=["lo", "hi"])
    for y in np.unique(v20.index.year):
        past = v[v.index < pd.Timestamp(f"{y}-01-01")]
        if len(past) >= min_train:
            out.loc[v20.index.year == y, ["lo", "hi"]] = [past.quantile(q_lo), past.quantile(q_hi)]
    return out

def classify(v20, bounds):
    """0 SOLID / 1 LIQUID / 2 GAS; −1 when v20 or the boundaries are unknown."""
    s = np.select([v20 < bounds.lo, v20 < bounds.hi], [SOLID, LIQUID], GAS)
    ok = v20.notna() & bounds.lo.notna()
    return pd.Series(np.where(ok, s, -1), index=v20.index, dtype=int)

def direction(logp, n=20):
    """+1 rising / −1 falling / 0 flat-or-unknown, from the n-day log return. Separate from the state."""
    d = np.sign(logp.diff(n))
    return d.fillna(0).astype(int)

def time_in_state(states):
    """Days the current state has lasted, counting today (unknown state → 0, and the count restarts)."""
    s = states.values; out = np.zeros(len(s), int)
    for t in range(len(s)):
        if s[t] < 0:
            continue
        out[t] = out[t - 1] + 1 if t > 0 and s[t - 1] == s[t] else 1
    return pd.Series(out, index=states.index)

# ---------------------------------------------------------------- sensors
def cusum_warning(logret, window=250, k=0.5, h=5.0):
    """Two-sided CUSUM on x_t = log(r_t² + 1e-8), standardized by the mean / sd of the PREVIOUS `window` days.
    Returns DataFrame(warn ∈ {0,1}, side ∈ {+1 'more volatile than usual', −1 'calmer than usual', 0}, s_up, s_dn).
    Resets after an alarm. A warning that behaviour may differ from history — not proof of a transition."""
    x = np.log(logret ** 2 + 1e-8)
    m = x.rolling(window, min_periods=window).mean().shift(1); sd = x.rolling(window, min_periods=window).std().shift(1)
    z = ((x - m) / sd).values
    up = dn = 0.0; W, S, U, D = [], [], [], []
    for zt in z:
        if not np.isfinite(zt):
            W.append(0); S.append(0); U.append(np.nan); D.append(np.nan); continue
        up = max(0.0, up + zt - k); dn = max(0.0, dn - zt - k)
        side = 1 if up > h else (-1 if dn > h else 0)
        W.append(int(side != 0)); S.append(side); U.append(up); D.append(dn)
        if side:
            up = dn = 0.0
    return pd.DataFrame({"warn": W, "side": S, "s_up": U, "s_dn": D}, index=logret.index)

def sensors(close, volume=None, spread=None, min_obs=60):
    """All sensors on day t from data up to t. Missing inputs give NaN columns and availability False."""
    from spectral import rolling_features, NAMES as SPEC
    from system_d.hurst import rolling_hurst
    lp = np.log(close.astype(float)); r = lp.diff()
    v5, v20 = ann_vol(r, 5), ann_vol(r, 20)
    S = pd.DataFrame({"v5": v5, "v20": v20, "vol_ratio": np.log(v5 / v20)}, index=close.index)
    if volume is not None and volume.notna().sum() >= min_obs and (volume > 0).any():
        vol = volume.astype(float).where(volume > 0)
        S["volume_ratio"] = np.log(vol / vol.shift(1).rolling(60, min_periods=40).median())
    else:
        S["volume_ratio"] = np.nan
    S["spread"] = spread.astype(float) if spread is not None else np.nan
    S["entropy"] = rolling_features(r.values)[:, SPEC.index("spec_entropy")]
    S["hurst"] = rolling_hurst(lp.to_frame("x"), 100, 10)["x"]
    cw = cusum_warning(r)
    S["change_warn"], S["change_side"] = cw.warn, cw.side
    return S

def availability(S, min_obs=250):
    """Which sensors have enough data to use (True) — the rest are reported as unavailable."""
    return {c: bool(S[c].notna().sum() >= min_obs) for c in ["vol_ratio", "volume_ratio", "spread", "entropy", "hurst", "change_warn"]}

# ---------------------------------------------------------------- Markov probabilities
def transition_matrix(states):
    """3×3 row-stochastic matrix, counts + 1 (reuses system_d/markov.py's counting on a single series)."""
    from system_d.markov import transition_matrices
    s = np.asarray(states, int).reshape(-1, 1).astype(np.int8)
    return transition_matrices(s)[0]

def horizon_probs(P, current, h):
    """From today's state: P(in state j at the END of h days, possibly after leaving it) = (P^h)[current, j];
    P(in state j for the WHOLE h days, from tomorrow on) = P[current, j] · P[j, j]^(h−1). stay ≤ end always."""
    end = np.linalg.matrix_power(P, h)[current]
    stay = P[current] * np.diag(P) ** (h - 1)
    return end, stay

class DurationModel:
    """Duration-aware forecast of tomorrow's state: multinomial logistic on today's state, log(days in state),
    state × log(days) and any extra sensor columns. Missing sensor values → the training median."""
    def __init__(self, C=0.1):
        self.C = C

    @staticmethod
    def design(state, days, extra=None):
        st = np.asarray(state, int); ld = np.log(np.maximum(np.asarray(days, float), 1))
        oh = np.eye(3)[np.clip(st, 0, 2)]
        X = np.column_stack([oh[:, 1:], ld, oh[:, 1] * ld, oh[:, 2] * ld])
        return X if extra is None else np.column_stack([X, np.asarray(extra, float)])

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        self.med = np.nanmedian(X, 0); self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        y = np.asarray(y, int); self.classes = np.unique(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000)).fit(self._prep(X), y)
        return self

    def _prep(self, X):
        return np.where(np.isfinite(X), X, self.med)

    def predict(self, X):
        """(n × 3) probabilities; a state never seen in training gets probability 0."""
        p = self.m.predict_proba(self._prep(X)); out = np.zeros((len(X), 3)); out[:, self.classes] = p
        return out

# ---------------------------------------------------------------- one day's observation (used by paper_daily.py)
def observe(close, volume=None, spread=None, horizons=(5, 20)):
    """Everything for the LAST day of `close` (a prediction made after that close, for the next session).
    Fits on data before 1 January of the last day's year only (the same rule as the walk-forward test)."""
    lp = np.log(close.astype(float)); r = lp.diff()
    S = sensors(close, volume, spread); B = yearly_boundaries(S.v20); st = classify(S.v20, B)
    days = time_in_state(st); t = close.index[-1]; cur = int(st.iloc[-1])
    row = dict(date=t.date(), state=NAMES[cur] if cur >= 0 else "unknown", direction={1: "rising", -1: "falling"}.get(int(direction(lp).iloc[-1]), "flat"),
               days_in_state=int(days.iloc[-1]), v20=S.v20.iloc[-1], boundary_lo=B.lo.iloc[-1], boundary_hi=B.hi.iloc[-1],
               v5_over_v20=float(np.exp(S.vol_ratio.iloc[-1])) if np.isfinite(S.vol_ratio.iloc[-1]) else np.nan,
               volume_ratio=float(np.exp(S.volume_ratio.iloc[-1])) if np.isfinite(S.volume_ratio.iloc[-1]) else np.nan,
               entropy=S.entropy.iloc[-1], hurst=S.hurst.iloc[-1],
               change_warning={1: "more volatile than usual", -1: "calmer than usual"}.get(int(S.change_side.iloc[-1]), "none"))
    av = availability(S)
    row.update({f"available_{k}": v for k, v in av.items()})
    if cur < 0:
        row["note"] = "not enough history for a state"; return row
    train = (st.index < pd.Timestamp(f"{t.year}-01-01"))
    s_tr = st[train]; s_tr = s_tr[s_tr >= 0]
    P = transition_matrix(s_tr.values)
    for j, n in enumerate(NAMES):
        row[f"markov_p_{n}"] = P[cur, j]
    for h in horizons:
        end, stay = horizon_probs(P, cur, h)
        for j, n in enumerate(NAMES):
            row[f"markov_end{h}_{n}"] = end[j]; row[f"markov_stay{h}_{n}"] = stay[j]
    nxt = st.shift(-1)
    ok = train & (st >= 0) & (nxt >= 0) & (nxt.index < pd.Timestamp(f"{t.year}-01-01"))
    if ok.sum() >= 250:
        dm = DurationModel().fit(DurationModel.design(st[ok], days[ok]), nxt[ok].astype(int))
        p = dm.predict(DurationModel.design([cur], [days.iloc[-1]]))[0]
        for j, n in enumerate(NAMES):
            row[f"duration_p_{n}"] = p[j]
    row["assumptions"] = ASSUMPTIONS
    return row

def run_if_enabled(spy_bars, logs_dir="logs", config_path=None, log=print):
    """Called by paper_daily.py after all orders / logs / the report are written. Does nothing when the flag is off.
    When on: appends one row to logs/market_states.csv. Never raises (errors are printed), never touches orders."""
    if not is_enabled(config_path):
        return None
    try:
        row = observe(spy_bars["Close"].dropna(), spy_bars["Volume"] if "Volume" in spy_bars else None)
        os.makedirs(logs_dir, exist_ok=True); f = os.path.join(logs_dir, "market_states.csv")
        old = pd.read_csv(f) if os.path.exists(f) and os.path.getsize(f) > 0 else pd.DataFrame()
        new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
        new = new.drop_duplicates("date", keep="last") if "date" in new else new
        new.to_csv(f, index=False)
        log(f"market states (observation only): {row['state']} · {row['direction']} · warning: {row.get('change_warning')}")
        return row
    except Exception as e:                                                   # observation must never break trading
        log(f"market states observation skipped: {type(e).__name__}: {e}")
        return None
