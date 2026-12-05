"""Fractal layer — Mandelbrot's ideas as daily numbers for every system.

1. MSM (Markov-Switching Multifractal, Calvet & Fisher 2004 — built on Mandelbrot's multifractal model):
   volatility = σ · sqrt(M1·M2·…·Mk). Each component Mi is a 2-state Markov chain (value m0 or 2−m0)
   that switches with its own speed γi = 1 − (1 − γk)^(b^(i−k)): slow components = long calm or wild
   eras, fast ones = daily bursts. Together they reproduce fat tails and volatility clustering at every
   time scale. Fitted by maximum likelihood, refit every January on PAST data only, forward-filtered
   daily. Output: forecast volatility for the next 20 days, and P(top-volatility regime).
2. Tail index α (Hill estimator) on the worst 5% of the last 500 days: lower α = fatter crash tail.
   (Normal-like markets ≈ 4+; α ≈ 2–3 means Mandelbrot-style wild tails.)
3. Multifractal width (MF-DFA, Kantelhardt et al. 2002): generalized Hurst h(q) for q = −4…4 over
   the last 500 days; width = h(−4) − h(4). Wider = more uneven, "wilder" market.
4. Hurst over several windows (variance-ratio): short 60 days (lag 5), medium 100 (lag 10),
   long 250 (lag 20). < 0.5 snaps back, > 0.5 trends.
"""
import numpy as np, pandas as pd
from numba import njit
from scipy.optimize import minimize

K = 6                     # MSM components → 2^6 = 64 joint states

def _states(m0, k=K):
    g = np.array([[m0 if (s >> i) & 1 else 2 - m0 for i in range(k)] for s in range(2 ** k)])
    return g.prod(1)

def _gammas(gk, b, k=K):
    return 1 - (1 - gk) ** (b ** (np.arange(1, k + 1) - k))

def _transition(gam, k=K):
    P = np.ones((1, 1))
    for g in gam:
        P = np.kron(np.array([[1 - g / 2, g / 2], [g / 2, 1 - g / 2]]), P)
    return P

@njit(cache=True)
def _filter(r, sig2, P, pi0):
    T, n = len(r), len(sig2)
    pi = pi0.copy(); ll = 0.0; out = np.empty((T, n))
    for t in range(T):
        pred = pi @ P
        dens = np.exp(-0.5 * r[t] ** 2 / sig2) / np.sqrt(2 * np.pi * sig2)
        w = pred * dens; s = w.sum()
        if s <= 0 or not np.isfinite(s):
            w = pred; s = 1.0
        else:
            ll += np.log(s)
        pi = w / s; out[t] = pi
    return ll, out

def _unpack(x):
    m0 = 1 + 0.98 / (1 + np.exp(-x[0])); b = 1 + 49 / (1 + np.exp(-x[1]))
    gk = 0.001 + 0.998 / (1 + np.exp(-x[2])); sig = np.exp(x[3])
    return m0, b, gk, sig

def msm_fit(r):
    r = np.asarray(r, float)
    def nll(x):
        m0, b, gk, sig = _unpack(x)
        P = _transition(_gammas(gk, b)); g = _states(m0)
        return -_filter(r, sig ** 2 * g, P, np.full(2 ** K, 1 / 2 ** K))[0]
    best = None
    for x0 in ([0.5, 0.0, 0.0, np.log(r.std())], [1.5, 1.0, 1.0, np.log(r.std())]):
        res = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=400, xatol=1e-3, fatol=1e-2))
        if best is None or res.fun < best.fun:
            best = res
    return _unpack(best.x)

def msm_walkforward(ret, start_year=2000, horizon=20, refit_every=1):
    """Daily 20-day volatility forecast (annualized) and P(top-vol regime), refit each January on past data.
    Value on day t uses returns up to and including day t (use with .shift(1) for decisions)."""
    ret = ret.dropna(); r = (ret - ret.mean()).values
    vol = pd.Series(np.nan, index=ret.index); phi = pd.Series(np.nan, index=ret.index)
    params = None
    for y in range(start_year, ret.index[-1].year + 1):
        past = ret.index < f"{y}-01-01"
        if past.sum() < 750:
            continue
        if params is None or (y - start_year) % refit_every == 0:
            params = msm_fit(r[past])
        m0, b, gk, sig = params
        P = _transition(_gammas(gk, b)); g = _states(m0)
        upto = ret.index <= f"{y}-12-31"
        _, pi = _filter(r[upto], sig ** 2 * g, P, np.full(2 ** K, 1 / 2 ** K))
        Ph = np.linalg.matrix_power(P, horizon)
        fwd = pi @ Ph
        v = np.sqrt((fwd * sig ** 2 * g).sum(1) * 252)
        hi = g >= np.quantile(g, 0.9)
        cur = (ret.index >= f"{y}-01-01") & upto
        vol[cur] = v[cur[upto]]; phi[cur] = pi[cur[upto]][:, hi].sum(1)
    return pd.DataFrame({"msm_vol": vol, "msm_p_hi": phi})

def hill_tail(x, frac=0.05):
    """Hill tail index of the LEFT tail of returns x (array). Lower = fatter crash tail."""
    loss = -x[np.isfinite(x)]; loss = np.sort(loss[loss > 0])[::-1]
    k = max(int(len(x) * frac), 10)
    if len(loss) <= k:
        return np.nan
    return 1.0 / np.mean(np.log(loss[:k] / loss[k]))

def rolling_tail(ret, window=500, step=5):
    vals, idx = [], []
    a = ret.values
    for i in range(window, len(a) + 1, step):
        vals.append(hill_tail(a[i - window:i])); idx.append(ret.index[i - 1])
    return pd.Series(vals, index=idx).reindex(ret.index).ffill()

def mfdfa_width(x, scales=(10, 14, 20, 28, 40, 56, 80, 112), qs=(-4, 4)):
    y = np.cumsum(x - x.mean())
    Fq = {q: [] for q in qs}
    for s in scales:
        n = len(y) // s
        segs = y[: n * s].reshape(n, s); t = np.arange(s)
        A = np.vstack([t, np.ones(s)]).T
        coef, *_ = np.linalg.lstsq(A, segs.T, rcond=None)
        var = ((segs - (A @ coef).T) ** 2).mean(1); var = var[var > 0]
        for q in qs:
            Fq[q].append((np.mean(var ** (q / 2))) ** (1 / q))
    ls = np.log(scales)
    h = {q: np.polyfit(ls, np.log(Fq[q]), 1)[0] for q in qs}
    return h[qs[0]] - h[qs[-1]]

def rolling_mf_width(ret, window=500, step=5):
    vals, idx = [], []
    a = ret.values
    for i in range(window, len(a) + 1, step):
        seg = a[i - window:i]
        vals.append(mfdfa_width(seg[np.isfinite(seg)])); idx.append(ret.index[i - 1])
    return pd.Series(vals, index=idx).reindex(ret.index).ffill()

def vr_hurst_at(logp, rows, cols, window, lag):
    """Variance-ratio Hurst at given (row, col) positions of a log-price matrix (numpy), past data only."""
    out = np.full(len(rows), np.nan)
    for j, (r, c) in enumerate(zip(rows, cols)):
        if r < window + lag or c < 0:
            continue
        p = logp[r - window - lag:r + 1, c]
        if np.isnan(p).any():
            continue
        d1 = np.diff(p); dl = p[lag:] - p[:-lag]
        v1, vl = d1.var(), dl.var()
        if v1 > 0 and vl > 0:
            out[j] = np.clip(0.5 * np.log(vl / (lag * v1)) / np.log(lag) + 0.5, 0, 1)
    return out

def tail_at(ret_mat, rows, cols, window=500):
    out = np.full(len(rows), np.nan)
    for j, (r, c) in enumerate(zip(rows, cols)):
        if r < 250 or c < 0:
            continue
        x = ret_mat[max(0, r - window + 1):r + 1, c]
        x = x[np.isfinite(x)]
        if len(x) >= 250:
            out[j] = hill_tail(x)
    return out

def market_layer(spy_ret):
    """All market-level fractal readings on SPY's trading days (value at t uses data up to t)."""
    m = msm_walkforward(spy_ret)
    m["tail_mkt"] = rolling_tail(spy_ret)
    m["mf_width"] = rolling_mf_width(spy_ret)
    return m

if __name__ == "__main__":
    import yfinance as yf, time
    spy = yf.download("SPY", start="1993-01-01", progress=False, auto_adjust=True).Close.squeeze()
    t = time.time()
    L = market_layer(np.log(spy).diff().dropna())
    print(f"market layer {time.time() - t:.0f}s"); print(L.dropna().iloc[::500].round(3).to_string())
    rv = np.log(spy).diff().rolling(20).std().shift(-20) * np.sqrt(252)          # realized NEXT 20 days
    past = np.log(spy).diff().rolling(60).std() * np.sqrt(252)
    d = pd.DataFrame({"msm": L.msm_vol, "past60": past, "real": rv}).dropna().loc["2000":]
    print("\nforecast accuracy of next-20-day volatility (correlation, mean abs error):")
    for c in ("msm", "past60"):
        print(f"  {c:7s} corr {d[c].corr(d.real):.3f}  MAE {(d[c] - d.real).abs().mean():.4f}")
