"""Core engine logic for the daily program (frozen system, see FROZEN_SYSTEM.md).

Everything here mirrors the backtest exactly; replay_test.py proves it on 2024–now:
  state probabilities (HMM forward filter) → per-state Kelly weights → awareness tilts → caps.
Inputs come from models/frozen_model.pkl (export_model.py) plus today's data.
"""
import numpy as np, pandas as pd
from scipy.stats import multivariate_normal

def load_model(path="models/frozen_model.pkl"):
    return pd.read_pickle(path)

def hmm_filter(feat, p):
    """Forward-filtered state probabilities for every row of `feat` (same recursion as the backtest)."""
    Z = (feat[p["cols"]] - p["mu"]) / p["sd"]
    n = len(p["means"])
    Bl = np.column_stack([multivariate_normal(p["means"][k], p["covars"][k], allow_singular=True).logpdf(Z.values)
                          for k in range(n)])
    A = p["trans"]; alpha = p["start"].copy(); pr = np.zeros((len(Z), n))
    for t in range(len(Z)):
        a = (alpha @ A) * np.exp(Bl[t] - Bl[t].max()); alpha = a / a.sum(); pr[t] = alpha
    return pd.DataFrame(pr, index=Z.index)

def state_probs_on(model, feat, day):
    """Filtered state probabilities at `day`, using the model fitted in January of day's year."""
    y = day.year
    p = model["hmm"][y]
    f = feat[feat.index <= pd.Timestamp(f"{y}-12-31")]
    pr = hmm_filter(f, p)
    return pr.loc[:day].iloc[-1].values, p["trans"]

def kelly_weights(model, probs, trans, year):
    """Tomorrow's sleeve weights before tilts and caps: (probs @ transition) @ per-state table."""
    tab = model["kelly"][year]
    return pd.Series((probs @ trans) @ tab.values, index=tab.columns)

def tilts(model, zrow):
    """Awareness tilt per sleeve from today's stress z-scores (±20% max, smooth)."""
    out = {}
    for s, readings in model["tilt_readings"].items():
        if not readings:
            out[s] = 1.0; continue
        vals = [np.sign(eff) * zrow.get(r, np.nan) for r, eff in readings]
        vals = [v for v in vals if np.isfinite(v)]
        sc = np.mean(vals) if vals else 0.0
        out[s] = 1 + model["max_tilt"] * np.tanh(sc / 2)
    return out

def apply_caps(model, W, a_lag, b_exp, ai_lag, tom_on, fomc_on, m_eq):
    """Gross cap and stock-market-exposure (crash) cap, using yesterday's slot use."""
    gross = W.A * a_lag + W.B * b_exp + 0.5 * W.H * a_lag + W["T"] + W.TOM * tom_on + W.AI * ai_lag + W.FOMC * fomc_on
    beta = max(1.2 * W.A * a_lag + 1.1 * W.B * b_exp - W.H * a_lag + W.TOM * tom_on + 0.8 * W.AI * ai_lag
               + W.M * m_eq + W.FOMC * fomc_on, 0.0)
    scale = 1.0
    if gross > 0:
        scale = min(scale, model["gross_cap"] / gross)
    if beta > 0:
        scale = min(scale, model["beta_cap"] / beta)
    return W * scale, dict(gross=gross * scale, beta=beta * scale, scale=scale, worst_1987_day=-0.2 * beta * scale)

def weights_for_tomorrow(model, feat, zrow, day, a_occ_today, b_gate_tomorrow, ai_occ_today, tom_tomorrow,
                         fomc_tomorrow, m_eq_tomorrow):
    """The full engine for one day: everything known at `day`'s close → weights for the next trading day."""
    probs, trans = state_probs_on(model, feat, day)
    W = kelly_weights(model, probs, trans, day.year)
    for s, t in tilts(model, zrow).items():
        W[s] *= t
    b_exp = b_gate_tomorrow * max(1 - a_occ_today, 0.0)
    W2, info = apply_caps(model, W, a_occ_today, b_exp, ai_occ_today, tom_tomorrow, fomc_tomorrow, m_eq_tomorrow)
    info.update(state=int(np.argmax(probs)), state_probs=np.round(probs, 3), b_exp=b_exp)
    return W2, info

# ---------------------------------------------------------------- futures sizing
CONTRACTS = {   # micro futures: multiplier × index/price = notional of one contract
    "MES": dict(name="Micro E-mini S&P 500", mult=5, px="^GSPC"),
    "MNQ": dict(name="Micro E-mini Nasdaq-100", mult=2, px="^NDX"),
    "MGC": dict(name="Micro Gold", mult=10, px="GC=F"),
    "ZN": dict(name="10-Year T-Note (or UCITS long-Treasury ETF)", mult=1000, px="ZN=F"),
}

def contracts(notional, price, mult):
    """Whole contracts closest to the target notional (rounded half away from zero)."""
    x = notional / (price * mult)
    return int(np.sign(x) * np.floor(abs(x) + 0.5))
