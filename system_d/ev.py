"""Combine the techniques → P(up), then expected value after costs.

Walk-forward: each January a logistic model (standardized, L2 C = 0.1 so correlated inputs share weight
instead of being counted twice) is fitted on rows whose h-day outcome was complete before that January,
and predicts that year's rows. The average win and average loss come from the TRAINING rows in the same
predicted-probability tenth (no peeking at the test year).

  EV_long  = p·W − (1 − p)·L − round-trip cost
  EV_short = (1 − p)·L − p·W − round-trip cost − borrow·h/252
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def round_trip_cost(dv, costs):
    """Per-row round-trip cost (2 × per-side) from the 20-day dollar volume."""
    half = np.where(dv >= costs["big_dollar_volume"], costs["half_spread_big"], costs["half_spread_small"])
    return 2 * (costs["commission"] + half + costs["slippage"])

def expected_values(p, W, L, rt_cost, borrow_annual, h):
    ev_long = p * W - (1 - p) * L - rt_cost
    ev_short = (1 - p) * L - p * W - rt_cost - borrow_annual * h / 252
    return ev_long, ev_short

class WinLossModel:
    def __init__(self, C=0.1, sample=400_000, seed=0):
        self.C, self.sample, self.seed = C, sample, seed

    def fit(self, X, fwd):
        ok = np.isfinite(fwd)
        X, fwd = X[ok], fwd[ok]
        rng = np.random.default_rng(self.seed)
        if len(X) > self.sample:
            keep = rng.choice(len(X), self.sample, replace=False); X, fwd = X[keep], fwd[keep]
        self.med = np.nan_to_num(np.nanmedian(X, 0))          # a feature with no data yet (e.g. 500-day windows in the
        self.lo, self.hi = np.nanpercentile(X, 1, 0), np.nanpercentile(X, 99, 0)   # first years) → constant 0, ignored
        self.lo, self.hi = np.nan_to_num(self.lo, nan=-np.inf), np.nan_to_num(self.hi, nan=np.inf)
        Xc = self._prep(X)
        self.m = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000)).fit(Xc, (fwd > 0).astype(int))
        p = self.m.predict_proba(Xc)[:, 1]
        self.edges = np.quantile(p, np.linspace(0, 1, 11)[1:-1])
        dec = np.searchsorted(self.edges, p)
        allW = fwd[fwd > 0].mean() if (fwd > 0).any() else 0.0
        allL = -fwd[fwd <= 0].mean() if (fwd <= 0).any() else 0.0
        self.W = np.array([fwd[(dec == d) & (fwd > 0)].mean() if ((dec == d) & (fwd > 0)).sum() > 20 else allW for d in range(10)])
        self.L = np.array([-fwd[(dec == d) & (fwd <= 0)].mean() if ((dec == d) & (fwd <= 0)).sum() > 20 else allL for d in range(10)])
        self.base_rate = (fwd > 0).mean()
        return self

    def _prep(self, X):
        X = np.where(np.isfinite(X), X, self.med)
        return np.clip(X, self.lo, self.hi)

    def predict(self, X):
        """Returns P(up), average win and average loss (both positive numbers) for each row."""
        p = self.m.predict_proba(self._prep(X))[:, 1]
        dec = np.searchsorted(self.edges, p)
        return p, self.W[dec], self.L[dec]
