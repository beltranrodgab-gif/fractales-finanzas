import numpy as np
from system_d.leadlag import fit_leaders, leadlag_feature

def test_finds_leader_and_lag():
    rng = np.random.default_rng(0); T = 1500
    lead = rng.normal(size=T)
    follow = np.r_[np.zeros(2), 0.6 * lead[:-2]] + 0.8 * rng.normal(size=T)   # follower copies leader 2 days later
    noise = rng.normal(size=(T, 3))
    Z = np.column_stack([lead, follow, noise])
    DV = np.tile([100.0, 50.0, 10.0, 10.0, 10.0], (T, 1))
    ld, lag, c = fit_leaders(Z, DV, n_leaders=5, lags=(1, 2, 3), min_abs_corr=0.1)
    assert ld[1] == 0 and lag[1] == 2 and c[1] > 0.4
    f = leadlag_feature(Z, np.array([100]), ld, lag, c)
    assert np.isclose(f[0, 1], c[1] * Z[99, 0])                     # uses the leader's move at t + 1 − 2 = 99 (known)
