import numpy as np
from system_d.markov import discretize, transition_matrices, markov_feature, UP, DOWN, FLAT

def test_discretize():
    s = discretize(np.array([[0.02], [-0.02], [0.001], [np.nan]]), np.array([[0.01]] * 4), 0.5)
    assert s.ravel().tolist() == [UP, DOWN, FLAT, -1]

def test_recovers_known_transitions():
    P = np.array([[0.1, 0.2, 0.7], [0.3, 0.4, 0.3], [0.6, 0.3, 0.1]])
    rng = np.random.default_rng(0); s = [1]
    for _ in range(50000):
        s.append(rng.choice(3, p=P[s[-1]]))
    est = transition_matrices(np.array(s, np.int8)[:, None])[0]
    assert np.abs(est - P).max() < 0.02

def test_feature_is_walk_forward():
    # first year: no feature (no past data); later years use only earlier days
    S = np.tile(np.array([0, 2], np.int8), 300)[:, None]           # alternating down/up
    years = np.repeat([2000, 2001, 2002], 200)
    f = markov_feature(S, years, lookback=500, horizons=(1,))[1]
    assert np.isnan(f[:200]).all()
    assert f[200, 0] > 0.9 if S[200, 0] == 0 else f[200, 0] < -0.9    # after down comes up, and vice versa
