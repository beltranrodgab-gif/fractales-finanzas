import numpy as np
from system_d.patterns import pattern_vectors, PatternBook

def test_vectors_and_planted_edge():
    rng = np.random.default_rng(0); T, N = 400, 50
    R = rng.normal(0, 0.01, (T, N)); logp = np.cumsum(R, 0)
    rows_t = np.repeat(np.arange(100, 380), N); rows_i = np.tile(np.arange(N), 280)
    X = pattern_vectors(logp, R, rows_t, rows_i, 20)
    assert X.shape == (len(rows_t), 24) and np.isfinite(X).all()
    # plant: patterns whose last value is high (price at top of its 20-day range) have +1% forward return
    fwd = np.where(X[:, 20] > 1.0, 0.01, 0.0) + rng.normal(0, 0.001, len(X))
    book = PatternBook(16, 50, 0).fit(X, {5: fwd})
    f = book.feature(X, 5)
    assert f[X[:, 20] > 1.5].mean() > f[X[:, 20] < 0].mean() + 0.005
