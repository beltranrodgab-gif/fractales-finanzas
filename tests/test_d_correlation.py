import numpy as np, pandas as pd
from system_d.correlation import corr_matrix, clusters, market_corr

def test_two_groups_separate():
    rng = np.random.default_rng(0); T = 500
    f1, f2 = rng.normal(size=T), rng.normal(size=T)
    R = np.column_stack([f1 + 0.3 * rng.normal(size=T) for _ in range(5)] + [f2 + 0.3 * rng.normal(size=T) for _ in range(5)])
    lab = clusters(corr_matrix(R), 2)
    assert len(set(lab[:5])) == 1 and len(set(lab[5:])) == 1 and lab[0] != lab[5]

def test_market_corr_matches_pandas():
    rng = np.random.default_rng(1); R = pd.DataFrame(rng.normal(size=(300, 4)))
    R.iloc[:, 0] += R.mean(axis=1) * 3
    ours = market_corr(R, 60).iloc[-1]
    ref = R.iloc[-60:].corrwith(R.iloc[-60:].mean(axis=1))
    assert np.allclose(ours.values, ref.values, atol=1e-6)
