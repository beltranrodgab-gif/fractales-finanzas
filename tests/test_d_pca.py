import numpy as np
from system_d.pca import eigen, mp_bound, fit_year, residuals, market_mode_filter

def _data(T=750, N=120, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.normal(0, 0.01, (T, 2)); B = rng.normal(1, 0.5, (2, N)); B[1] = rng.normal(0, 1, N)
    return F @ B + rng.normal(0, 0.01, (T, N)), F

def test_eigen_sorted_and_orthonormal():
    A = np.array([[1, 0.8], [0.8, 1]]); v, V = eigen(A)
    assert np.allclose(v, [1.8, 0.2]) and np.allclose(V.T @ V, np.eye(2))

def test_finds_two_factors_not_noise():
    R, _ = _data()
    m = fit_year(R[:250], max_factors=15)
    assert m["k"] == 2 and m["eigvals"][0] > mp_bound(120, 250)
    noise = np.random.default_rng(1).normal(0, 0.01, (250, 120))
    assert fit_year(noise)["k"] == 1                                       # nothing above the bound → minimum of 1

def test_residuals_remove_factors_walk_forward():
    R, F = _data()
    years = np.repeat([2000, 2001, 2002], 250)
    E, info = residuals(R, years, window=250, min_obs=150)
    assert np.isnan(E[:250]).all()                                         # first year: no past window
    e = E[250:]; corr = [abs(np.corrcoef(e[:, j], F[250:, 0])[0, 1]) for j in range(20)]
    raw = [abs(np.corrcoef(R[250:, j], F[250:, 0])[0, 1]) for j in range(20)]
    assert np.mean(corr) < 0.1 < np.mean(raw)
    assert set(info.factors.astype(int)) == {2}

def test_market_mode_filter_is_past_only():
    mc = np.full((600, 10), 0.3); mc[500:] = 0.9
    block, rho = market_mode_filter(mc, 0.8, min_days=250)
    assert not block[:500].any() and block[500]
