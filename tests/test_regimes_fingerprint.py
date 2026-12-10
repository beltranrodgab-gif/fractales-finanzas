import numpy as np, pandas as pd
from regimes.discovery.fingerprint import matrix_stats, price_block


def _frame(x):
    return pd.DataFrame(x, index=pd.bdate_range("2000-01-03", periods=len(x)))


def test_noise_has_no_signal_and_one_factor_is_found():
    rng = np.random.default_rng(0)
    noise = matrix_stats(_frame(rng.normal(size=(400, 20)) * 0.01), 120).dropna()
    f = rng.normal(size=(400, 1)); one = matrix_stats(_frame((f + 0.5 * rng.normal(size=(400, 20))) * 0.01), 120).dropna()
    assert noise.m120_n_signal.mean() < 0.5 and one.m120_n_signal.median() >= 1
    assert one.m120_avg_corr.mean() > 0.6 > noise.m120_avg_corr.abs().mean() + 0.5
    assert one.m120_absorption.mean() > noise.m120_absorption.mean()


def test_past_only():
    rng = np.random.default_rng(1)
    x = _frame(rng.normal(size=(300, 8)) * 0.01)
    a = matrix_stats(x, 60); y = x.copy(); y.iloc[200:] *= -3   # change the future only
    b = matrix_stats(y, 60)
    pd.testing.assert_frame_equal(a.iloc[:200], b.iloc[:200])
    p = pd.Series(np.exp(np.cumsum(rng.normal(size=600) * 0.01)), index=pd.bdate_range("2000-01-03", periods=600))
    q = p.copy(); q.iloc[400:] *= 0.5
    pd.testing.assert_frame_equal(price_block(p, "").iloc[:400], price_block(q, "").iloc[:400])
