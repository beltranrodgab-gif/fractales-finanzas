import numpy as np, pandas as pd
from regimes.discovery.nested import split_trial, score_level, choose


def test_split_trial_runs_and_finds_planted_subpatterns():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2000-01-03", "2019-12-31"); n = len(days)
    state = (np.arange(n) // 60) % 2                       # alternating 60-day blocks: two planted sub-patterns
    X = rng.normal(size=(n, 6)); X[:, 0] += 4 * state; X[:, 1] -= 3 * state
    years = days.year.to_numpy(); rows = np.ones(n, bool)
    out = pd.DataFrame({"ret20": rng.normal(size=n) + state, "vol20": rng.normal(size=n)}, index=days)
    XD = {m: X for m in ("D1", "D2", "D3", "D4")}
    res_all, labels = [], {}
    for m in ("D1", "D3"):
        o, res, H, live = split_trial(m, 2, XD, years, rows, rows.copy(), out)
        assert res is not None and len(res) == 2 and (live[years >= 2005] >= 0).mean() > 0.9
        labels[(m, 2)] = H; res_all += res
    c = score_level(res_all, labels, rows)
    assert (c.episodes >= 8).all() and (c.live_agree > 0.9).all() and c.T2.all()
    assert choose(c.assign(passes=True)) is not None
