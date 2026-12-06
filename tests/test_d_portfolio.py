import numpy as np
from system_d.portfolio import position_weight, select

CFG = {"trading": dict(risk_per_trade=0.0075, risk_sigmas=2.5, max_weight=0.05, max_positions=3, max_gross=0.12,
                       max_net=0.08, max_per_cluster_side=1, max_pair_corr=0.7)}

def test_weight_risk_and_cap():
    w = position_weight(np.array([0.05, 0.001]), 4, CFG)
    assert np.isclose(w[0], 0.0075 / (2.5 * 0.05 * 2)) and w[1] == 0.05

def test_caps():
    cl = np.array([0, 0, 1, 2, 3]); corr = np.eye(5); corr[2, 3] = corr[3, 2] = 0.9
    c = [dict(i=i, side=1, ev=1 - i / 10, w=0.04) for i in range(5)]
    got = [x["i"] for x in select(c, [], cl, corr, CFG)]
    # 0 ok; 1 same cluster/side as 0 → no; 2 ok (net 0.08); 3 too correlated with 2 AND net cap; 4 net cap
    assert got == [0, 2]
    short = [dict(i=4, side=-1, ev=0.5, w=0.05)]
    assert [x["i"] for x in select(short, [dict(i=0, side=1, w=0.04), dict(i=2, side=1, w=0.04)], cl, corr, CFG)] == []  # gross 0.08 + 0.05 > 0.12
