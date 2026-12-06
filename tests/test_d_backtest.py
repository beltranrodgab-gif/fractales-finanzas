import numpy as np, pandas as pd
from system_d.backtest import run_backtest

CFG = {"trading": dict(risk_per_trade=0.0075, risk_sigmas=2.5, max_weight=0.05, max_positions=10, max_gross=1.5,
                       max_net=0.5, max_per_cluster_side=5, max_pair_corr=0.9),
       "costs": dict(borrow_annual=0.0252)}

def test_single_long_and_short_trade_pnl():
    dates = pd.bdate_range("2020-01-01", periods=10)
    close = np.column_stack([100 * 1.01 ** np.arange(10), 100 * 0.99 ** np.arange(10)])
    cands = pd.DataFrame(dict(t=[1, 1], i=[0, 1], side=[1, -1], ev=[0.01, 0.009], sigma=[0.001, 0.001], cost_side=[0.001, 0.001]))
    tr, pnl = run_backtest(cands, close, dates, lambda y: 3, lambda y: np.array([0, 1]), lambda y: np.eye(2), CFG)
    lg, sh = tr.iloc[0], tr.iloc[1]
    assert lg.entry == dates[2] and lg.exit == dates[5]                     # trade at the NEXT close, hold 3 days
    assert np.isclose(lg.gross, 1.01 ** 3 - 1) and np.isclose(lg.net, 1.01 ** 3 - 1 - 0.002)
    assert np.isclose(sh.gross, -(0.99 ** 3 - 1)) and np.isclose(sh.net, sh.gross - 0.002 - 0.0001 * 3)
    assert pnl.iloc[:2].abs().sum() == 0                                    # nothing before the entry day
