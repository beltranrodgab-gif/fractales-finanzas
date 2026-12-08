import numpy as np, pandas as pd
from system_d.data import clean_tiingo

def test_clean_tiingo_rules():
    d = pd.bdate_range("2020-01-01", periods=30)
    good = np.linspace(10, 12, 30)
    spike = good.copy(); spike[10] = 100.0                      # one-day spike that reverts
    jump = good.copy(); jump[15:] = 2e8                         # impossible level shift (> $10,000)
    shift = good.copy(); shift[20:] *= 15                       # one remaining x15 jump
    C = pd.DataFrame({"OK": good, "SPK": spike, "JMP": jump, "SHF": shift, "ZXZZT": good}, index=d)
    DV = pd.DataFrame(1e8, index=d, columns=C.columns)
    C2, DV2, P2 = clean_tiingo(C, DV, C.copy(), log=lambda m: None)
    assert "ZXZZT" not in C2                                     # (1)
    assert C2["OK"].notna().all() and DV2["OK"].notna().all()    # clean stock untouched
    assert np.isnan(C2.loc[d[10], "SPK"]) and C2["SPK"].notna().sum() == 29    # (3)
    assert C2["JMP"].iloc[15:].isna().all()                      # (2)
    assert np.isnan(C2.loc[d[20], "SHF"]) and C2["SHF"].notna().sum() == 29    # (4): only the jump day becomes a gap
    assert DV2["SPK"].iloc[10:30].isna().all() and DV2["SPK"].iloc[:10].notna().all()  # (5) 20-day blind
