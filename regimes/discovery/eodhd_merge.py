"""Merge EODHD official indexes and volatility indexes into the phase-1 panel (TRIALS row 107, amendment I).

  python -m regimes.discovery.eodhd_merge panel.pkl usable.pkl eodhd_indexes.pkl out_panel.pkl out_usable.pkl

USE RULE (fixed before the history was fetched):
  index   replaces world:<market>:index only if index × FX vs the Tiingo country ETF agrees on ≥ 80% of 5-day windows
          (|diff| ≤ 5 points; ≥ 95% grade A, else B) AND it has more history than the series it replaces.
  vol     added as world:<market>:vol_index only if its 5-day changes correlate ≤ −0.5 with the market index's 5-day
          returns and it passes R1 (1…500). Where a volatility index already exists, EODHD only fills its gaps.
Cleaning: R1 impossible values, R2 lonely spike-and-revert (confirmed when the country ETF moved the same way ≥ half
as much), R4 stale ≥ 5 days, ≤ 3-day gap fill, R6 usable after 3 years and ≤ 5% missing in the trailing year.
Writes out/regimes_eodhd_merge.csv. Nothing is used that fails.
"""
import sys
import numpy as np, pandas as pd
from regimes.discovery.clean import impossible, spikes, stale
from regimes.discovery.data import COUNTRY_ETF


def clean(s, name, kind, etf=None):
    s = s.where(~impossible(s, name, kind).fillna(False).astype(bool))
    if kind == "price":
        conf = None
        if etf is not None:
            a = np.log(s).diff(); b = np.log(etf.reindex(s.index)).diff()
            conf = (np.sign(a) == np.sign(b)) & (b.abs() >= 0.5 * a.abs())
        s = s.mask(spikes(s.dropna(), kind, conf).reindex(s.index).fillna(False).astype(bool))
        s = s.mask(stale(s.dropna()).reindex(s.index).fillna(False).astype(bool))
    return s


def usable_mask(s):
    first = s.first_valid_index()
    if first is None:
        return pd.Series(False, index=s.index)
    age = s.index >= first + pd.DateOffset(years=3)
    cover = s.notna().astype(float).rolling(252, min_periods=1).mean() >= 0.95
    return pd.Series(age, index=s.index) & cover & s.notna()


def main(pin, uin, ein, pout, uout):
    P = pd.read_pickle(pin); U = pd.read_pickle(uin).reindex_like(P).fillna(False).astype(bool)
    E = pd.read_pickle(ein); E.index = pd.to_datetime(E.index).normalize()
    E = E[~E.index.duplicated(keep="last")].reindex(P.index).ffill(limit=3)
    rows = []
    for k in E.columns:
        vol = k.startswith("vol:"); mk = k[4:] if vol else k
        col = f"world:{mk}:{'vol_index' if vol else 'index'}"
        etf = P.get(f"country_etf:{COUNTRY_ETF[mk]}") if mk in COUNTRY_ETF else None
        s = clean(E[k], col, "level" if vol else "price", etf)
        r = dict(series=k, target=col, eodhd_from=str(s.first_valid_index().date()) if s.notna().any() else None,
                 eodhd_days=int(s.notna().sum()))
        old = P[col] if col in P else pd.Series(np.nan, index=P.index)
        r["current_days"] = int(old.notna().sum())
        if not vol:
            if etf is None:
                r.update(used=False, reason="no second source (no country ETF)"); rows.append(r); continue
            fx = P.get(f"world:{mk}:fx_usd")
            usd = s * (fx if fx is not None else 1.0)
            a = usd.pct_change(5, fill_method=None); b = etf.pct_change(5, fill_method=None)
            both = a.notna() & b.notna()
            agree = float(((a - b).abs()[both] <= 0.05).mean()) if both.sum() >= 250 else np.nan
            r.update(agreement=round(agree, 4), corr_5d=round(float(a[both].corr(b[both])), 3) if both.sum() else None)
            ok = agree >= 0.80 and r["eodhd_days"] > r["current_days"]
            r.update(used=bool(ok), grade=("A" if agree >= 0.95 else "B") if ok else None,
                     reason="" if ok else ("agreement < 80%" if not agree >= 0.80 else "not longer than current"))
            if ok:
                P[col] = s; U[col] = usable_mask(s)
        else:
            idx = P.get(f"world:{mk}:index")
            if idx is None:
                r.update(used=False, reason="no market index"); rows.append(r); continue
            a = s.diff(5); b = np.log(idx).diff(5); both = a.notna() & b.notna()
            c = float(a[both].corr(b[both])) if both.sum() >= 250 else np.nan
            r["corr_5d_with_index"] = round(c, 3)
            ok = c <= -0.5
            r.update(used=bool(ok), reason="" if ok else "correlation with the index not ≤ −0.5")
            if ok:
                P[col] = old.combine_first(s) if col in P else s
                U[col] = U[col] | usable_mask(P[col]) if col in U else usable_mask(P[col])
        rows.append(r)
    L = pd.DataFrame(rows); L.to_csv("out/regimes_eodhd_merge.csv", index=False); print(L.to_string(index=False))
    pd.to_pickle(P, pout); pd.to_pickle(U, uout)


if __name__ == "__main__":
    main(*sys.argv[1:6])
