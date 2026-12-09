"""Fundamental Risk Score (0-100 = severity of fundamental risk, NOT attractiveness). Fixed before any test.

Input: one company's ANNUAL facts as published (10-K / 10-K/A), one row per (metric, fiscal-year end) with the
publication date, plus its SIC code and its event filings (8-K items, late-filing notices).
Output: one snapshot per publication date (what was known from that day on), with every check, sub-score,
the composite score, its band, a data-confidence score, the trend and the exceptional-risk flag.

Checks return 1 (risk), 0 (fine), NaN (needed data missing) or None (not applicable, e.g. a current ratio for a
bank). Sub-score = 100 × (risks + 0.5 × missing) / (applicable checks): a missing check counts as HALF a risk, so
missing data can never look healthy. Dimensions that free public filings cannot measure point-in-time (customer
and supplier concentration, moats, pricing power, management credibility, news, litigation, geopolitics) are NOT
scored and are listed in UNMEASURED; they lower nothing and raise nothing.
"""
import numpy as np, pandas as pd

WEIGHTS = dict(health=0.35, distress=0.25, business=0.15, management=0.15, industry=0.10)   # a-priori hypotheses
BANDS = [(20, "very low"), (40, "low"), (60, "moderate"), (80, "high"), (101, "critical")]
UNMEASURED = ["customer concentration", "supplier concentration", "competitive advantage", "pricing power",
              "recurring revenue", "technological disruption", "management credibility", "insider transactions",
              "news", "litigation", "regulatory investigations", "geopolitical exposure", "going-concern text"]
STALE_DAYS, OLD_DAYS = 730, 455            # snapshot unusable after 24 months from FY end; half confidence after 15
EVENT_WINDOWS = {"bankruptcy (8-K 1.03)": ("8-K:1.03", 365), "non-reliance / restatement (8-K 4.02)": ("8-K:4.02", 180),
                 "listing-rule / delisting notice (8-K 3.01)": ("8-K:3.01", 180), "late filing (NT 10-K/10-Q)": ("NT", 180)}
GOV_EVENTS = {"auditor change (8-K 4.01)": ("8-K:4.01", 365)}


def is_financial(sic):
    return sic is not None and np.isfinite(sic) and 6000 <= sic <= 6799


def industry_flags(sic):
    """Coarse external-exposure flags from the SIC code (always known when the company is mapped)."""
    if sic is None or not np.isfinite(sic):
        return dict(cyclical=np.nan, commodity=np.nan, rate_sensitive=np.nan, binary_rd=np.nan)
    s = int(sic)
    cyc = (1000 <= s <= 1799) or (2400 <= s <= 2499) or (3300 <= s <= 3599) or (3700 <= s <= 3799) or (4000 <= s <= 4599)
    com = (1000 <= s <= 1499) or (2900 <= s <= 2999) or (3300 <= s <= 3399) or (2800 <= s <= 2829)
    rate = (6000 <= s <= 6799) or (4900 <= s <= 4999) or (1500 <= s <= 1799)
    rd = (2833 <= s <= 2836) or s == 8731 or (3840 <= s <= 3845)
    return dict(cyclical=float(cyc), commodity=float(com), rate_sensitive=float(rate), binary_rd=float(rd))


def _g(a, b):
    return (a / b - 1) if (np.isfinite(a) and np.isfinite(b) and b > 0) else np.nan


def _flag(cond_value, applicable=True):
    """cond_value: True/False/NaN → 1/0/NaN; not applicable → None."""
    if not applicable:
        return None
    if cond_value is None or (isinstance(cond_value, float) and np.isnan(cond_value)):
        return np.nan
    return 1.0 if cond_value else 0.0


def checks(cur, prev, hist, fin):
    """All statement checks for one fiscal year. cur/prev: dict metric → value for FY t and t−1; hist: list of
    revenue values for up to the last 5 FYs (oldest first); fin: financial company (banks, insurers, REIT-like)."""
    g = lambda k: cur.get(k, np.nan)
    p = lambda k: prev.get(k, np.nan)
    rev, ni, ocf, capex = g("revenue"), g("net_income"), g("ocf"), g("capex")
    ta, tl, eq = g("assets"), g("liabilities"), g("equity")
    if not np.isfinite(tl) and np.isfinite(ta) and np.isfinite(eq):
        tl = ta - eq
    ca, cl, cash, re = g("current_assets"), g("current_liabilities"), g("cash"), g("retained_earnings")
    ebit, intx, debt = g("operating_income"), g("interest_expense"), g("debt")
    om, om_p = (ebit / rev if np.isfinite(ebit) and np.isfinite(rev) and rev > 0 else np.nan,
                p("operating_income") / p("revenue") if np.isfinite(p("operating_income")) and np.isfinite(p("revenue")) and p("revenue") > 0 else np.nan)
    fcf = ocf - capex if np.isfinite(ocf) and np.isfinite(capex) else (ocf if np.isfinite(ocf) and not np.isfinite(capex) and fin else np.nan)
    nan = np.nan
    H = {
        "revenue fell > 10% YoY": _flag(_g(rev, p("revenue")) < -0.10 if np.isfinite(_g(rev, p("revenue"))) else nan),
        "net loss": _flag(ni < 0 if np.isfinite(ni) else nan),
        "negative operating cash flow": _flag(ocf < 0 if np.isfinite(ocf) else nan, not fin),
        "negative free cash flow": _flag(fcf < 0 if np.isfinite(fcf) else nan, not fin),
        "operating margin down > 5 pts": _flag((om - om_p) < -0.05 if np.isfinite(om) and np.isfinite(om_p) else nan, not fin),
        "leverage (liabilities/equity > 3, or equity/assets < 6% for financials)":
            _flag(((eq <= 0) or (tl / eq > 3)) if not fin and np.isfinite(tl) and np.isfinite(eq)
                  else ((eq / ta < 0.06) if fin and np.isfinite(eq) and np.isfinite(ta) and ta > 0 else nan)),
        "interest coverage < 1.5": _flag((ebit / intx < 1.5) if np.isfinite(ebit) and np.isfinite(intx) and intx > 0 else
                                         (nan if not np.isfinite(ebit) else 0.0 if (np.isfinite(intx) and intx <= 0) else nan),
                                         not fin),
        "current ratio < 1": _flag(ca / cl < 1 if np.isfinite(ca) and np.isfinite(cl) and cl > 0 else nan, not fin),
        "cash runway < 12 months": _flag(((cash / (-ocf / 12)) < 12 if ocf < 0 else False) if np.isfinite(ocf) and (ocf >= 0 or np.isfinite(cash)) else nan, not fin),
    }
    z = nan
    if not fin and all(np.isfinite(x) for x in (ca, cl, ta, re, ebit, eq, tl)) and ta > 0 and tl > 0:
        z = 6.56 * (ca - cl) / ta + 3.26 * re / ta + 6.72 * ebit / ta + 1.05 * eq / tl      # Altman Z'' (1995)
    D = {
        "Altman Z'' < 1.1 (distress zone)": _flag(z < 1.1 if np.isfinite(z) else nan, not fin),
        "losses two years running": _flag((ni < 0 and p("net_income") < 0) if np.isfinite(ni) and np.isfinite(p("net_income")) else nan),
        "negative equity": _flag(eq <= 0 if np.isfinite(eq) else nan),
    }
    gr = [_g(b, a) for a, b in zip(hist[:-1], hist[1:])]
    gr = [x for x in gr if np.isfinite(x)]
    gm, gm_p = (g("gross_profit") / rev if np.isfinite(g("gross_profit")) and np.isfinite(rev) and rev > 0 else nan,
                p("gross_profit") / p("revenue") if np.isfinite(p("gross_profit")) and np.isfinite(p("revenue")) and p("revenue") > 0 else nan)
    B = {
        "volatile revenue (std of YoY growth > 25%)": _flag(np.std(gr, ddof=1) > 0.25 if len(gr) >= 3 else nan),
        "revenue down two years running": _flag((gr[-1] < 0 and gr[-2] < 0) if len(gr) >= 2 else nan),
        "gross margin down > 5 pts": _flag((gm - gm_p) < -0.05 if np.isfinite(gm) and np.isfinite(gm_p) else nan, not fin),
    }
    sh, sh_p, sbc, gw, gw_p = g("shares"), p("shares"), g("sbc"), g("goodwill"), p("goodwill")
    M = {
        "dilution > 10% YoY": _flag(_g(sh, sh_p) > 0.10 if np.isfinite(_g(sh, sh_p)) else nan),
        "stock compensation > 10% of revenue": _flag(sbc / rev > 0.10 if np.isfinite(sbc) and np.isfinite(rev) and rev > 0 else
                                                     (0.0 if not np.isfinite(sbc) and np.isfinite(rev) else nan)),
        "debt up > 50% YoY and > 10% of assets": _flag((_g(debt, p("debt")) > 0.5 and debt / ta > 0.10)
                                                       if np.isfinite(_g(debt, p("debt"))) and np.isfinite(ta) and ta > 0 else nan, not fin),
        "goodwill up > 50% YoY and > 10% of assets (acquisitions)": _flag((_g(gw, gw_p) > 0.5 and gw / ta > 0.10)
                                                       if np.isfinite(_g(gw, gw_p)) and np.isfinite(ta) and ta > 0 else
                                                       (0.0 if not np.isfinite(gw) else nan)),
    }
    return H, D, B, M, z


def subscore(d):
    """100 × (risks + 0.5 × missing) / applicable; NaN if nothing applicable. Also (applicable, available)."""
    vals = [v for v in d.values() if v is not None]
    if not vals:
        return np.nan, 0, 0
    miss = sum(1 for v in vals if isinstance(v, float) and np.isnan(v))
    risk = sum(v for v in vals if not (isinstance(v, float) and np.isnan(v)))
    return 100 * (risk + 0.5 * miss) / len(vals), len(vals), len(vals) - miss


def band(score):
    if not np.isfinite(score):
        return "unknown"
    return next(name for hi, name in BANDS if score < hi)


def event_flags(events, day):
    """events: DataFrame(code, published) for one company. Returns (exceptional reasons, governance flags) as of day."""
    out, gov = [], {}
    if events is None or not len(events):
        return out, {k: 0.0 for k in GOV_EVENTS}
    e = events[pd.to_datetime(events.published) < pd.Timestamp(day)]
    age = (pd.Timestamp(day) - pd.to_datetime(e.published)).dt.days
    for name, (code, win) in EVENT_WINDOWS.items():
        if ((e.code.str.startswith(code)) & (age <= win)).any():
            out.append(name)
    for name, (code, win) in GOV_EVENTS.items():
        gov[name] = float(((e.code.str.startswith(code)) & (age <= win)).any())
    return out, gov


def snapshot_scores(cur, prev, hist, sic, fy_end, day, events=None):
    """Everything the layer knows about one company on `day`, from its latest annual report published before day."""
    fin = is_financial(sic)
    H, D, B, M, z = checks(cur, prev, hist, fin)
    exc, gov = event_flags(events, day)
    M = {**M, **gov}
    ind = industry_flags(sic)
    I = {k: (np.nan if not np.isfinite(v) else v) for k, v in ind.items()}
    parts = {}
    applicable = available = 0
    for name, d in [("health", H), ("distress", D), ("business", B), ("management", M), ("industry", I)]:
        s, a, av = subscore(d)
        parts[name] = s; applicable += a; available += av
    w = {k: WEIGHTS[k] for k in parts if np.isfinite(parts[k])}
    frs = sum(parts[k] * w[k] for k in w) / sum(w.values()) if w else np.nan
    age = (pd.Timestamp(day) - pd.Timestamp(fy_end)).days if fy_end is not None else 10 ** 6
    conf = available / applicable if applicable else 0.0
    if age > STALE_DAYS:
        frs, conf = np.nan, 0.0
    elif age > OLD_DAYS:
        conf *= 0.5
    return dict(frs=frs, band=band(frs), confidence=round(conf, 3), altman_z=z, exceptional=bool(exc),
                exceptional_reasons="; ".join(exc), **{f"score_{k}": v for k, v in parts.items()},
                checks={**H, **D, **B, **M, **I})
