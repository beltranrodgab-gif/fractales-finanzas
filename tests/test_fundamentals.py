"""Fundamental Intelligence Layer: scoring, point-in-time parsing and the integration layer's guarantees."""
import numpy as np, pandas as pd
from fundamentals import scoring as SC, integration as IG, sec_bulk as SB, schema
from fundamentals.experiment import snapshot_at, a_account, norm

HEALTHY = dict(revenue=1100, net_income=120, ocf=160, capex=40, operating_income=150, interest_expense=10, gross_profit=500,
               sbc=10, assets=2000, liabilities=900, equity=1100, current_assets=800, current_liabilities=400, cash=300,
               retained_earnings=700, debt=300, goodwill=100, shares=100)
HEALTHY_P = {**HEALTHY, "revenue": 1000, "net_income": 100, "operating_income": 130, "gross_profit": 450, "shares": 99, "debt": 290, "goodwill": 100}
SICK = dict(revenue=600, net_income=-150, ocf=-80, capex=20, operating_income=-120, interest_expense=40, gross_profit=100,
            sbc=90, assets=900, liabilities=1000, equity=-100, current_assets=150, current_liabilities=300, cash=40,
            retained_earnings=-800, debt=700, goodwill=50, shares=150)
SICK_P = {**SICK, "revenue": 800, "net_income": -60, "operating_income": -20, "gross_profit": 200, "shares": 100, "debt": 400}


def snap(cur, prev, sic=3571, fy="2020-12-31", day="2021-03-15", events=None):
    return SC.snapshot_scores(cur, prev, [800, 900, 1000, cur.get("revenue", np.nan)], sic, pd.Timestamp(fy), pd.Timestamp(day), events)


def test_healthy_low_sick_high():
    h, s = snap(HEALTHY, HEALTHY_P), snap(SICK, SICK_P)
    assert h["frs"] < 30 and h["band"] in ("very low", "low")
    assert s["frs"] >= 60 and s["band"] in ("high", "critical")
    assert 0 <= h["frs"] <= 100 and 0 <= s["frs"] <= 100


def test_missing_data_never_looks_healthy():
    full, empty = snap(HEALTHY, HEALTHY_P), snap({}, {})
    assert empty["frs"] > full["frs"] and empty["confidence"] < 0.3
    adj = IG.adjust(0.05, fundamental=empty, enabled=True, allow_positive=True)
    assert adj.size <= 0.05                       # never a positive adjustment from missing data


def test_bank_checks_not_applicable_not_missing():
    bank = dict(revenue=500, net_income=60, assets=10_000, equity=900, shares=50)
    s = SC.snapshot_scores(bank, {**bank, "revenue": 480}, [450, 480, 500], 6022, pd.Timestamp("2020-12-31"), pd.Timestamp("2021-03-01"))
    assert s["confidence"] > 0.5                  # current ratio, Altman etc. are skipped for banks, not counted missing


def test_stale_report_is_unknown():
    s = snap(HEALTHY, HEALTHY_P, fy="2018-12-31", day="2021-03-15")
    assert not np.isfinite(s["frs"]) and s["band"] == "unknown" and s["confidence"] == 0


def test_exceptional_events_and_windows():
    ev = pd.DataFrame(dict(code=["8-K:4.02", "8-K:4.01", "NT"], published=pd.to_datetime(["2021-01-10", "2021-02-01", "2019-01-01"])))
    s = snap(HEALTHY, HEALTHY_P, events=ev, day="2021-03-15")
    assert s["exceptional"] and "non-reliance" in s["exceptional_reasons"] and "late filing" not in s["exceptional_reasons"]
    s2 = snap(HEALTHY, HEALTHY_P, events=ev, day="2021-01-10")       # same-day filing not yet known
    assert not s2["exceptional"]


def test_integration_guarantees():
    s = snap(SICK, SICK_P)
    assert IG.adjust(0.05, fundamental=s).size == 0.05                                  # disabled by default
    assert IG.adjust(0.05, fundamental=None, enabled=True).size == 0.05                  # no record → neutral
    d = IG.adjust(0.05, fundamental=s, enabled=True)
    assert np.isclose(d.multiplier, 1 + IG.ADJ[s["band"]]) and d.size < 0.05
    good = snap(HEALTHY, HEALTHY_P)
    assert IG.adjust(0.05, fundamental=good, enabled=True).size == 0.05                  # no positive unless allowed
    exc = {**good, "exceptional": True, "exceptional_reasons": "x"}
    assert IG.adjust(0.05, fundamental=exc, enabled=True).size == 0.0


def test_sec_parse_first_filed_wins_and_annual_only():
    js = {"cik": 1, "facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [
            dict(start="2019-01-01", end="2019-12-31", val=100, form="10-K", filed="2020-02-20"),
            dict(start="2019-01-01", end="2019-12-31", val=90, form="10-K/A", filed="2020-08-01"),    # restatement: ignored
            dict(start="2019-10-01", end="2019-12-31", val=30, form="10-K", filed="2020-02-20"),     # quarter: ignored
            dict(start="2020-01-01", end="2020-03-31", val=25, form="10-Q", filed="2020-05-01")]}},  # 10-Q: ignored
        "Assets": {"units": {"USD": [dict(end="2019-12-31", val=500, form="10-K", filed="2020-02-20")]}}}}}
    rows = pd.DataFrame(SB.parse_company_facts(js), columns=["cik", "metric", "period_end", "published", "value", "form", "source"])
    rev = rows[rows.metric == "revenue"]
    assert len(rev) == 1 and rev.value.iloc[0] == 100 and rev.published.iloc[0] == "2020-02-20"
    assert rows[rows.metric == "assets"].value.iloc[0] == 500


def test_snapshot_uses_only_published_before_day():
    g = pd.DataFrame(dict(cik=1, metric=["revenue", "net_income", "revenue", "net_income"], value=[100, 10, 50, -40],
                          period_end=pd.to_datetime(["2019-12-31", "2019-12-31", "2020-12-31", "2020-12-31"]),
                          published=pd.to_datetime(["2020-02-20", "2020-02-20", "2021-02-20", "2021-02-20"])))
    before = snapshot_at(g, None, 3571, pd.Timestamp("2021-02-20"))       # 2020 report filed that day: not yet known
    after = snapshot_at(g, None, 3571, pd.Timestamp("2021-02-22"))
    assert before["frs"] < after["frs"]


def test_schema_validate_and_as_of():
    st = pd.DataFrame(dict(cik=[1, 1], ticker="X", metric="revenue", value=[1.0, 2.0], period_end=["2019-12-31", "2020-12-31"],
                           published=["2020-02-01", "2021-02-01"], retrieved="2026-12-09", source="sec", reliability=1.0, confidence=1.0))
    assert schema.validate(st)
    assert len(schema.as_of(st, 1, "2021-02-01")) == 1 and len(schema.as_of(st, 1, "2021-02-02")) == 2


def test_a_account_skip_frees_slot():
    dates = pd.bdate_range("2020-01-01", periods=30)
    path = (pd.DatetimeIndex(dates[1:3]), np.array([0.01, 0.01]))
    S = pd.DataFrame(dict(ticker=["A", "B"], signal=[dates[0]] * 2, rsi=[1.0, 2.0], filled=True, exit=[dates[2]] * 2,
                          ret=[0.02, 0.02], path=[path, path]))
    r1, _, t1 = a_account(S, {0: 1.0, 1: 1.0}, dates, pd.Series(dtype=str), slots=1)
    r0, _, t0 = a_account(S, {0: 0.0, 1: 1.0}, dates, pd.Series(dtype=str), slots=1)
    assert [i for i, _ in t1] == [0] and [i for i, _ in t0] == [1]


def test_norm_names():
    assert norm("Bed Bath & Beyond Inc.") == norm("BED BATH AND BEYOND INC")
