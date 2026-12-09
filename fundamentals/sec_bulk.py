"""Point-in-time fundamentals from the SEC's free bulk files (no paid provider, no per-company API calls).

  companyfacts.zip  every XBRL fact filed since 2009 with its filing date (financial statements)
  submissions.zip   every company's filing history: forms, dates, 8-K item numbers, names, SIC, current tickers

The SEC requires a contact in the User-Agent: read from SEC_USER_AGENT (never written to the repository).
Outputs (data_cache/, git-ignored): sec_annual.pkl (cik, metric, period_end, published, value, form, source),
sec_events.pkl (cik, code, published), sec_companies.pkl (cik, name, former names, tickers, sic, first/last filing).

Point-in-time rules: a fact's publication date is its 'filed' date; for every (company, metric, fiscal-year end)
only the FIRST filed value is kept, so a later restatement can never leak backwards into an earlier date.
Annual flows = 10-K / 10-K/A / 10-KT facts whose period is 330–400 days; balance-sheet items = instants at that end.
"""
import io, os, sys, json, time, zipfile
import numpy as np, pandas as pd, requests

URLS = {"companyfacts": "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
        "submissions": "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"}
TAGS = {   # metric → us-gaap tags in priority order (first one present for that period wins)
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet", "InterestAndDividendIncomeOperating"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "operating_income": ["OperatingIncomeLoss"],
    "interest_expense": ["InterestExpense", "InterestExpenseDebt"],
    "gross_profit": ["GrossProfit"],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "assets": ["Assets"], "liabilities": ["Liabilities"], "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "current_assets": ["AssetsCurrent"], "current_liabilities": ["LiabilitiesCurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"],
    "retained_earnings": ["RetainedEarningsAccumulatedDeficit"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent", "DebtInstrumentCarryingAmount"],
    "goodwill": ["Goodwill"],
    "shares": ["CommonStockSharesOutstanding"],
}
FLOWS = {"revenue", "net_income", "ocf", "capex", "operating_income", "interest_expense", "gross_profit", "sbc"}
ANNUAL_FORMS = {"10-K", "10-K/A", "10-KT", "10-K405"}
NT_FORMS = {"NT 10-K", "NT 10-Q", "NT 10-K/A", "NT 10-Q/A"}


def download(name, out_dir="data_cache"):
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        sys.exit("set SEC_USER_AGENT ('name email', the SEC's required contact) — e.g. as a GitHub Actions secret")
    path = f"{out_dir}/sec_{name}.zip"
    if os.path.exists(path) and os.path.getsize(path) > 1e8:
        return path
    os.makedirs(out_dir, exist_ok=True)
    for k in range(5):
        try:
            with requests.get(URLS[name], headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            return path
        except requests.RequestException as e:
            print(f"download {name} failed ({e}); retry {k + 1}", flush=True); time.sleep(30 * (k + 1))
    raise RuntimeError(f"could not download {name}")


def parse_company_facts(js):
    """One companyfacts JSON → rows (cik, metric, period_end, published, value, form, source tag)."""
    cik = int(js.get("cik", 0)); g = js.get("facts", {}).get("us-gaap", {})
    rows = []
    for metric, tags in TAGS.items():
        seen = {}
        for pri, tag in enumerate(tags):
            units = g.get(tag, {}).get("units", {})
            for unit, facts in units.items():
                if (metric == "shares") != (unit == "shares"):
                    continue
                for f in facts:
                    if f.get("form") not in ANNUAL_FORMS or "filed" not in f or "end" not in f:
                        continue
                    if metric in FLOWS:
                        if "start" not in f:
                            continue
                        dur = (pd.Timestamp(f["end"]) - pd.Timestamp(f["start"])).days
                        if not 330 <= dur <= 400:
                            continue
                    elif "start" in f:
                        continue
                    key = f["end"]
                    cand = (pri, f["filed"], float(f["val"]), f["form"], tag)
                    old = seen.get(key)
                    # first filed wins (point in time); among the same filing date, the higher-priority tag
                    if old is None or (cand[1], cand[0]) < (old[1], old[0]):
                        seen[key] = cand
        rows += [(cik, metric, end, v[1], v[2], v[3], v[4]) for end, v in seen.items()]
    return rows


def build_annual(zip_path, out="data_cache/sec_annual.pkl"):
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".json")]
        for i, n in enumerate(names):
            try:
                rows += parse_company_facts(json.loads(z.read(n)))
            except (ValueError, KeyError, TypeError):
                continue
            if i % 2000 == 0:
                print(f"  companyfacts {i:,}/{len(names):,} files, {len(rows):,} facts", flush=True)
    df = pd.DataFrame(rows, columns=["cik", "metric", "period_end", "published", "value", "form", "source"])
    df["period_end"] = pd.to_datetime(df.period_end); df["published"] = pd.to_datetime(df.published)
    df = df[df.published >= df.period_end]
    df.to_pickle(out); print(f"annual facts: {len(df):,} rows, {df.cik.nunique():,} companies → {out}", flush=True)
    return df


def _filings_rows(cik, block):
    forms, dates, items = block.get("form", []), block.get("filingDate", []), block.get("items", [""] * len(block.get("form", [])))
    out = []
    for f, d, it in zip(forms, dates, items):
        if f == "8-K":
            for code in str(it or "").split(","):
                code = code.strip()
                if code:
                    out.append((cik, f"8-K:{code}", d))
        elif f in NT_FORMS:
            out.append((cik, "NT", d))
        elif f in ANNUAL_FORMS or f in ("10-Q", "10-Q/A"):
            out.append((cik, f"FILING:{f}", d))
    return out


def build_submissions(zip_path, out_events="data_cache/sec_events.pkl", out_comp="data_cache/sec_companies.pkl"):
    ev, comp, extra = [], [], {}
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".json")]
        for i, n in enumerate(names):
            try:
                js = json.loads(z.read(n))
            except ValueError:
                continue
            if "-submissions-" in n:                       # older filings of a company, in extra files
                cik = int(n.split("CIK")[1][:10]); ev += _filings_rows(cik, js)
                continue
            cik = int(js.get("cik", 0))
            ev += _filings_rows(cik, js.get("filings", {}).get("recent", {}))
            sic = js.get("sic"); sic = float(sic) if str(sic).strip().isdigit() else np.nan
            former = [(f.get("name", ""), f.get("from", ""), f.get("to", "")) for f in js.get("formerNames", [])]
            comp.append(dict(cik=cik, name=js.get("name", ""), former=former, tickers=list(js.get("tickers", []) or []),
                             exchanges=list(js.get("exchanges", []) or []), sic=sic))
            if i % 50000 == 0:
                print(f"  submissions {i:,}/{len(names):,}", flush=True)
    E = pd.DataFrame(ev, columns=["cik", "code", "published"]).drop_duplicates()
    E["published"] = pd.to_datetime(E.published, errors="coerce"); E = E.dropna()
    span = E[E.code.str.startswith("FILING:")].groupby("cik").published.agg(["min", "max"]).rename(columns={"min": "first_filing", "max": "last_filing"})
    C = pd.DataFrame(comp).set_index("cik").join(span, how="left").reset_index()
    E[~E.code.str.startswith("FILING:")].to_pickle(out_events); C.to_pickle(out_comp)
    print(f"events: {len(E):,}; companies: {len(C):,}", flush=True)
    return E, C


if __name__ == "__main__":
    build_annual(download("companyfacts"))
    build_submissions(download("submissions"))
