"""Download SEC data for trials 60–61 (insider buying, earnings dates) into data_cache/ (git-ignored).

The SEC requires a contact in the User-Agent of every automated request. It is read from the environment
variable SEC_USER_AGENT ("name-or-project email"); it is never written into the repository.

  SEC_USER_AGENT="project contact@example.com" PYTHONPATH=. python sec_data.py
"""
import io, os, re, sys, time, json, zipfile, glob
import numpy as np, pandas as pd, requests

UA = os.environ.get("SEC_USER_AGENT")
if not UA:
    sys.exit("set SEC_USER_AGENT to 'name email' (the SEC's required contact)")
S = requests.Session(); S.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
_last = [0.0]

def get(url, tries=5):
    for k in range(tries):
        wait = 0.13 - (time.time() - _last[0])            # ≤ ~8 requests a second (SEC limit: 10)
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = S.get(url, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return None

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def insider_buys(out="data_cache/sec_insider_buys.pkl"):
    """Open-market purchases (Form 4, code P, acquired) by officers or directors, 2006 Q1 → now."""
    page = get("https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets").text
    links = sorted(set(re.findall(r'href="([^"]*_form345\.zip)"', page)))
    rows = []
    for i, l in enumerate(links):
        r = get("https://www.sec.gov" + l)
        if r is None:
            log(f"missing {l}"); continue
        z = zipfile.ZipFile(io.BytesIO(r.content))
        rd = lambda n, cols: pd.read_csv(z.open(n), sep="\t", usecols=cols, dtype=str, quoting=3, on_bad_lines="skip")
        sub = rd("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL"])
        own = rd("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
        tr = rd("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_ACQUIRED_DISP_CD", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
        tr = tr[(tr.TRANS_CODE == "P") & (tr.TRANS_ACQUIRED_DISP_CD == "A")].copy()
        tr["value"] = pd.to_numeric(tr.TRANS_SHARES, errors="coerce") * pd.to_numeric(tr.TRANS_PRICEPERSHARE, errors="coerce")
        tr = tr.groupby("ACCESSION_NUMBER", as_index=False).value.sum()
        own = own[own.RPTOWNER_RELATIONSHIP.fillna("").str.contains("Director|Officer")]
        own = own.groupby("ACCESSION_NUMBER", as_index=False).RPTOWNERCIK.first()
        sub = sub[sub.DOCUMENT_TYPE.isin(["4", "4/A"])]
        m = tr.merge(own, on="ACCESSION_NUMBER").merge(sub, on="ACCESSION_NUMBER")
        rows.append(m)
        log(f"{i + 1}/{len(links)} {l.split('/')[-1]}: {len(m):,} purchase filings")
    df = pd.concat(rows, ignore_index=True).drop_duplicates("ACCESSION_NUMBER")
    df["filing_date"] = pd.to_datetime(df.FILING_DATE, format="%d-%b-%Y", errors="coerce")
    df["cik"] = pd.to_numeric(df.ISSUERCIK, errors="coerce")
    df = df.rename(columns={"RPTOWNERCIK": "owner", "ISSUERTRADINGSYMBOL": "symbol"})[
        ["cik", "symbol", "filing_date", "owner", "value", "DOCUMENT_TYPE"]].dropna(subset=["cik", "filing_date"])
    df.to_pickle(out); log(f"saved {len(df):,} rows → {out}")

def ticker_ciks(tickers, out="data_cache/sec_tickers.pkl"):
    j = get("https://www.sec.gov/files/company_tickers.json").json()
    norm = lambda t: str(t).upper().replace(".", "-")
    m = {norm(v["ticker"]): int(v["cik_str"]) for v in j.values()}
    res = {t: m.get(norm(t)) for t in tickers}
    pd.Series(res).to_pickle(out)
    return res

def earnings_8k(tickers, out="data_cache/sec_8k_202.pkl"):
    """8-K filings with item 2.02 (results of operations) for every cached stock, 2004 → now."""
    t2c = ticker_ciks(tickers)
    ciks = sorted({c for c in t2c.values() if c})
    log(f"{sum(c is not None for c in t2c.values()):,} of {len(tickers):,} tickers have a CIK; {len(ciks):,} companies")
    rows = []
    def take(block, cik):
        f = block.get("form", []); it = block.get("items", [""] * len(f))
        for i, form in enumerate(f):
            if form == "8-K" and "2.02" in (it[i] or ""):
                rows.append((cik, block["filingDate"][i], block["acceptanceDateTime"][i]))
    for n, cik in enumerate(ciks):
        r = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
        if r is None:
            continue
        d = r.json(); take(d["filings"]["recent"], cik)
        for f in d["filings"].get("files", []):
            if f.get("filingTo", "9999") >= "2004-06-01":
                r2 = get(f"https://data.sec.gov/submissions/{f['name']}")
                if r2 is not None:
                    take(r2.json(), cik)
        if (n + 1) % 250 == 0:
            log(f"{n + 1:,}/{len(ciks):,} companies, {len(rows):,} earnings 8-Ks")
    df = pd.DataFrame(rows, columns=["cik", "filing_date", "accepted"]).drop_duplicates()
    df["filing_date"] = pd.to_datetime(df.filing_date)
    df["accepted"] = pd.to_datetime(df.accepted, utc=True, errors="coerce").dt.tz_convert("America/New_York")
    df.to_pickle(out); log(f"saved {len(df):,} rows → {out}")

if __name__ == "__main__":
    what = sys.argv[1:] or ["insiders", "earnings"]
    if "insiders" in what:
        insider_buys()
    if "earnings" in what:
        tickers = []
        for f in sorted(glob.glob("data_cache/fund2_*.pkl")):
            tickers += list(pd.read_pickle(f)[1].keys())
        earnings_8k(sorted(set(tickers)))
    log("done")
