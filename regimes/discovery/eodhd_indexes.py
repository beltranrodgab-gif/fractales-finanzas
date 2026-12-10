"""EODHD official indexes and foreign volatility indexes (TRIALS row 107, amendment I). Run on GitHub Actions.

  EODHD_MODE=list   python -m regimes.discovery.eodhd_indexes   # 1 call: candidate index codes (names only, no prices)
  EODHD_MODE=fetch  python -m regimes.discovery.eodhd_indexes   # history of the codes fixed in PICK (amendment I)
"""
import os, json, urllib.request, urllib.parse
import pandas as pd

KEY = os.environ.get("EODHD_API_KEY", "")
MODE = os.environ.get("EODHD_MODE", "list")
UA = {"User-Agent": "Mozilla/5.0 (research terminal)"}
WORDS = {"Argentina": ["merval", "argentin"], "Poland": ["wig"], "Saudi Arabia": ["tadawul", "tasi", "saudi"],
         "Thailand": ["set index", "set50", "thai"], "Belgium": ["bel 20", "bel20", "belgi"], "Chile": ["ipsa", "chile"],
         "Austria": ["atx", "austria"], "Finland": ["omx helsinki", "omxh", "finland"], "Denmark": ["omx copenhagen", "omxc"],
         "South Africa": ["jse", "south africa", "top 40"],
         "vol:Europe": ["vstoxx", "v2tx"], "vol:Hong Kong": ["vhsi", "hang seng volatility"],
         "vol:Japan": ["nikkei volatility", "jniv", "vxj"], "vol:Germany": ["vdax"], "vol:Korea": ["vkospi"],
         "vol:Australia": ["a-vix", "s&p/asx 200 vix", "xvi"], "vol:India": ["india vix"]}
PICK = {   # amendment I: fixed after the list step (names only), before any history was fetched
    "Poland": "WIG", "Saudi Arabia": "TASI", "Thailand": "SET", "Belgium": "BEL20", "Chile": "SPIPSA",
    "Austria": "ATX", "Finland": "OMXH", "Denmark": "OMXCPI", "Argentina": "MERV",
    "vol:Euro area": "V2TX", "vol:Germany": "V1X", "vol:Hong Kong": "VHSI", "vol:Japan": "JNIV",
    "vol:Australia": "AXVI", "vol:India": "INDIAVIX"}


def api(path, **p):
    q = urllib.parse.urlencode(dict(p, api_token=KEY, fmt="json"))
    return json.loads(urllib.request.urlopen(urllib.request.Request(f"https://eodhd.com/api/{path}?{q}", headers=UA), timeout=120).read())


def main():
    os.makedirs("out", exist_ok=True)
    if MODE == "list":
        L = pd.DataFrame(api("exchange-symbol-list/INDX"))
        L.to_csv("out/eodhd_index_list.csv", index=False)
        print(f"{len(L)} index codes")
        for k, ws in WORDS.items():
            m = L[L.Name.str.lower().str.contains("|".join(ws), regex=True, na=False) |
                  L.Code.str.lower().str.contains("|".join(w.replace(" ", "") for w in ws), regex=True, na=False)]
            print(f"\n== {k}: {len(m)} candidates"); print(m[["Code", "Name", "Country"]].head(15).to_string(index=False))
        return
    out = {}
    for k, code in PICK.items():
        h = pd.DataFrame(api(f"eod/{code}.INDX", **{"from": "1980-01-01"}))
        if len(h):
            s = h.set_index(pd.to_datetime(h.date))["close"].astype(float); out[k] = s
            print(f"{k:16s} {code:12s} {s.index.min().date()} → {s.index.max().date()} {len(s)} days")
        else:
            print(f"{k:16s} {code:12s} no data")
    os.makedirs("data/regimes", exist_ok=True)
    pd.to_pickle(pd.DataFrame(out), "data/regimes/eodhd_indexes.pkl.xz")


if __name__ == "__main__":
    main()
