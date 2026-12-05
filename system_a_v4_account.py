# Account variants for System A v4 (run after system_a_v4_us_full.py has filled data_cache/).
# Tests 20/50/100 positions and idle money in cash, SPY, or SPY only when above its 200-day average.
import numpy as np, pandas as pd, io, contextlib
src=open("system_a_v4_us_full.py").read().split("# %% 1. Trade-level")[0]
g={}
with contextlib.redirect_stdout(io.StringIO()): exec(src,g)
S,SPY=g["S"],g["SPY"]
pd.set_option("display.width",220)
spy=SPY.pct_change().fillna(0)
trend=(SPY>SPY.rolling(200).mean()).shift(1).fillna(False)
def account(sig, slots):
    sig=sig[sig.signal>="1999-06-01"].sort_values(["signal","rsi"])
    daily=pd.Series(0.0,index=SPY.index); occ=pd.Series(0.0,index=SPY.index)
    open_until=[]; taken=[]
    for d,grp in sig.groupby("signal"):
        open_until=[x for x in open_until if x>d]
        free=slots-len(open_until)
        for _,r in grp.head(max(free,0)).iterrows():
            if r.filled: open_until.append(r.exit); taken.append(r)
    w=1/slots
    for r in taken:
        dates,path=r.path; daily.loc[dates]+=w*path; occ.loc[dates]+=w
    return daily, occ.clip(upper=1), pd.DataFrame(taken)
def perf(d,a="2000-01-01",b="2100-01-01"):
    d=d[(d.index>=a)&(d.index<=b)]; eq=(1+d).cumprod(); yrs=len(d)/252
    yr=(1+d).groupby(d.index.year).prod()-1
    return dict(CAGR=round((eq.iloc[-1]**(1/yrs)-1)*100,1),Sharpe=round(d.mean()/d.std()*np.sqrt(252),2),
                MaxDD=round((eq/eq.cummax()-1).min()*100,1),worst_year=round(yr.min()*100,1),
                years_up=f"{(yr>0).sum()}/{len(yr)}", eur10k_to=int(10000*eq.iloc[-1]))
res={}; yrs={}
for st in ["RSI only","ANY of 5"]:
    for slots in [20,50,100]:
        d,occ,P=account(S[S.set==st],slots)
        idle=(1-occ).shift(1).fillna(1)
        key=f"{st}, {slots} x {100/slots:g}%"
        res[(key,"cash idle")]=perf(d)|dict(trades_yr=round(len(P[P.signal>='2000'])/26.9),win=round((P.ret>0).mean()*100,1),avg_invested=round(occ.loc['2000':].mean()*100))
        res[(key,"idle in SPY")]=perf(d+idle*spy)
        res[(key,"idle in SPY if SPY>200d")]=perf(d+idle*spy*trend)
        if slots==50:
            for lab,dd in [("cash",d),("SPY",d+idle*spy),("SPYtrend",d+idle*spy*trend)]:
                yrs[f"{st[:3]} 50 {lab}"]=((1+dd).groupby(dd.index.year).prod()-1)*100
res[("SPY buy&hold","")]=perf(spy)
res[("SPY trend only (cash below 200d)","")]=perf(spy*trend)
print(pd.DataFrame(res).T.fillna(""))
Y=pd.DataFrame(yrs); Y["SPY"]=((1+spy).groupby(spy.index.year).prod()-1)*100
print("\nYear by year, 50 positions x 2% (%):"); print(Y.loc[2000:].round(1))
for a,b,lab in [("2000-01-01","2009-12-31","2000-09"),("2010-01-01","2018-12-31","2010-18"),("2019-01-01","2100-01-01","2019-now")]:
    d,occ,P=account(S[S.set=="ANY of 5"],50); idle=(1-occ).shift(1).fillna(1)
    print(lab, "ANY50 SPY-idle:",perf(d+idle*spy,a,b), "| SPY:",perf(spy,a,b))
