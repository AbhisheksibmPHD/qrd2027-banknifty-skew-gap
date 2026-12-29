import pickle, json, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
src=open("final_all.py").read()
exec(src.split("# ---------- matched-day series ----------")[0].split("exec(open(\"an4.py\")")[0])  # imports only
GP=pickle.load(open("gaps.pkl","rb")); DSX=pickle.load(open("ds.pkl","rb")); Wt=DSX["W"]; NSL=DSX["nse_sl"]; BBS=DSX["bb"]
exec("def hacm"+src.split("def hacm")[1].split("def ols")[0])
exec("def gapx"+src.split("def gapx")[1].split("T=30/365")[0])
exec("def capW"+src.split("def capW")[1].split("W20=")[0])
liq=pickle.load(open("liq.pkl","rb")); nmax=liq["nmax"]; memc=[c for c in NSL.columns if c not in ("BANKNIFTY","NIFTY")]
EQ=(Wt>0).astype(float).div((Wt>0).sum(axis=1),axis=0); rk=Wt.rank(axis=1,ascending=False); W5=Wt.where(rk<=5).fillna(0)
rows=[]
def add(lab,wn,wb):
    r=[lab]
    for w in (wn,wb):
        if w is None: r+=[None,None,None]; continue
        g=w if isinstance(w,pd.Series) else w.gap
        m,se,n,_=hacm(g); r+=[m,se,n]
    rows.append(r)
add("Baseline",gapx(NSL),gapx(BBS))
add("Coverage at least 0.9",gapx(NSL,cov_min=0.9),gapx(BBS,cov_min=0.9))
for c in (0.33,0.25,0.20): add(f"Cap {int(c*100)}%",gapx(NSL,Wuse=capW(Wt,c)),gapx(BBS,Wuse=capW(Wt,c)))
add("Equal weights",gapx(NSL,Wuse=EQ),gapx(BBS,Wuse=EQ))
for thr in (6,10):
    S=NSL.copy(); S[memc]=S[memc].where(nmax.reindex(S.index)[memc]>=thr); add(f"Members with at least {thr} traded strikes",gapx(S),None)
add("Five largest members",gapx(NSL,Wuse=W5,cov_min=0.6),gapx(BBS,Wuse=W5,cov_min=0.6))
add("From February 2011",gapx(NSL).loc["2011-02-01":],gapx(BBS).loc["2011-02-01":])
def wins(w): g=w.gap; return g.clip(g.quantile(.01),g.quantile(.99))
add("Winsorised at 1% and 99%",wins(gapx(NSL)),wins(gapx(BBS)))
med=NSL.rolling(5,center=True,min_periods=3).median(); bad=((NSL-med).abs()>np.maximum(0.5*med.abs(),1.0)); add("NSE median-deviation filter",gapx(NSL.where(~bad)),None)
T=pd.DataFrame(rows,columns=["Check","NSE","NSE se","NSE weeks","BBG","BBG se","BBG weeks"])
print(T.round(3).to_string(index=False))
print("median weekly gap:",round(gapx(NSL).gap.median(),3),round(gapx(BBS).gap.median(),3))
print("NSE filter dropped share of member-days:",round(float(bad.where(NSL.notna()).stack().mean()),3))
T.to_pickle("robust_final.pkl")
