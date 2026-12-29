import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
raw=pickle.load(open("raw.pkl","rb")); ds=pickle.load(open("ds.pkl","rb")); W=ds["W"]
n30=pd.read_pickle("../nse/nse_30d.pkl"); pc=pd.read_pickle("../nse/pcp_daily.pkl")
ANN=pd.Timestamp("2024-10-01"); EFF=pd.Timestamp("2024-11-20")
wk=lambda s: s.resample("W-FRI").mean()
vix=ds["ctrl"]["indiavix"]; bn=raw["NSEBANK"]["PX_LAST"]; nf=raw["NIFTY"]["PX_LAST"]
lr=lambda p: np.log(p).diff()
ctrl=pd.DataFrame({"lnVIX":np.log(wk(vix)),"absret":wk(lr(bn).abs()*100)})
def reg(y,ann,eff,win=104,controls=True,lags=8):
    y=y.dropna(); lo=ann-pd.Timedelta(weeks=win); hi=eff+pd.Timedelta(weeks=win)
    s=y.loc[lo:hi]; s=s[(s.index<=ann)|(s.index>=eff+pd.Timedelta(days=2))]
    X=pd.DataFrame({"post":(s.index>=eff+pd.Timedelta(days=2)).astype(float)},index=s.index)
    if controls: X=X.join(ctrl.reindex(s.index))
    m=pd.concat([s.rename("y"),X],axis=1).dropna(); f=sm.OLS(m.y,sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":lags})
    return f.params["post"],f.bse["post"],f.pvalues["post"],len(m)
def placebo(y,controls=True):
    out=[]
    for t in pd.date_range("2012-07-06","2022-09-30",freq="W-FRI"):
        try: out.append(reg(y,t,t+pd.Timedelta(weeks=7),controls=controls)[0])
        except Exception: pass
    return np.array(out)
def report(name,y):
    b,se,p,n=reg(y,ANN,EFF); pl=placebo(y)
    print(f"{name:44s} N={n:4d} post={b:7.3f} se={se:6.3f} p={p:5.3f} | placebo n={len(pl)} mean={pl.mean():6.3f} sd={pl.std():5.3f} share|pl|>=|act|={np.mean(np.abs(pl)>=abs(b)):5.3f}")
    return dict(series=name,N=n,post=b,se=se,p=p,pl_n=len(pl),pl_sd=pl.std(),pl_share=np.mean(np.abs(pl)>=abs(b)))
res=[]
# A. put-call parity (bps of forward), daily -> weekly
P=pc.pivot(index="date",columns="sym",values=["pcp_abs","pcp_signed"])
for k in ("pcp_abs","pcp_signed"):
    d=(P[k]["BANKNIFTY"]-P[k]["NIFTY"]); res.append(report(f"A {k}: BankNifty minus Nifty",wk(d)))
    res.append(report(f"A {k}: BankNifty level",wk(P[k]["BANKNIFTY"]))); res.append(report(f"A {k}: Nifty level",wk(P[k]["NIFTY"])))
# B. smile curvature (iv90+iv110-2*iv100), 30d, NSE
n30["curv"]=n30.iv90+n30.iv110-2*n30.iv100
C=n30.pivot(index="date",columns="sym",values="curv"); I=n30.pivot(index="date",columns="sym",values="iv100")
res.append(report("B curvature: BankNifty minus Nifty",wk(C["BANKNIFTY"]-C["NIFTY"])))
res.append(report("B curvature: BankNifty level",wk(C["BANKNIFTY"])))
mem=[c for c in W.columns if c in C.columns and c not in ("BANKNIFTY","NIFTY")]
def wavg(S,cov_min=0.8):
    S=S[mem]; Wb=W[mem].reindex(S.index); have=S.notna(); Wc=Wb*have; cov=Wc.sum(axis=1); return (Wc*S.fillna(0)).sum(axis=1)/cov.replace(0,np.nan), cov
wc,cv=wavg(C); gapc=(C["BANKNIFTY"]-wc).where(cv>=0.8)
res.append(report("B curvature gap (index minus members)",wk(gapc)))
print("curvature means: BN",round(C.BANKNIFTY.mean(),2),"N",round(C.NIFTY.mean(),2),"members w-avg",round(wc.mean(),2),"gap",round(gapc.mean(),2),"days",int(gapc.notna().sum()))
# C. implied correlation of Bank Nifty from members' ATM IV (spike-filtered)
Is=I[mem].copy(); med=Is.rolling(5,center=True,min_periods=3).median(); Is=Is.where(((Is-med).abs()/med)<=0.5)
Wb=W[mem].reindex(Is.index); have=Is.notna(); Wc=Wb*have; cov=Wc.sum(axis=1); Wn=Wc.div(cov.replace(0,np.nan),axis=0)
s=Is.fillna(0)/100; a=(Wn*s).sum(axis=1)**2; b=(Wn**2*s**2).sum(axis=1); sig=I["BANKNIFTY"]/100
rho=((sig**2-b)/(a-b)).where(cov>=0.8)
rho=rho.where((rho>-0.5)&(rho<1.5)); print("implied corr days",int(rho.notna().sum()),"mean",round(rho.mean(),3),"min",round(rho.min(),3),"max",round(rho.max(),3),"share>1",round((((sig**2-b)/(a-b)).where(cov>=0.8)>1).mean(),3))
res.append(report("C implied correlation (BankNifty vs members)",wk(rho.loc["2010-01-01":])))
# D. variance risk premium (vol points): IV100 30d minus forward 21d realised vol
def rvf(p): r=lr(p); return np.sqrt((r**2).rolling(21).mean().shift(-21)*252)*100
vb=I["BANKNIFTY"]-rvf(bn).reindex(I.index); vn=I["NIFTY"]-rvf(nf).reindex(I.index)
res.append(report("D VRP: BankNifty minus Nifty",wk(vb-vn))); res.append(report("D VRP: BankNifty level",wk(vb)))
print("VRP means: BN",round(vb.mean(),2),"N",round(vn.mean(),2))
pd.DataFrame(res).to_pickle("an4_res.pkl")
pickle.dump(dict(rho=rho,gapc=gapc,C=C,I=I),open("an4_series.pkl","wb"))
