import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm
from arch import arch_model
from arch.unitroot import ADF
warnings.filterwarnings("ignore")
exec(open("an4.py").read().split("res=[]")[0])   # reuse reg, placebo, report, ctrl, raw, W, n30
res=[]
M={"AXSB":"AXISBANK","BOB":"BANKBARODA","BOI":"BANKINDIA","CBK":"CANBK","HDFCB":"HDFCBANK","ICICIBC":"ICICIBANK","PNB":"PNB","SBIN":"SBIN","UNBK":"UNIONBANK","KMB":"KOTAKBANK","IDBI":"IDBI","IIB":"INDUSINDBK","YES":"YESBANK","FB":"FEDERALBNK","IDFCFB":"IDFCFIRSTB","RBK":"RBLBANK","BANDHAN":"BANDHANBNK","AUBANK":"AUBANK"}
pr=pickle.load(open("panel_raw.pkl","rb"))
def clean(df):
    c=["30DAY_IMPVOL_90.0%MNY_DF","30DAY_IMPVOL_100.0%MNY_DF","30DAY_IMPVOL_110.0%MNY_DF","30DAY_IMPVOL_95.0%MNY_DF","30DAY_IMPVOL_105.0%MNY_DF"]
    x=df[c].copy(); med=x.rolling(5,center=True,min_periods=3).median(); x=x.where(((x-med).abs()/med)<=0.5)
    flat=(df[c].nunique(axis=1)==1); x[flat]=np.nan; return x
curv={}
for k,v in pr.items():
    if k in M:
        x=clean(v); curv[M[k]]=x.iloc[:,0]+x.iloc[:,2]-2*x.iloc[:,1]
CM=pd.DataFrame(curv).astype(float)
def idxcurv(df):
    x=clean(df); return x.iloc[:,0]+x.iloc[:,2]-2*x.iloc[:,1]
cb=idxcurv(raw["NSEBANK"]); cn=idxcurv(raw["NIFTY"])
cols=[c for c in CM.columns if c in W.columns]; Wb=W[cols].reindex(CM.index); have=CM[cols].notna(); Wc=Wb*have; cov=Wc.sum(axis=1)
wcm=(Wc*CM[cols].fillna(0)).sum(axis=1)/cov.replace(0,np.nan); gapc=(cb.reindex(CM.index).astype(float)-wcm.astype(float)).where(cov>=0.8).loc["2010-01-01":].astype(float)
print("Bloomberg curvature means (vol pts): BN",round(cb.mean(),2),"Nifty",round(cn.mean(),2),"members w-avg",round(wcm.mean(),2),"gap",round(gapc.mean(),2),"gap days",int(gapc.notna().sum()),"BN days",int(cb.notna().sum()))
res.append(report("B2 curvature (BBG): BankNifty minus Nifty",wk(cb-cn)))
res.append(report("B2 curvature (BBG): BankNifty level",wk(cb)))
res.append(report("B2 curvature gap (BBG): index minus members",wk(gapc)))
w=wk(gapc).dropna(); f=sm.OLS(w.values,np.ones(len(w))).fit(cov_type="HAC",cov_kwds={"maxlags":8}); print("mean curvature gap weekly",round(f.params[0],3),"se",round(f.bse[0],3),"weeks",len(w))
# VRP fixed units (iv decimal -> vol points)
I=n30.pivot(index="date",columns="sym",values="iv100")*100
def rvf(p): r=np.log(p).diff(); return np.sqrt((r**2).rolling(21).mean().shift(-21)*252)*100
vb=I["BANKNIFTY"]-rvf(bn).reindex(I.index); vn=I["NIFTY"]-rvf(nf).reindex(I.index)
print("VRP means (vol pts): BN",round(vb.mean(),2),"Nifty",round(vn.mean(),2),"IV means",round(I.BANKNIFTY.mean(),2),round(I.NIFTY.mean(),2),"n",int(vb.notna().sum()))
res.append(report("D2 VRP (NSE iv): BankNifty minus Nifty",wk(vb-vn))); res.append(report("D2 VRP: BankNifty level",wk(vb))); res.append(report("D2 VRP: Nifty level",wk(vn)))
# GARCH
r=lambda p: (np.log(p).diff()*100).dropna()
print("\n== ARCH / GARCH ==")
for nm,p in (("BankNifty",bn),("Nifty",nf)):
    x=r(p).loc["2010-01-01":]
    from statsmodels.stats.diagnostic import het_arch
    lm=het_arch(x-x.mean(),nlags=10); a=ADF(x,lags=5)
    print(nm,"N",len(x),"ADF p",round(a.pvalue,4),"ARCH-LM(10) stat",round(lm[0],1),"p",float(f"{lm[1]:.3g}"),"skew",round(x.skew(),2),"exkurt",round(x.kurt(),2))
    for lab,sl in (("2010-2026",slice("2010","2026")),("pre 2022-11-21..2024-09-30",slice("2022-11-21","2024-09-30")),("post 2024-11-21..2026-12",slice("2024-11-21","2026-12-31"))):
        y=x.loc[sl]
        m=arch_model(y,mean="Constant",vol="GARCH",p=1,o=1,q=1,dist="t").fit(disp="off")
        pa=m.params; pers=pa["alpha[1]"]+pa["beta[1]"]+0.5*pa["gamma[1]"]; uv=np.sqrt(pa["omega"]/(1-pers)*252) if pers<1 else np.nan
        print(f"  GJR-t {lab:30s} N={len(y)} alpha={pa['alpha[1]']:.3f} gamma={pa['gamma[1]']:.3f} beta={pa['beta[1]']:.3f} persist={pers:.3f} uncond vol={uv:.1f}% nu={pa['nu']:.1f} conv={m.convergence_flag}")
pd.DataFrame(res).to_pickle("an5_res.pkl")
