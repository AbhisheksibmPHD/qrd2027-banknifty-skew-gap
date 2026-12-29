import pickle, warnings, pandas as pd, numpy as np, statsmodels.api as sm
warnings.filterwarnings("ignore")
d=pickle.load(open("ds.pkl","rb")); gaps=pickle.load(open("gaps.pkl","rb")); ctrl=d["ctrl"]; W=d["W"]
raw=pickle.load(open("raw.pkl","rb"))
wk=lambda s: s.resample("W-FRI").mean()
vix=wk(ctrl["indiavix"]); bnpx=raw["NSEBANK"]["PX_LAST"]; wret=np.log(bnpx.resample("W-FRI").last()).diff()*100
ret4=np.log(bnpx.resample("W-FRI").last()).diff(4)*100
def hac(y,X,lags=8):
    m=pd.concat([y.rename("y"),X],axis=1).dropna(); return sm.OLS(m["y"],sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":lags}),len(m)
print("== 1. What moves the gap (weekly, HAC 8 lags) ==")
for meas in ("NSE_slope","BBG_90_100"):
    r=gaps[meas]; g=wk(r.gap)
    X=pd.DataFrame({"lnVIX":np.log(vix),"BN weekly return (%)":wret,"BN 4-week return (%)":ret4}).reindex(g.index)
    f,n=hac(g,X)
    print(meas,"N",n,"R2",round(f.rsquared,3)); print(pd.DataFrame({"coef":f.params.round(3),"se":f.bse.round(3),"t":f.tvalues.round(2),"p":f.pvalues.round(3)}).to_string())
print("\n== 2. Weekly lead-lag: change in BN skew vs change in weighted member skew (HAC Wald on lags) ==")
for meas in ("NSE_slope","BBG_90_100"):
    r=gaps[meas]; w=pd.DataFrame({"idx":wk(r.idx),"wavg":wk(r.wavg)}).dropna()
    D=w.diff().dropna()
    for L in (1,2,4):
        out=[]
        for y,x in (("idx","wavg"),("wavg","idx")):
            Z=pd.DataFrame({f"{y}_l{k}":D[y].shift(k) for k in range(1,L+1)}); Z2=pd.DataFrame({f"{x}_l{k}":D[x].shift(k) for k in range(1,L+1)})
            m=pd.concat([D[y].rename("y"),Z,Z2],axis=1).dropna(); f=sm.OLS(m["y"],sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":4})
            names=list(Z2.columns); R=np.zeros((L,len(f.params))); 
            for i,nm in enumerate(names): R[i,list(f.params.index).index(nm)]=1
            wt=f.wald_test(R,scalar=True); out.append((f"{x} -> {y}",float(wt.statistic),float(wt.pvalue),len(m)))
        print(meas,"lags",L,"|"," | ".join(f"{a}: chi2 {b:.2f} p {c:.3f} (N {n})" for a,b,c,n in out))
print("\n== 3. Robustness of the mean gap to weight rule and coverage rule ==")
def gap_alt(skew,mode,cov_min=0.8,cap=None):
    cols=[c for c in W.columns if c in skew.columns]; S=skew[cols]; have=S.notna()
    Wb=W[cols].copy()
    if mode=="equal": Wb=(W[cols]>0).astype(float); Wb=Wb.div(Wb.sum(axis=1),axis=0)
    if cap:
        A=Wb.values.copy()
        for _ in range(20):
            over=A>cap; 
            if not over.any(): break
            ex=np.where(over,A-cap,0).sum(axis=1,keepdims=True); A=np.where(over,cap,A); room=np.where(A<cap,A,0); tot=room.sum(axis=1,keepdims=True); A=A+np.where(tot>0,room/np.where(tot>0,tot,1)*ex,0)
        Wb=pd.DataFrame(A,index=Wb.index,columns=Wb.columns)
    Wc=Wb*have; cov=Wc.sum(axis=1); wavg=(Wc*S.fillna(0)).sum(axis=1)/cov.replace(0,np.nan)
    g=(skew["BANKNIFTY"]-wavg).where(cov>=cov_min); return g.loc["2010-01-01":]
rows=[]
for meas,sk in (("NSE_slope",d["nse_sl"]),("BBG_90_100",d["bb"])):
    for lab,kw in (("float-cap weights, cov>=0.8 (baseline)",dict(mode="float")),("cov>=0.9",dict(mode="float",cov_min=0.9)),("weights capped at 33%",dict(mode="float",cap=0.33)),("equal weights",dict(mode="equal"))):
        g=gap_alt(sk,**kw); w=g.resample("W-FRI").mean().dropna(); f=sm.OLS(w.values,np.ones(len(w))).fit(cov_type="HAC",cov_kwds={"maxlags":8})
        rows.append((meas,lab,len(w),round(f.params[0],3),round(f.bse[0],3)))
print(pd.DataFrame(rows,columns=["measure","rule","weeks","mean gap","HAC se"]).to_string(index=False))
print("\n== 4. Do the two measures agree on the gap? (weekly) ==")
a=wk(gaps["NSE_slope"].gap); b=wk(gaps["BBG_90_100"].gap); j=pd.concat([a,b],axis=1,keys=["nse","bbg"]).dropna()
print("weeks",len(j),"corr level",round(j.nse.corr(j.bbg),3),"corr change",round(j.nse.diff().corr(j.bbg.diff()),3))
