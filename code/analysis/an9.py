import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
d=pickle.load(open("ds.pkl","rb")); W=d["W"]
def gap_alt(skew,mode="float",cov_min=0.8,cap=None):
    cols=[c for c in W.columns if c in skew.columns]; S=skew[cols]; have=S.notna(); Wb=W[cols].copy()
    if mode=="equal": Wb=(W[cols]>0).astype(float); Wb=Wb.div(Wb.sum(axis=1),axis=0)
    if cap:
        A=Wb.values.copy()
        for _ in range(50):
            over=A>cap+1e-12
            if not over.any(): break
            ex=np.where(over,A-cap,0).sum(axis=1,keepdims=True); A=np.where(over,cap,A); room=np.where(A<cap-1e-12,A,0); tot=room.sum(axis=1,keepdims=True); A=A+np.where(tot>0,room/np.where(tot>0,tot,1)*ex,0)
        Wb=pd.DataFrame(A,index=Wb.index,columns=Wb.columns)
    Wc=Wb*have; cov=Wc.sum(axis=1); wavg=(Wc*S.fillna(0)).sum(axis=1)/cov.replace(0,np.nan)
    return (skew["BANKNIFTY"]-wavg).where(cov>=cov_min).loc["2010-01-01":]
rows=[]
for meas,sk in (("NSE slope",d["nse_sl"]),("Bloomberg 90-100",d["bb"])):
    for lab,kw in (("uncapped float (baseline)",{}),("cap 33%",dict(cap=.33)),("cap 25%",dict(cap=.25)),("cap 20%",dict(cap=.20)),("equal weights",dict(mode="equal"))):
        g=gap_alt(sk,**kw); w=g.resample("W-FRI").mean().dropna(); f=sm.OLS(w.values,np.ones(len(w))).fit(cov_type="HAC",cov_kwds={"maxlags":8})
        rows.append((meas,lab,len(w),round(f.params[0],3),round(f.bse[0],3)))
r=pd.DataFrame(rows,columns=["Measure","Weights","Weeks","Mean gap","HAC se"]); print(r.to_string(index=False)); r.to_pickle("an9_res.pkl")
# top weights under cap 20% at last date, for comparison with factsheet
cols=list(W.columns); A=W.dropna(how="all").iloc[-1][cols].values.copy()
for _ in range(50):
    over=A>.20+1e-12
    if not over.any(): break
    ex=(A[over]-.20).sum(); A[over]=.20; room=np.where(A<.20-1e-12,A,0); A=A+room/room.sum()*ex
print((pd.Series(A,index=cols).sort_values(ascending=False).head(6)*100).round(1).to_dict())
