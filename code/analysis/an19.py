import pickle, sys, warnings, numpy as np, pandas as pd, statsmodels.api as sm, glob
warnings.filterwarnings("ignore"); sys.path.insert(0,"../../code/nse"); from agg import agg
add={"CORPBANK":"CRPBK","ORIENTBANK":"OBC","SYNDIBANK":"SNDB"}
parts=[]
for f in sorted(glob.glob("../nse/iv_*.pkl")):
    iv=pd.read_pickle(f); iv=iv[iv.sym.isin(add)]
    if len(iv): parts.append(agg(iv))
x=pd.concat(parts); print(x.groupby("sym").slope10.agg(["count"]).to_dict(), x.date.min(), x.date.max())
D=pickle.load(open("ds.pkl","rb")); W=D["W"]; sl=D["nse_sl"].copy()
xs=x.assign(sl=x.slope10*100).pivot(index="date",columns="sym",values="sl").reindex(sl.index).rename(columns=add)
for c in xs.columns: sl[c]=xs[c]
print("weight of added banks when member (mean of daily sum where >0):",W[list(add.values())].sum(axis=1).replace(0,np.nan).mean(), "last date with weight",W.index[(W[list(add.values())]>0).any(axis=1)].max())
def gap(S):
    cols=[c for c in W.columns if c in S.columns]; have=S[cols].notna(); Wc=W[cols]*have; cov=Wc.sum(axis=1)
    wavg=(Wc*S[cols].fillna(0)).sum(axis=1)/cov.replace(0,np.nan); return (S["BANKNIFTY"]-wavg).where(cov>=0.8).loc["2010":], cov.loc["2010":]
for lab,S in (("baseline",D["nse_sl"]),("with 3 added",sl)):
    g,cov=gap(S); w=g.resample("W-FRI").mean().dropna(); f=sm.OLS(w.values,np.ones(len(w))).fit(cov_type="HAC",cov_kwds={"maxlags":8})
    print(lab,"weeks",len(w),"mean",round(f.params[0],3),"se",round(f.bse[0],3),"mean coverage",round(cov[cov>0].mean(),3))
