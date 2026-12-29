import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
g=pickle.load(open("gaps.pkl","rb")); d=pickle.load(open("ds.pkl","rb")); W=d["W"]
wk=lambda s:s.resample("W-FRI").mean()
def mean_hac(x,L=8):
    x=x.dropna(); f=sm.OLS(x.values,np.ones(len(x))).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return f.params[0],f.bse[0],len(x)
print("== subperiod mean gap (weekly, HAC 8) ==")
for meas in ("NSE_slope","BBG_90_100"):
    w=wk(g[meas].gap)
    for a,b in (("2010","2014"),("2015","2019"),("2020","2023"),("2024","2026")):
        m,s,n=mean_hac(w.loc[a:b]); print(f"{meas:11s} {a}-{b} mean {m:6.3f} se {s:5.3f} weeks {n}")
print("== state-owned vs private member skew ==")
state=["SBIN","BANKBARODA","PNB","CANBK","BANKINDIA","UNIONBANK","IDBI"]; priv=["HDFCBANK","ICICIBANK","AXISBANK","KOTAKBANK","INDUSINDBK","FEDERALBNK","YESBANK","IDFCFIRSTB","RBLBANK","BANDHANBNK","AUBANK"]
for meas,sk in (("NSE_slope",d["nse_sl"]),("BBG_90_100",d["bb"])):
    out={}
    for lab,grp in (("state",state),("private",priv)):
        cols=[c for c in grp if c in sk.columns and c in W.columns]; S=sk[cols]; Wb=W[cols].reindex(S.index); have=S.notna(); Wc=Wb*have; cov=Wc.sum(axis=1)
        out[lab]=((Wc*S.fillna(0)).sum(axis=1)/cov.replace(0,np.nan)).where(cov>0.05).loc["2010":]
    df=pd.DataFrame(out).resample("W-FRI").mean().dropna(); diff=df.private-df.state
    m,s,n=mean_hac(diff); print(f"{meas}: mean private {df.private.mean():.2f} state {df.state.mean():.2f} | private minus state {m:.3f} se {s:.3f} weeks {n}")
    # which group's skew leads index? corr of gap with private weight share
    ps=W[[c for c in priv if c in W.columns]].sum(axis=1); gw=wk(g[meas].gap); j=pd.concat([gw,wk(ps)],axis=1,keys=["gap","pshare"]).dropna(); f=sm.OLS(j.gap,sm.add_constant(j.pshare)).fit(cov_type="HAC",cov_kwds={"maxlags":8}); print(f"   gap on private-weight share: coef {f.params['pshare']:.2f} se {f.bse['pshare']:.2f} p {f.pvalues['pshare']:.3f}")
