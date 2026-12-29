import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
g=pickle.load(open("gaps.pkl","rb")); d=pickle.load(open("ds.pkl","rb"))
wk=lambda s:s.resample("W-FRI").mean()
rows=[]
for meas in ("NSE_slope","BBG_90_100"):
    r=g[meas]; df=pd.DataFrame({"idx":wk(r.idx),"wavg":wk(r.wavg),"gap":wk(r.gap),"cov":wk(r["cov"])}).dropna(subset=["gap"])
    f=sm.OLS(df.gap.values,np.ones(len(df))).fit(cov_type="HAC",cov_kwds={"maxlags":8})
    ci=f.conf_int()[0]
    print(meas,"weeks",len(df),"first",df.index[0].date(),"last",df.index[-1].date())
    print("  mean idx %.3f sd %.3f | mean members %.3f sd %.3f | mean gap %.3f sd %.3f min %.2f p25 %.2f med %.2f p75 %.2f max %.2f"%(df.idx.mean(),df.idx.std(),df.wavg.mean(),df.wavg.std(),df.gap.mean(),df.gap.std(),df.gap.min(),df.gap.quantile(.25),df.gap.median(),df.gap.quantile(.75),df.gap.max()))
    print("  gap/idx mean ratio of means %.3f | HAC se %.3f CI [%.3f, %.3f] t %.2f | mean coverage %.3f"%(df.gap.mean()/df.idx.mean(),f.bse[0],ci[0],ci[1],f.tvalues[0],df["cov"].mean()))
    # independent Newey-West by hand
    x=df.gap.values-df.gap.mean(); n=len(x); L=8; s=x@x/n
    for l in range(1,L+1): s+=2*(1-l/(L+1))*(x[l:]@x[:-l])/n
    print("  manual NW se %.3f (small-sample factor none)"%np.sqrt(s/n))
    print("  share of weeks gap>0: %.3f"%((df.gap>0).mean()))
    rows.append(meas)
print({k:v for k,v in d.items() if hasattr(v,'shape')}.keys())
print("members in skew panel:",sorted([c for c in d["nse_sl"].columns]))
print("daily obs NSE idx skew:",d["nse_sl"]["BANKNIFTY"].notna().sum(),"BBG:",d["bb"]["BANKNIFTY"].notna().sum())
print("daily gap obs:", g["NSE_slope"].gap.notna().sum(), g["BBG_90_100"].gap.notna().sum())
