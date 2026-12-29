import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm, json
warnings.filterwarnings("ignore")
exec(open("an4.py").read().split("res=[]")[0])
G=pickle.load(open("gaps.pkl","rb")); D=pickle.load(open("ds.pkl","rb")); WW=D["W"]
def mh(x,L=8):
    x=x.dropna(); f=sm.OLS(x.values,np.ones(len(x))).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return f.params[0],f.bse[0],len(x)
print("W columns:",list(WW.columns))
print("members with any weight:",[c for c in WW.columns if (WW[c]>0).any()])
print("members lacking NSE skew:",[c for c in WW.columns if (WW[c]>0).any() and c not in D["nse_sl"].columns])
print("members lacking BBG skew:",[c for c in WW.columns if (WW[c]>0).any() and c not in D["bb"].columns])
mem=json.load(open("../../data/bank_nifty_membership.json")); ds_=sorted({d for v in mem.values() for d in v}); print("membership list dates:",len(ds_),ds_[:3],ds_[-3:])
print("== A. 2016 launch, index and member skew ==")
EV=pd.Timestamp("2016-05-27")
for meas in ("NSE_slope","BBG_90_100"):
    for nm in ("idx","wavg"):
        y=wk(G[meas][nm]); b,se,p,n=reg(y,EV,EV)
        pl=[]
        for t in pd.date_range("2012-07-06","2022-09-30",freq="W-FRI"):
            if pd.Timestamp("2014-05-01")<=t<=pd.Timestamp("2018-06-30"): continue
            if t>=pd.Timestamp("2022-11-01")-pd.Timedelta(weeks=104): continue
            try: pl.append(reg(y,t,t)[0])
            except Exception: pass
        pl=np.array(pl); print(f"{meas} {nm}: N {n} post {b:.3f} se {se:.3f} p {p:.3f} placebo n {len(pl)} share {np.mean(np.abs(pl)>=abs(b)):.3f}")
print("== B. 1-lag lead-lag already in an3 ==")
print("== C. NSE gap robust: from Feb 2011 (European stock options), winsorised, median ==")
for meas in ("NSE_slope","BBG_90_100"):
    w=wk(G[meas].gap).dropna()
    m,s,n=mh(w.loc["2011-02-01":]); print(f"{meas} from Feb 2011: mean {m:.3f} se {s:.3f} weeks {n}")
    lo,hi=w.quantile(.01),w.quantile(.99); m,s,n=mh(w.clip(lo,hi)); print(f"{meas} winsorised 1/99: mean {m:.3f} se {s:.3f}; median {w.median():.3f}")
print("== D. ownership with RBI classification (IDBI private from 21 Jan 2019) ==")
state_fixed=["SBIN","BANKBARODA","PNB","CANBK","BANKINDIA","UNIONBANK","CRPBK","OBC","SNDB"]
for meas,sk in (("NSE",D["nse_sl"]),("BBG",D["bb"])):
    cols=[c for c in WW.columns if c in sk.columns]
    S=sk[cols]; Wb=WW[cols]
    isstate=pd.DataFrame({c:(c in state_fixed) for c in cols},index=S.index)
    
    if "IDBI" in cols: isstate["IDBI"]=isstate.index<pd.Timestamp("2019-01-21")
    out={}
    for lab,mask in (("state",isstate),("private",~isstate)):
        Wc=(Wb*mask*S.notna()); cov=Wc.sum(axis=1)
        out[lab]=((Wc*S.fillna(0)).sum(axis=1)/cov.replace(0,np.nan)).where(cov>0.05)
    df=pd.DataFrame(out).loc["2010":].resample("W-FRI").mean().dropna()
    m,s,n=mh(df.private-df.state); print(f"{meas}: private {df.private.mean():.2f} state {df.state.mean():.2f} diff {m:.3f} se {s:.3f} weeks {n}")
    ps=(WW[cols]*(~isstate)).sum(axis=1); gw=wk(G["NSE_slope" if meas=="NSE" else "BBG_90_100"].gap)
    j=pd.concat([gw,wk(ps)],axis=1,keys=["gap","ps"]).dropna(); f=sm.OLS(j.gap,sm.add_constant(j.ps)).fit(cov_type="HAC",cov_kwds={"maxlags":8})
    print(f"   gap on private share: {f.params['ps']:.2f} se {f.bse['ps']:.2f} p {f.pvalues['ps']:.3f} N {len(j)} share range {j.ps.min():.2f}-{j.ps.max():.2f}")
