import pickle, warnings, pandas as pd, numpy as np, statsmodels.api as sm
warnings.filterwarnings("ignore")
d=pickle.load(open("ds.pkl","rb")); gaps=pickle.load(open("gaps.pkl","rb")); ctrl=d["ctrl"]
raw=pickle.load(open("raw.pkl","rb"))
wk=lambda s: s.resample("W-FRI").mean()
vix=wk(ctrl["indiavix"]); absret=ctrl["bnret"].abs().resample("W-FRI").mean()*100
def series(meas):
    r=gaps[meas]; nif=(d["nse_sl"] if meas=="NSE_slope" else d["bb"])["NIFTY"]
    w=pd.DataFrame({"gap":wk(r.gap),"idx":wk(r.idx),"wavg":wk(r.wavg),"nif":wk(nif)}).dropna(subset=["gap"])
    w["bn_minus_nifty"]=w.idx-w.nif; w["lnvix"]=np.log(vix.reindex(w.index)); w["absret"]=absret.reindex(w.index)
    return w
ANN=pd.Timestamp("2024-10-01"); EFF=pd.Timestamp("2024-11-20")
def event_reg(w,y,tau_ann,tau_eff,win=104,controls=True,lags=8,drop_transition=True):
    lo=tau_ann-pd.Timedelta(weeks=win); hi=tau_eff+pd.Timedelta(weeks=win)
    s=w.loc[lo:hi].copy()
    s["post"]=(s.index>=tau_eff+pd.Timedelta(days=2)).astype(float)
    if drop_transition: s=s[~((s.index>tau_ann)&(s.index<tau_eff+pd.Timedelta(days=2)))]
    X=s[["post"]+(["lnvix","absret"] if controls else [])]; X=sm.add_constant(X); m=pd.concat([s[y],X],axis=1).dropna()
    if m["post"].nunique()<2 or len(m)<60: return None
    f=sm.OLS(m[y],m.drop(columns=y)).fit(cov_type="HAC",cov_kwds={"maxlags":lags})
    return f,len(m),int(m.post.sum())
for meas in ("NSE_slope","BBG_90_100"):
    w=series(meas); print(f"\n######## {meas}: weekly obs {len(w)}")
    f=sm.OLS(w.gap.values,np.ones(len(w))).fit(cov_type="HAC",cov_kwds={"maxlags":8})
    ci=f.conf_int()
    print(f"Mean gap (BN skew minus weighted member skew): {f.params[0]:.3f}, HAC se {f.bse[0]:.3f}, t {f.tvalues[0]:.2f}, 95% CI [{ci[0][0]:.2f},{ci[0][1]:.2f}], weeks {len(w)}")
    for y in ("gap","bn_minus_nifty","idx","wavg"):
        for ctl in (False,True):
            r=event_reg(w,y,ANN,EFF,controls=ctl)
            if r is None: continue
            f,n,npost=r; b=f.params["post"]; se=f.bse["post"]; ci=f.conf_int().loc["post"].values
            print(f"event {y:15s} controls={str(ctl):5s} post coef {b:6.3f} se {se:.3f} t {f.tvalues['post']:5.2f} p {f.pvalues['post']:.3f} CI [{ci[0]:.2f},{ci[1]:.2f}] N {n} post weeks {npost}")
    # permutation / placebo for gap and bn_minus_nifty with controls
    for y in ("gap","bn_minus_nifty"):
        act=event_reg(w,y,ANN,EFF,controls=True)[0].params["post"]
        taus=pd.date_range("2012-07-06","2022-09-30",freq="W-FRI"); pl=[]
        for t in taus:
            r=event_reg(w,y,t,t+pd.Timedelta(days=50),controls=True)
            if r is not None: pl.append(r[0].params["post"])
        pl=np.array(pl); p2=(np.sum(np.abs(pl)>=abs(act))+1)/(len(pl)+1)
        print(f"placebo {y}: actual {act:.3f}; placebo n={len(pl)}, mean {pl.mean():.3f}, sd {pl.std():.3f}, 5th-95th pct [{np.percentile(pl,5):.2f},{np.percentile(pl,95):.2f}]; share |placebo|>=|actual| = {p2:.3f}")
