# Joint model of the bank-specific part in the two sources (biv.py): order selection, one or two moving levels, smoothed level, residual checks.
import pickle,json,sys,numpy as np,pandas as pd
from biv import *
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
SR=pickle.load(open("share_series.pkl","rb")); g=pd.date_range("2010-01-08","2026-12-18",freq="W-FRI")
Y=pd.DataFrame({"NSE":SR["NSE"].sp.reindex(g),"BBG":SR["BBG"].sp.reindex(g)}); y=Y.values; n=len(Y); nobs=int(Y.notna().sum().sum())
def four(y,p,kinds=("const","equal","common","free")):
    F={}; F["const"]=fit(y,"const",p); c=F["const"].params; F["equal"]=fit(y,"equal",p,[np.r_[a,c] for a in (.03,.08)]); e=F["equal"].params
    F["common"]=fit(y,"common",p,[np.r_[e[0],e[0],e[1:]],np.r_[.03,.06,c],np.r_[.06,.15,c],np.r_[.02,-.02,c]]); m=F["common"].params
    if "free" in kinds: F["free"]=fit(y,"free",p,[np.r_[m[0],m[1],.02,m[2:]],np.r_[m[0],m[1],.1,m[2:]],np.r_[.2,.2,.1,c]])
    return F
if __name__=="__main__":
    O={"weeks":n,"obs":nobs,"valid":Y.notna().sum().to_dict()}; best=None
    for p in range(1,7):
        F=four(y,p); r={k:dict(llf=float(f.llf),k=len(f.params),aic=float(-2*f.llf+2*len(f.params)),bic=float(-2*f.llf+np.log(n)*len(f.params)),par=[float(v) for v in f.params]) for k,f in F.items()}
        L=lambda a,b:float(max(0,2*(F[b].llf-F[a].llf))); r["LR"]=dict(const_common=L("const","common"),const_free=L("const","free"),common_free=L("common","free"),equal_common=L("equal","common")); r["p_equal"]=float(stats.chi2.sf(r["LR"]["equal_common"],1))
        res=F["common"].filter_results.standardized_forecasts_error if hasattr(F["common"],"filter_results") else F["common"].standardized_forecasts_error
        r["lb"]={}
        for q,nm in enumerate(("NSE","BBG")):
            e=pd.Series(np.asarray(res[q]).ravel()).iloc[p+2:].dropna(); r["lb"][nm]=dict(p26=float(acorr_ljungbox(e,[26]).lb_pvalue.iloc[0]),p8=float(acorr_ljungbox(e,[8]).lb_pvalue.iloc[0]),kurt=float(stats.kurtosis(e)))
        O[f"p{p}"]=r; print(p,{k:round(v["bic"],1) for k,v in r.items() if isinstance(v,dict) and "bic" in v},{k:round(v,2) for k,v in r["LR"].items()},"p_equal %.4f"%r["p_equal"],r["lb"],flush=True)
    sel=min(range(1,7),key=lambda p:O[f"p{p}"]["common"]["bic"]); selc=min(range(1,7),key=lambda p:O[f"p{p}"]["const"]["bic"]); O["order_common"]=sel; O["order_const"]=selc; print("BIC order: common",sel,"const",selc)
    # smoothed level with simulation smoother at the selected order
    f=four(y,sel)["common"]; lev=np.asarray(f.smoothed_state[:2]); sim=f.model.simulation_smoother(); rng=np.random.default_rng(11); A=np.array([(d.year>=2010)&(d.year<=2014) for d in g]); B=np.array([d.year>=2024 for d in g]); dr=[]
    f.model.update(f.params)
    for _ in range(1000):
        sim.simulate(rng=rng)
        s=sim.simulated_state[:2]; dr.append(s[:,B].mean(1)-s[:,A].mean(1))
    dr=np.array(dr); O["level"]={}
    for q,nm in enumerate(("NSE","BBG")): O["level"][nm]=dict(a=float(lev[q,A].mean()),b=float(lev[q,B].mean()),change=float(lev[q,B].mean()-lev[q,A].mean()),ci=np.percentile(dr[:,q],[2.5,97.5]).tolist())
    O["corr_level_check"]=float(np.corrcoef(np.diff(lev[0]),np.diff(lev[1]))[0,1]); print(json.dumps(O["level"]),O["corr_level_check"])
    pickle.dump(pd.DataFrame(lev.T,index=g,columns=["NSE","BBG"]),open("joint_level.pkl","wb")); json.dump(O,open("final_ref3.json","w"),indent=1,default=float)
