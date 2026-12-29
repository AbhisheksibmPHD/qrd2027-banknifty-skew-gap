# Bootstrap of the likelihood-ratio statistic "no moving level" against "one common moving level" in the joint model, order 3.
# mode "par": Gaussian innovations; mode "res": pairs of fitted one-step residuals drawn with replacement. Same weeks missing as in the data.
import sys,json,time,numpy as np
from final_ref3 import *
mode,B,p=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 3
IMP=len(sys.argv)>4 and sys.argv[4]=="implied"  # split with option-implied correlations (Buss-Vilkov form)
if IMP: import pandas as pd; y=pd.read_pickle("implied_sp.pkl").reindex(g).values
SEED=11 if mode=="par" else 12
def lr(y):
    a=fit(y,"const",p); c=a.params
    b=fit(y,"common",p,[np.r_[.03,.06,c],np.r_[.1,.2,c],np.r_[.03,-.03,c]]); a2=fit(y,"const",p,[b.params[2:]]) 
    if a2.llf>a.llf: a=a2
    conv=int(not a.mle_retvals.get("converged",True))+int(not b.mle_retvals.get("converged",True)); return 2*(b.llf-a.llf),conv,a
obs,_,a=lr(y); par=a.params; ph1,ph2=par[:p],par[p:2*p]; s1,s2,rho=par[-3:]; S=np.array([[s1*s1,rho*s1*s2],[rho*s1*s2,s2*s2]]); C=np.linalg.cholesky(S); mu=np.asarray(a.smoothed_state)[:2,-1]
E=np.asarray(a.standardized_forecasts_error); ok=~np.isnan(E).any(0); ok[:p+2]=False; Z=E[:,ok]; Z=(Z-Z.mean(1,keepdims=True)); Lz=np.linalg.cholesky(np.cov(Z)); Z=np.linalg.solve(Lz,Z)
print("observed",obs,"level",mu,"residual pairs",Z.shape,flush=True); miss=np.isnan(y); tag=mode+("_implied" if IMP else ""); ck=f"boot_draws_{tag}.json"
import os; D=json.load(open(ck)) if os.path.exists(ck) else []; t=time.time(); lo,hi=(int(sys.argv[5]),int(sys.argv[6])) if len(sys.argv)>6 else (len(D),B)
if len(sys.argv)>6: ck=ck.replace(".json",f"_{lo}.json"); D=json.load(open(ck)) if os.path.exists(ck) else []; lo+=len(D)
# each draw has its own seed, so a stopped run resumes with the same results
for i in range(lo,hi):
    rng=np.random.default_rng([SEED,p,i]); m=n+200; z=rng.standard_normal((2,m)) if mode=="par" else Z[:,rng.integers(0,Z.shape[1],m)]; e=C@z; u=np.zeros((2,m))
    for s in range(p,m): u[0,s]=ph1@u[0,s-p:s][::-1]+e[0,s]; u[1,s]=ph2@u[1,s-p:s][::-1]+e[1,s]
    ys=(mu[:,None]+u[:,200:]).T; ys[miss]=np.nan; l,cv,_=lr(ys); D.append([max(0.,float(l)),int(cv>0)])
    if i%10==9: json.dump(D,open(ck,"w"))
    if i%25==24: print(i+1,"max %.2f q95 %.2f notconv %d  %.0fs"%(max(d[0] for d in D),np.quantile([d[0] for d in D],.95),sum(d[1] for d in D),time.time()-t),flush=True)
json.dump(D,open(ck,"w"))
if len(sys.argv)>6: print("shard done",len(D)); sys.exit()
o=np.array([d[0] for d in D]); json.dump(dict(mode=mode,B=B,order=p,LR=float(obs),p=float((1+(o>=obs).sum())/(B+1)),q95=float(np.quantile(o,.95)),q99=float(np.quantile(o,.99)),max=float(o.max()),not_converged=int(sum(d[1] for d in D))),open(f"final_ref3_boot_{tag}.json","w"),indent=1); print("done")
