# Further checks: (A) hand check of the option-implied correlation on random days; (B) ownership difference with option-implied correlations; (C) joint model on the split with option-implied correlations; (D) smallest effect the forecast test can detect
import io,contextlib,json,warnings,random; warnings.simplefilter("ignore")
s0=open("final_law.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s0[:s0.rindex('for k,S in (("NSE"')])
import pickle; from scipy import stats
RLX=pickle.load(open("realised.pkl","rb")); ATM=RLX["ATM"]/100; Q=pickle.load(open("implied_R_uncapped.pkl","rb")); O={}
# (A) plain-loop recomputation; also checks that the implied matrix reproduces the index variance
random.seed(3); D=[d for d in Q.index if Q.loc[d].notna().any()]; mx=0; vx=0
for d in random.sample(D,60):
    b=[c for c in Q.columns if np.isfinite(Q.at[d,c])]; i=list(R.index).index(d); w={c:float(Wt.at[d,c]) for c in b}; s_=sum(w.values()); w={c:v/s_ for c,v in w.items()}; v={c:float(ATM.at[d,c]) for c in b}; X=R[b].iloc[i-62:i+1]
    rho={(x,y):(1. if x==y else float(X[[x,y]].dropna().corr().iloc[0,1])) for x in b for y in b}; T=float(ATM.at[d,"BANKNIFTY"])**2
    P=sum(w[x]*w[y]*v[x]*v[y]*rho[x,y] for x in b for y in b)
    if T>=P:
        al=-(T-P)/sum(w[x]*w[y]*v[x]*v[y]*(1-rho[x,y]) for x in b for y in b); q={k:rho[k]-al*(1-rho[k]) for k in rho}
    else:
        dg=sum((w[x]*v[x])**2 for x in b); kp=(P-T)/(P-dg); q={(x,y):(1. if x==y else rho[x,y]*(1-kp)) for x in b for y in b}
    vx=max(vx,abs(sum(w[x]*w[y]*v[x]*v[y]*q[x,y] for x in b for y in b)-T))
    for x in b: mx=max(mx,abs(sum(w[y]*v[y]*q[x,y] for y in b)/T**.5-Q.at[d,x]))
O["handcheck"]=dict(days=60,max_abs_diff_R=mx,max_abs_diff_variance=vx); print(O["handcheck"])
# (B)
psu=["BANKBARODA","BANKINDIA","CANBK","PNB","SBIN","UNIONBANK"]; wkm=lambda x:x.resample("W-FRI").mean()
for nm,CC in (("realised",pd.DataFrame({c:R[c].rolling(63,min_periods=50).corr(RI) for c in R})),("implied",Q)):
    for k,S in (("NSE",NSL),("BBG",BBS)):
        cols=[c for c in S.columns if c in Q.columns]; h=(Wt[cols]>0)&S[cols].notna()&CC[cols].reindex(S.index).notna()&S["BANKNIFTY"].notna().values[:,None]
        co=(CC[cols].reindex(S.index)**3).mul(S["BANKNIFTY"],axis=0); r={}
        for lab,Z in (("skew",S[cols]),("common",co),("specific",S[cols]-co)):
            z=wkm(Z.where(h).loc["2010":]); g=(z[[c for c in cols if c in psu]].mean(axis=1)-z[[c for c in cols if c not in psu]].mean(axis=1)); r[lab]=[float(v) for v in hacm(g,26)[:3]]
        r["share_specific"]=r["specific"][0]/r["skew"][0]; O[f"own_{nm}_{k}"]=r; print(nm,k,{a:np.round(b,3).tolist() for a,b in r.items()})
# (D)
gr=json.load(open("final_growth.json")); t=stats.t(15); c=t.ppf(.975)+t.ppf(.8); O["mde"]={k:{y:c*gr[k]["forecast"][y]["sp"][1] for y in ("crash","crash_bankfe")} for k in ("NSE","BBG")}; O["mde_mult"]=c; print(O["mde"],c,{k:gr[k]["forecast"]["base"] for k in ("NSE","BBG")})
# (C)
src=open("final_ref1.py").read(); 
import types; ns={}; 
with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.index("real=pd.DataFrame(")],ns)
from final_ref3 import four; g=pd.date_range("2010-01-08","2026-12-18",freq="W-FRI"); y=pd.DataFrame({k:ns["build2"](S,k,Q).sp.reindex(g) for k,S in (("NSE",NSL),("BBG",BBS))})
for p in (1,2,3,4,5):
    F=four(y.values,p); L=lambda a,b:float(max(0,2*(F[b].llf-F[a].llf))); O[f"joint_implied_p{p}"]=dict(const_common=L("const","common"),common_free=L("common","free"),equal_common=L("equal","common"),bic_const=float(-2*F["const"].llf+np.log(len(g))*len(F["const"].params)),bic_common=float(-2*F["common"].llf+np.log(len(g))*len(F["common"].params)),load=[float(v) for v in F["common"].params[:2]]); print(p,O[f"joint_implied_p{p}"],flush=True)
json.dump(O,open("final_ref4.json","w"),indent=1,default=float)
