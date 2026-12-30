# Further checks. (A) Size of the cross terms that the skew law sets to zero, in realised returns. (B) Equality of the bank-specific share across the four periods.
# (C) Clark-West statistics for the nested models of Tables 10 and 11. (D) Smoothed free float. (E) Banks without Bloomberg prices added through futures returns.
import io,contextlib,json,warnings,glob; warnings.simplefilter("ignore")
s1=open("final_support.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s1[:s1.index("O={}; days=")])
from scipy import stats
O={}; PE=(("2010","2014"),("2015","2019"),("2020","2023"),("2024","2026")); SR=pickle.load(open("share_series.pkl","rb"))
# ---- A: z_i = R z_I + s e, s=sqrt(1-R^2); S_i = R^3 S_I + s^3 S_e + 3 R^2 s E[z_I^2 e] + 3 R s^2 E[z_I e^2]
cols=[c for c in Wt.columns if c in R.columns]; mem=(Wt[cols]>0)&(Wt.index.to_series()>="2010-01-01").values[:,None]
def terms(x,y):
    m=np.isfinite(x)&np.isfinite(y); x,y=x[m],y[m]
    if len(x)<400: return None
    a=(x-x.mean())/x.std(); b=(y-y.mean())/y.std(); r=(a*b).mean(); s=np.sqrt(1-r*r); e=(b-r*a)/s
    return np.array([(b**3).mean(),r**3*(a**3).mean(),s**3*(e**3).mean(),3*r*r*s*(a*a*e).mean(),3*r*s*s*(a*e*e).mean()])
def cross(h,mask=None,ix=None):
    X=RI.rolling(h,min_periods=h).sum(); Y=R[cols].rolling(h,min_periods=h).sum(); M=mem if mask is None else mem&mask.values[:,None]; sel=np.where(M.any(axis=1))[0]; sel=sel if ix is None else sel[ix%len(sel)]
    x=X.values[sel]; t={}
    for j,c in enumerate(cols):
        ok=M[c].values[sel]; v=terms(np.where(ok,x,np.nan),np.where(ok,Y[c].values[sel],np.nan)); 
        if v is not None: t[c]=(v,Wt[c].values[sel].mean())
    w=np.array([q[1] for q in t.values()]); V=np.array([q[0] for q in t.values()]); return (V*(w/w.sum())[:,None]).sum(0),{c:q[0].tolist() for c,q in t.items()},len(sel)
nocrisis=pd.Series(~((Wt.index>="2020-02-15")&(Wt.index<="2020-06-30")),index=Wt.index)
for h in (1,21):
    for lab,mk in (("all",None),("excl2020",nocrisis)):
        v,T,n=cross(h,mk); rng=np.random.default_rng(11); L=126; B=[]
        for _ in range(500): st=rng.integers(0,n,size=n//L+1); B.append(cross(h,mk,((st[:,None]+np.arange(L))%n).ravel()[:n])[0])
        B=np.array(B); cr=v[3]+v[4]; o=dict(total=v[0],common=v[1],own=v[2],c21=v[3],c12=v[4],cross=cr,rest=v[0]-v[1],banks=len(T),days=n,ci={a:np.percentile(q,[2.5,97.5]).tolist() for a,q in (("total",B[:,0]),("common",B[:,1]),("own",B[:,2]),("cross",B[:,3]+B[:,4]),("rest",B[:,0]-B[:,1]))}); assert abs(v[1:].sum()-v[0])<1e-9; O[f"cross_{h}_{lab}"]=o; print(h,lab,{a:(np.round(b,3).tolist() if not isinstance(b,dict) else {q:np.round(z,2).tolist() for q,z in b.items()}) for a,b in o.items()})
# ---- B
def lrv(u,L=26):
    u=np.asarray(u,float); n=len(u); s=(u*u).sum()
    for l in range(1,min(L,n-1)+1): s+=2*(1-l/(L+1))*(u[l:]*u[:-l]).sum()
    return s/n
def equal(D,per=PE):
    s,v=[],[]
    for a,b in per: q=D.loc[a:b]; t=q.sp.mean()/q.act.mean(); u=(q.sp-t*q.act)/q.act.mean(); s.append(t); v.append(lrv(u)/len(q))
    s,v=np.array(s),np.array(v); m=(s/v).sum()/(1/v).sum(); W=((s-m)**2/v).sum(); return dict(share=s.tolist(),se=np.sqrt(v).tolist(),wald=float(W),df=len(per)-1,p=float(stats.chi2.sf(W,len(per)-1)))
def pairci(D,A,Bp,n=5000,L=26):
    rng=np.random.default_rng(11)
    def bs(p): x=D.loc[p[0]:p[1]][["sp","act"]].values; m=len(x); st=rng.integers(0,m,size=(n,m//L+1)); ix=((st[:,:,None]+np.arange(L))%m).reshape(n,-1)[:,:m]; q=x[ix].mean(axis=1); return q[:,0]/q[:,1],x[:,0].mean()/x[:,1].mean()
    b1,p1=bs(A); b2,p2=bs(Bp); return [p2-p1,*np.percentile(b2-b1,[2.5,97.5])]
for k,D in SR.items():
    O["equal_"+k]=equal(D); O["equal3_"+k]=equal(D,PE[1:]); O["late_"+k]=pairci(D,PE[1],PE[3]); O["early_"+k]=pairci(D,PE[0],PE[1]); print(k,"four periods",O["equal_"+k],"last three",O["equal3_"+k],"2015-19 to 2024-26",np.round(O["late_"+k],3),"2010-14 to 2015-19",np.round(O["early_"+k],3))
ns={}; src=open("final_ref1.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.index("SR=pickle.load(open(\"share_series.pkl\"")],ns)
Q=pickle.load(open("implied_R_uncapped.pkl","rb"))
for k,S in (("NSE",ns["NSL"]),("BBG",ns["BBS"])): D=ns["build2"](S,k,Q); O["equal_implied_"+k]=equal(D); O["equal3_implied_"+k]=equal(D,PE[1:]); print(k,"implied",O["equal_implied_"+k])
# ---- C: small model nested in large model; f = e_small^2 - (e_large^2 - (f_small - f_large)^2); one-sided test
def cw(y,fs,fl):
    d=(y-fs)**2-(y-fl)**2+(fs-fl)**2; f=sm.OLS(d,np.ones(len(d))).fit(cov_type="HAC",cov_kwds={"maxlags":26}); t=f.tvalues[0]; return [float(f.params[0]),float(f.bse[0]),float(t),float(stats.norm.sf(t))]
src=open("final_bench.py").read(); nb={}
exec(src[src.index("import pickle"):src.index("for k, D in SR.items():")],nb)
exec("from statsmodels.tsa.statespace.structural import UnobservedComponents as UC",nb); a=src.index("def fit("); exec(src[a:src.index("BADB = [0]")],nb)
for k,D in SR.items():
    n0=int(D.index.searchsorted(pd.Timestamp("2015-01-01"))); P=[nb["preds"](D.iloc[:i],D.iloc[i:i+1]) for i in range(n0,len(D))]; y=D.act.values[n0:]; F={m:np.array([p[m][0] for p in P]) for m in ("M0","M1","M2","M3","M4")}
    O["cw_"+k]={f"{b}_in_{a}":cw(y,F[b],F[a]) for a,b in (("M1","M0"),("M3","M2"),("M4","M3"))}; print(k,"CW models",{q:np.round(z,3).tolist() for q,z in O["cw_"+k].items()})
    g=pd.date_range(D.index.min(),D.index.max(),freq="W-FRI"); ys=D.sp.reindex(g); N=len(g); yv=ys.values; s0=int(g.searchsorted(pd.Timestamp("2015-01-01")))-1; H=13; UC=nb["UC"]; fit=nb["fit"]; TG={1:[],H:[]}; G={m:{1:[],H:[]} for m in ("F0","F3","F4")}; par={}
    for s in range(s0,N-H):
        if (s-s0)%52==0: par["F3"]=fit(ys.iloc[:s+1],"const").params; par["F4"]=fit(ys.iloc[:s+1],"ll").params
        z=yv[s+1:s+1+H]; t1=yv[s+1]; tH=np.nanmean(z) if np.isfinite(z).sum()>=int(np.ceil(.6*H)) else np.nan
        if not np.isfinite(t1) and not np.isfinite(tH): continue
        q=ys.iloc[:s+1]; f0=np.nanmean(yv[:s+1]); f3=np.asarray(UC(q,level="fixed intercept",autoregressive=1).smooth(par["F3"]).forecast(H)); f4=np.asarray(UC(q,level="rwalk",autoregressive=1,irregular=False).smooth(par["F4"]).forecast(H))
        for h,t in ((1,t1),(H,tH)): TG[h].append(t); G["F0"][h].append(f0); G["F3"][h].append(f3[0] if h==1 else f3.mean()); G["F4"][h].append(f4[0] if h==1 else f4.mean())
    o={}
    for h in (1,H):
        t=np.array(TG[h]); m=np.isfinite(t); f={q:np.array(G[q][h])[m] for q in G}; o[f"h{h}"]={"rmse":{q:float(np.sqrt(((t[m]-f[q])**2).mean())) for q in f},"F0_in_F3":cw(t[m],f["F0"],f["F3"]),"F0_in_F4":cw(t[m],f["F0"],f["F4"]),"F3_in_F4":cw(t[m],f["F3"],f["F4"])}
    O["cwF_"+k]=o; print(k,"CW forecasts",json.dumps(o))
# ---- D: free float replaced by its centred seven-month median
fm=pickle.load(open("float_m.pkl","rb")); src=open("build_ds.py").read(); nd={}; exec("\n".join(l for l in src.split("\n") if l.startswith(("code2nse=","flname="))),nd)
W2=pd.DataFrame(0.,index=Wt.index,columns=Wt.columns)
for c,n_ in nd["flname"].items():
    f=fm[n_]; v=(f.PX*f.SH*f.FFPCT.rolling(7,center=True,min_periods=4).median()/100).dropna(); s=nd["code2nse"].get(c,c); i=np.searchsorted(v.index.values,Wt.index.values,side="left")-1; W2[s]=np.where((i>=0)&(Wt[s]>0),v.values[np.clip(i,0,None)],0.)
W2=W2.div(W2.sum(axis=1),axis=0)
src=open("final_share2.py").read(); a=src.index("def capw"); b=src.index("O={}\nnm="); exec(src[a:b])
for k,S in (("NSE",NSL),("BBG",BBS)): D=ser(S,W2); O["float_"+k]=summ(D)|{"full":float(D.sp.mean()/D.act.mean())}; D=ser(S,Wt); O["float0_"+k]={"full":float(D.sp.mean()/D.act.mean())}|summ(D); print(k,"smoothed float",O["float_"+k],"baseline",O["float0_"+k])
# ---- E: near-month futures returns for IDFC First Bank (after June 2020), Yes Bank and IDBI Bank (NSE measure)
def futret(sy):
    rows=[]
    for f in sorted(glob.glob("../nse/days/*.csv.gz")):
        d=pd.read_csv(f,usecols=["inst","sym","exp","close","contracts"],dtype=str); d=d[d.inst.eq("FUTSTK")&d.sym.isin(sy)]
        if len(d): d["date"]=pd.Timestamp(os.path.basename(f)[:8]); rows.append(d)
    x=pd.concat(rows); x["exp"]=pd.to_datetime(x.exp,format="mixed"); x["close"]=pd.to_numeric(x.close); x=x[(pd.to_numeric(x.contracts)>0)&(x.exp>=x.date)]; x["sym"]=x.sym.replace({"IDFCBANK":"IDFCFIRSTB"}); p=x.pivot_table(index="date",columns=["sym","exp"],values="close"); out={}
    for s in p.columns.levels[0]:
        q=np.log(p[s]).reindex(Wt.index); r=q.diff(); near=q.notna()&(pd.DataFrame(np.array(q.columns)[None,:]>np.array(q.index)[:,None],index=q.index,columns=q.columns)); first=near.values.argmax(1); r=r.values[np.arange(len(r)),first]; out[s]=pd.Series(np.where(near.any(axis=1),r,np.nan),index=q.index)
    return pd.DataFrame(out)
import os; FR=futret({"IDFCFIRSTB","IDFCBANK","YESBANK","IDBI"}); FR=FR.where(FR.abs()<.6); chk=pd.concat([FR.IDFCFIRSTB,R.IDFCFIRSTB],axis=1).dropna(); O["fut_check"]=[float(chk.corr().iloc[0,1]),len(chk)]
R_=R.copy(); R=R_.copy(); R["IDFCFIRSTB"]=R_["IDFCFIRSTB"].combine_first(FR["IDFCFIRSTB"]); R["YESBANK"]=FR["YESBANK"]; R["IDBI"]=FR["IDBI"]; CO=[c for c in Wt.columns if c in R.columns]; D=ser(NSL,Wt); O["fut_NSE"]=summ(D)|{"full":float(D.sp.mean()/D.act.mean()),"weeks_full":len(D),"banks":len([c for c in CO if c in NSL.columns])}; print("futures-based returns added",O["fut_check"],O["fut_NSE"])
json.dump(O,open("final_ref8.json","w"),indent=1,default=float)
