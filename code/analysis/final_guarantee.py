# Decisive tests of the guarantee reading. D = state-owned minus private, bank-specific part.
# G2 stress: a guarantee is worth more in stress, so state-owned skews should be flatter relative to private ones when stress is high.
# G4 horse race: does ownership still matter once each bank's own past return asymmetry is held constant?
# Joint bootstrap: option-implied minus realised difference in bank-specific skewness.
import io,contextlib,json,itertools
s1=open("final_support.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s1[:s1.index("O={}; days=")])
O={}; fac=-6*np.sqrt(30/365)/.105/100
lv=np.log(wkm(DSX["ctrl"]["indiavix"])); lpx=np.log(RAWX["NSEBANK"]["PX_LAST"].reindex(DSX["days"])); dd=wkm((lpx-lpx.rolling(252,min_periods=120).max())*100)
cols0=[c for c in R.columns if c in Wt.columns]
be=pd.DataFrame({c:R[c].rolling(252,min_periods=200).cov(RI)/RI.rolling(252,min_periods=200).var() for c in R}).shift(1); E=R.sub(be.mul(RI,axis=0))[cols0]
H=E.rolling(21,min_periods=18).sum()
def rsk(X,w,mp): m=X.rolling(w,min_periods=mp).mean(); s=X.rolling(w,min_periods=mp).std(ddof=0); return ((X**3).rolling(w,min_periods=mp).mean()-3*m*(X**2).rolling(w,min_periods=mp).mean()+2*m**3)/s**3
past={"past_1y_daily":rsk(E,252,200),"past_3y_21d":rsk(H,756,500)}
def cl(df,y,xs,wk=True):
    Z=df[[y]+xs].copy(); Z=Z-Z.groupby(df.w).transform("mean") if wk else Z.assign(c=1.)
    xs2=xs if wk else xs+["c"]; X=Z[xs2].values; b=np.linalg.lstsq(X,Z[y].values,rcond=None)[0]; u=Z[y].values-X@b; br=np.linalg.inv(X.T@X)
    def me(g): q=pd.DataFrame(X*u[:,None]).groupby(np.asarray(g)).sum().values; return q.T@q*len(q)/(len(q)-1)
    from scipy.stats import t as tt
    V=br@me(df.b)@br; se=np.sqrt(np.diag(V)); G=df.b.nunique(); return {x:[float(b[i]),float(se[i]),float(2*tt.sf(abs(b[i]/se[i]),G-1))] for i,x in enumerate(xs)}|{"n":len(df),"banks":int(G)}
for k,S in (("NSE",NSL),("BBG",BBS)):
    c_=[c for c in S.columns if c in C.columns]; st=[c for c in c_ if c in psu]; pr=[c for c in c_ if c not in psu]
    com=(C[c_]**3).mul(S["BANKNIFTY"],axis=0); ok=S[c_].notna()&com.notna()&(Wt[c_]>0); raw=S[c_].where(ok).loc["2010":]; cm=com.where(ok).loc["2010":]; sp=raw-cm; ke=((1-C[c_]**2)**1.5)
    dif=lambda X:(wkm(X)[st].mean(axis=1)-wkm(X)[pr].mean(axis=1)).dropna(); o={}
    for nm,X in (("raw",raw),("common",cm),("specific",sp)):
        y=dif(X); Z=pd.DataFrame({"lv":lv,"dd":dd}).reindex(y.index)
        f,n=ols(y,Z[["lv"]],26); g,_=ols(y,Z[["dd"]],26); o["stress_"+nm]={"lnVIX":[f.params.lv,f.bse.lv,f.pvalues.lv],"drawdown":[g.params.dd,g.bse.dd,g.pvalues.dd],"n":n}
        cv=pd.Series(((y.index>="2020-02-01")&(y.index<="2020-07-31")).astype(float),index=y.index); wn=y.loc["2018":"2022"]; f,n=ols(wn,cv.loc[wn.index].to_frame("cv"),26); o["covid_"+nm]=[f.params.cv,f.bse.cv,f.pvalues.cv,float(y.loc["2020-02":"2020-07"].mean()),float(y.loc["2019-02":"2020-01"].mean())]
        t=lv.reindex(y.index).rank(pct=True); o["terc_"+nm]=[float(y[t<=1/3].mean()),float(y[(t>1/3)&(t<=2/3)].mean()),float(y[t>2/3].mean())]
    Se=wkm(sp/ke[c_])*fac
    L=pd.concat({"se":Se.stack(),"sp":wkm(sp).stack(),"raw":wkm(raw).stack(),"lw":np.log(wkm(Wt[c_].where(Wt[c_]>0))).stack(),"lv":np.log(wkm(VOL[c_])).stack(),**{a:wkm(b[c_].where(Wt[c_]>0)).stack() for a,b in past.items()}},axis=1).reset_index(); L.columns=["w","b"]+list(L.columns[2:]); L["st"]=L.b.isin(psu).astype(float); L=L[L.w>="2010"]
    lo,hi=L.se.quantile([.005,.995]); L["se"]=L.se.clip(lo,hi)
    for a in past:
        M=L.dropna(subset=["se",a,"lw","lv"]); o["race_"+a]={"state":cl(M,"se",["st"]),"skew":cl(M,"se",[a]),"both":cl(M,"se",["st",a]),"all":cl(M,"se",["st",a,"lw","lv"])}
    # between banks: average implied against full-sample realised skewness (16 banks) with ownership
    ff=pd.DataFrame({"imp":Se.mean(),"real":{c:float(((H[c].where(Wt[c]>0).loc['2010':].dropna()-H[c].where(Wt[c]>0).loc['2010':].mean())**3).mean()/H[c].where(Wt[c]>0).loc['2010':].std(ddof=0)**3) for c in c_},"n":Se.notna().sum()}); ff=ff[ff.n>=90]; ff["st"]=[float(i in psu) for i in ff.index]
    f=sm.OLS(ff.imp,sm.add_constant(ff[["real"]])).fit(cov_type="HC3"); g=sm.OLS(ff.imp,sm.add_constant(ff[["real","st"]])).fit(cov_type="HC3"); o["between"]={"corr":float(ff.imp.corr(ff.real)),"spearman":float(ff.imp.corr(ff.real,method="spearman")),"real":[f.params["real"],f.bse["real"],f.pvalues["real"]],"with_state":[g.params["real"],g.pvalues["real"],g.params["st"],g.bse["st"],g.pvalues["st"]],"n":len(ff)}
    # joint block bootstrap of implied minus realised difference (26-week blocks)
    HW=H[c_].where(Wt[c_]>0).loc["2010":].copy(); HW=HW.resample("W-FRI").last().reindex(Se.index); X17=HW.copy(); I=Se.values; Hh=HW.values; n=len(I); sI=np.array([c in psu for c in c_]); rng=np.random.default_rng(5); bs=[]
    def stat(ix):
        a=I[ix]; q=Hh[ix]; w=lambda z:np.nanmean(np.nanmean(z[:,sI],1)-np.nanmean(z[:,~sI],1)); mu=np.nanmean(q,0); s=np.nanstd(q,0); z=np.nanmean((q-mu)**3,0)/s**3; okk=(~np.isnan(q)).sum(0)>=80; return w(a),np.nanmean(z[sI&okk])-np.nanmean(z[~sI&okk])
    import warnings; warnings.simplefilter("ignore")
    p0=stat(np.arange(n)); 
    for _ in range(3000): s=rng.integers(0,n-26,size=n//26+1); bs.append(stat((s[:,None]+np.arange(26)).ravel()[:n]))
    bs=np.array(bs); d=bs[:,0]-bs[:,1]; o["joint"]={"implied":p0[0],"realised":p0[1],"diff":p0[0]-p0[1],"ci":[float(x) for x in np.percentile(d,[2.5,97.5])],"share_implied_larger":float((d>0).mean())}
    O[k]=o; print("=====",k)
    for a,b in o.items(): print(a,{x:(np.round(y,3).tolist() if not isinstance(y,dict) else {i:np.round(j,3).tolist() for i,j in y.items()}) for x,y in b.items()} if isinstance(b,dict) else np.round(b,3).tolist())
json.dump(O,open("final_guarantee.json","w"),indent=1,default=float)
