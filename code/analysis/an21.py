import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
src=open("build_ds.py").read(); exec(src.split("days=raw")[0])
exec(open("an4.py").read().split("res=[]")[0])
G=pickle.load(open("gaps.pkl","rb")); D=pickle.load(open("ds.pkl","rb")); W=D["W"]; days=D["days"]; NS,BB=D["nse_sl"],D["bb"]
P=lambda s:print(s,flush=True)
def hacmean(x,L=8):
    x=pd.Series(x).dropna(); f=sm.OLS(x.values,np.ones(len(x))).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return f.params[0],f.bse[0],len(x)
def gap_of(S,Wt=W,cov_min=0.8,cols=None):
    cols=[c for c in (cols or Wt.columns) if c in S.columns]; have=S[cols].notna(); Wc=Wt[cols].reindex(S.index)*have; cov=Wc.sum(axis=1)
    wavg=(Wc*S[cols].fillna(0)).sum(axis=1)/cov.replace(0,np.nan); ok=cov>=cov_min
    return pd.DataFrame({"idx":S["BANKNIFTY"].where(ok),"wavg":wavg.where(ok),"gap":(S["BANKNIFTY"]-wavg).where(ok),"cov":cov}).loc["2010":]
# Bloomberg ATM vols (same spike/flat filter as the skew) and prices
def atm_clean(x):
    f=pd.DataFrame({c:((x[c]/x[c].rolling(5,center=True,min_periods=3).median()-1).abs()>.5)&x[c].notna() for c in IVC}).any(axis=1)
    flat=(x[IVC].nunique(axis=1)==1); return x[IVC[2]].where(~f&~flat)
ATM={}; PX={}
for c,(t,k) in code2bb.items():
    x=panel[k] if t=="p" else extra[k].astype(float); s=code2nse[c]; ATM[s]=atm_clean(x).reindex(days); PX[s]=x["PX_LAST"].reindex(days)
ATM=pd.DataFrame(ATM); PX=pd.DataFrame(PX)
ATM["BANKNIFTY"]=atm_clean(raw["NSEBANK"]).reindex(days); PX["BANKNIFTY"]=raw["NSEBANK"]["PX_LAST"].reindex(days)
nse=pd.read_pickle("../nse/nse_30d.pkl"); NATM=nse.assign(a=nse.iv100*100).pivot(index="date",columns="sym",values="a").reindex(days)
P(f"NSE ATM availability (share of skew days with an NSE ATM vol): {(NATM.reindex(columns=NS.columns).notna()&NS.notna()).sum().sum()/NS.notna().sum().sum():.2f}")
# ---------- F. alternative skew normalisations ----------
P("== F. skew normalisation ==")
T=30/365
for nm,S,A in (("NSE",NS,NATM.reindex(columns=NS.columns).combine_first(ATM.reindex(columns=NS.columns))),("Bloomberg",BB,ATM.reindex(columns=BB.columns))):
    ratio=S/A                                  # (IV90-IV100)/IV100 equivalent
    perSD=(S/0.105)*(A/100)*np.sqrt(T)         # vol points per one standard deviation of log-moneyness
    for lab,X,sc in (("baseline slope, vol points",S,1),("skew / ATM vol (x100)",ratio,100),("skew per SD of moneyness, vol points",perSD,1)):
        g=gap_of(X*sc); m,s,n=hacmean(wk(g.gap)); mi,_,_=hacmean(wk(g.idx)); mw,_,_=hacmean(wk(g.wavg))
        P(f"{nm} | {lab}: index {mi:.3f} members {mw:.3f} gap {m:.3f} se {s:.3f} weeks {n} share>0 {(wk(g.gap).dropna()>0).mean():.2f}")
mean_atm=ATM.loc["2010":].mean(); P("mean Bloomberg ATM vol: index %.1f; members weighted %.1f"%(mean_atm["BANKNIFTY"],(W.loc["2010":]*ATM.reindex(columns=W.columns).loc["2010":]).sum(axis=1).div((W.loc['2010':]*ATM.reindex(columns=W.columns).loc['2010':].notna()).sum(axis=1)).mean()))
# ---------- G. realised volatility and realised correlation ----------
P("== G. realised measures ==")
R=np.log(PX).diff()
def corr_from_vols(sI,sM,Wt):
    cols=[c for c in Wt.columns if c in sM.columns]; have=sM[cols].notna(); Wc=Wt[cols].where(have,0); cov=Wc.sum(axis=1); Wn=Wc.div(cov.replace(0,np.nan),axis=0)
    a=(Wn*sM[cols].fillna(0)).sum(axis=1); b=(Wn**2*sM[cols].fillna(0)**2).sum(axis=1)
    return ((sI**2-b)/(a**2-b)).where(cov>=0.8)
memb=[c for c in PX.columns if c!="BANKNIFTY"]
sd63=R.rolling(63,min_periods=50).std()*np.sqrt(252); rc_back=corr_from_vols(sd63["BANKNIFTY"],sd63[memb],W)
sdf=R[::-1].rolling(21,min_periods=18).std()[::-1].shift(-1)*np.sqrt(252); rc_fwd=corr_from_vols(sdf["BANKNIFTY"],sdf[memb],W)
ic=corr_from_vols(ATM["BANKNIFTY"]/100,ATM[[c for c in ATM.columns if c!="BANKNIFTY"]]/100,W)
rv21=np.log(R["BANKNIFTY"].rolling(21,min_periods=18).std()*np.sqrt(252)*100)
P(f"realised corr (63d back): days {rc_back.notna().sum()} mean {rc_back.mean():.3f}; implied corr (Bloomberg ATM): days {ic.notna().sum()} mean {ic.mean():.3f}; forward 21d realised: mean {rc_fwd.mean():.3f}")
crp=(ic-rc_fwd); m,s,n=hacmean(wk(crp),L=8); P(f"correlation risk premium (implied minus forward realised): mean {m:.3f} se {s:.3f} weeks {n}; share of weeks > 0 {(wk(crp).dropna()>0).mean():.2f}")
vix=np.log(D["ctrl"]["indiavix"]); px=PX["BANKNIFTY"]; r1=np.log(px.resample("W-FRI").last()).diff()*100; r4=np.log(px.resample("W-FRI").last()).diff(4)*100
def ols(y,X,L=8):
    m=pd.concat([y.rename("y"),X],axis=1).dropna(); f=sm.OLS(m["y"],sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return f,len(m)
for meas in ("NSE_slope","BBG_90_100"):
    y=wk(G[meas].gap)
    specs={"realised only":pd.DataFrame({"rcorr63":wk(rc_back),"lnRV21":wk(rv21),"r1":r1,"r4":r4}),
           "realised + VIX":pd.DataFrame({"rcorr63":wk(rc_back),"lnRV21":wk(rv21),"lnVIX":wk(vix),"r1":r1,"r4":r4}),
           "implied corr":pd.DataFrame({"icorr":wk(ic),"lnVIX":wk(vix),"r1":r1,"r4":r4}),
           "CRP":pd.DataFrame({"crp":wk(crp),"lnVIX":wk(vix),"r1":r1,"r4":r4})}
    for k,X in specs.items():
        f,n=ols(y,X.reindex(y.index)); P(f"{meas} | {k}: N {n} R2 {f.rsquared:.3f} | "+"; ".join(f"{c} {f.params[c]:.3f} ({f.bse[c]:.3f}, p {f.pvalues[c]:.3f})" for c in X.columns if c not in ("r1","r4")))
pickle.dump(dict(rc_back=rc_back,rc_fwd=rc_fwd,ic=ic,crp=crp,rv21=rv21,ATM=ATM),open("realised.pkl","wb"))
# ---------- H. lead-lag robustness ----------
P("== H. lead-lag with controls ==")
liq=pickle.load(open("liq.pkl","rb")) if False else None
dvix=wk(vix).diff()
def wald(dy,dx,ctrl,L):
    Z=pd.DataFrame({f"y{k}":dy.shift(k) for k in range(1,L+1)}); X=pd.DataFrame({f"x{k}":dx.shift(k) for k in range(1,L+1)})
    m=pd.concat([dy.rename("y"),Z,X,ctrl],axis=1).dropna(); f=sm.OLS(m["y"],sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":4})
    R_=np.zeros((L,len(f.params)))
    for i,c in enumerate(X.columns): R_[i,list(f.params.index).index(c)]=1
    return float(f.wald_test(R_,scalar=True).pvalue),len(m)
rk=W.rank(axis=1,ascending=False); W5=W.where(rk<=5).fillna(0)
for meas,S in (("NSE",NS),("Bloomberg",BB)):
    base=G["NSE_slope" if meas=="NSE" else "BBG_90_100"]
    top5=gap_of(S,W5,cov_min=0.6)
    for lab,g in (("all members",base),("five largest members",top5)):
        w=pd.DataFrame({"i":wk(g.idx),"m":wk(g.wavg)}).dropna(); d=w.diff()
        C=pd.DataFrame({"r0":r1,**{f"r{k}":r1.shift(k) for k in range(1,5)},**{f"v{k}":dvix.shift(k) for k in range(1,5)},"v0":dvix}).reindex(d.index)
        out=[]
        for L in (2,4):
            p1,n1=wald(d.i,d.m,C,L); p2,n2=wald(d.m,d.i,C,L); out.append(f"L{L}: members->index p {p1:.3f}, index->members p {p2:.3f} (N {n1})")
        cc=[round(d.i.corr(d.m.shift(j)),3) for j in (-2,-1,0,1,2)]
        P(f"{meas}, {lab}, with return and VIX controls: "+" | ".join(out)+f" | cross-corr corr(dIdx_t, dMem_t-j) j=-2..2: {cc}")
