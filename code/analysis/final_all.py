# Single source for every number in the revised manuscript (corrected NSE data; index, member and gap on identical days)
import pickle, json, re, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
exec(open("an4.py").read().split("res=[]")[0])      # defines reg(), wk(), vix, ds, raw, W (not reused below)
GP=pickle.load(open("gaps.pkl","rb")); DSX=pickle.load(open("ds.pkl","rb")); RL=pickle.load(open("realised.pkl","rb"))
Wt=DSX["W"]; NSL=DSX["nse_sl"]; BBS=DSX["bb"]; RAWX=pickle.load(open("raw.pkl","rb"))
O={}; P=lambda *a:print(*a,flush=True)
def hacm(x,L=8):
    x=pd.Series(x).dropna(); f=sm.OLS(x.values,np.ones(len(x))).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return f.params[0],f.bse[0],len(x),f.tvalues[0]
def ols(y,X,L=8):
    m=pd.concat([y.rename("y"),X],axis=1).dropna(); f=sm.OLS(m["y"],sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return f,len(m)
# ---------- matched-day series ----------
SER={}; WKS={}
for key,meas in (("NSE","NSE_slope"),("BBG","BBG_90_100")):
    g=GP[meas]; ok=g.gap.notna()
    s=pd.DataFrame({"idx":g.idx.where(ok),"mem":g.wavg.where(ok),"gap":g.gap,"cov":g["cov"].where(ok)}).loc["2010":]
    assert np.nanmax(np.abs(s.idx-s.mem-s.gap))<1e-9 and (s.idx.notna()==s.gap.notna()).all() and (s.mem.notna()==s.gap.notna()).all()
    SER[key]=s; w=s.resample("W-FRI").mean(); w=w[w.gap.notna()]; WKS[key]=w
    assert np.nanmax(np.abs(w.idx-w.mem-w.gap))<1e-9
P("identity idx - mem = gap holds daily and weekly on both measures")
# ---------- Table 2 ----------
for key,w in WKS.items():
    m,se,n,t=hacm(w.gap); q=w.gap.quantile([.25,.5,.75]).values
    O[f"T2_{key}"]=dict(weeks=n,first=str(w.index[0].date()),last=str(w.index[-1].date()),idx=(w.idx.mean(),w.idx.std()),mem=(w.mem.mean(),w.mem.std()),gap=(w.gap.mean(),w.gap.std()),
        q=list(q),pos=(w.gap>0).mean(),cov=w["cov"].mean(),hac=(m,se,m-1.959964*se,m+1.959964*se,t),ratio=w.gap.mean()/w.idx.mean())
    P(key,"T2",{k:(np.round(v,3) if not isinstance(v,str) else v) for k,v in O[f"T2_{key}"].items()})
# ---------- Table 3: agreement between sources ----------
J=pd.concat({f"{c}_{k}":WKS[k][c] for k in ("NSE","BBG") for c in ("idx","mem","gap")},axis=1).dropna(); Dd=J.diff().dropna()
t3={}
for c in ("idx","mem","gap"):
    t3[c]=dict(cl=J[f"{c}_NSE"].corr(J[f"{c}_BBG"]),cc=Dd[f"{c}_NSE"].corr(Dd[f"{c}_BBG"]),mN=J[f"{c}_NSE"].mean(),mB=J[f"{c}_BBG"].mean())
dec={}
for lab,X in (("levels",J),("changes",Dd)):
    a=X.idx_NSE-X.idx_BBG; b=X.mem_NSE-X.mem_BBG; v=(a-b).var(); dec[lab]=(a.var()/v,b.var()/v,-2*np.cov(a,b)[0,1]/v)
O["T3"]=dict(weeks=len(J),rows=t3,dec=dec,meandiff=((J.gap_NSE-J.gap_BBG).mean(),(J.idx_NSE-J.idx_BBG).mean(),(J.mem_NSE-J.mem_BBG).mean()))
yc=J.groupby(J.index.year).apply(lambda g:g.idx_NSE.corr(g.idx_BBG)); O["T3"]["idx_corr_year"]=(yc.min(),int(yc.idxmin()),yc.max(),int(yc.idxmax()))
P("T3",O["T3"])
# ---------- Table 4: subperiods ----------
O["T4"]={}
for a,b in (("2010","2014"),("2015","2019"),("2020","2023"),("2024","2026"),("2010","2026")):
    O["T4"][f"{a}-{b}"]={k:hacm(WKS[k].gap.loc[a:b])[:3] for k in WKS}
P("T4",O["T4"])
# ---------- Table 5: conventions ----------
nse30=pd.read_pickle("../nse/nse_30d.pkl"); NATM=nse30.assign(a=nse30.iv100*100).pivot(index="date",columns="sym",values="a").reindex(NSL.index)
BATM=RL["ATM"]
def gapx(S,cov_min=0.8,Wuse=Wt):
    cols=[c for c in Wuse.columns if c in S.columns]; have=S[cols].notna(); Wc=Wuse[cols].reindex(S.index)*have; cov=Wc.sum(axis=1)
    mem=(Wc*S[cols].fillna(0)).sum(axis=1)/cov.replace(0,np.nan); ok=(cov>=cov_min)&S["BANKNIFTY"].notna()
    d=pd.DataFrame({"idx":S["BANKNIFTY"].where(ok),"mem":mem.where(ok)}).loc["2010":]; d["gap"]=d.idx-d.mem
    w=d.resample("W-FRI").mean(); return w[w.gap.notna()]
T=30/365; O["T5"]={}
for key,S,A in (("NSE",NSL,NATM.reindex(columns=NSL.columns).combine_first(BATM.reindex(columns=NSL.columns))),("BBG",BBS,BATM.reindex(columns=BBS.columns))):
    if key=="NSE":
        used=(S.notna()&A.notna()); fromN=(S.notna()&NATM.reindex(columns=S.columns).notna()); O["T5_NSE_share_own_atm"]=float(fromN.sum().sum()/used.sum().sum())
    for lab,X in (("baseline",S),("ratio",100*S/A),("perSD",(S/0.105)*(A/100)*np.sqrt(T))):
        w=gapx(X); m,se,n,_=hacm(w.gap); O["T5"][f"{key}_{lab}"]=dict(idx=w.idx.mean(),mem=w.mem.mean(),gap=m,se=se,weeks=n,pos=(w.gap>0).mean())
amem=(Wt*BATM.reindex(columns=Wt.columns)).sum(axis=1)/(Wt*BATM.reindex(columns=Wt.columns).notna()).sum(axis=1).replace(0,np.nan)
O["T5_atm"]=(BATM["BANKNIFTY"].loc["2010":].mean(),amem.loc["2010":].mean())
P("T5",O["T5"],O["T5_atm"],O["T5_NSE_share_own_atm"])
# ---------- Table 6: co-movement ----------
lvix=np.log(DSX["ctrl"]["indiavix"]); px=RAWX["NSEBANK"]["PX_LAST"]; pw=np.log(px.resample("W-FRI").last()); r1=pw.diff()*100; r4=pw.diff(4)*100
rc=RL["rc_back"].resample("W-FRI").mean(); lrv=RL["rv21"].resample("W-FRI").mean(); icr=RL["ic"].resample("W-FRI").mean(); lv=lvix.resample("W-FRI").mean()
specs={"1":{"lnVIX":lv},"2":{"rcorr":rc,"lnRV":lrv},"3":{"rcorr":rc,"lnRV":lrv,"lnVIX":lv},"4":{"icorr":icr,"lnVIX":lv}}
O["T6"]={}
for key,w in WKS.items():
    for k,v in specs.items():
        f,n=ols(w.gap,pd.DataFrame({**v,"r1":r1,"r4":r4}).reindex(w.index))
        O["T6"][f"{key}_{k}"]=dict(coef={c:(f.params[c],f.bse[c],f.pvalues[c]) for c in f.params.index},N=n,R2=f.rsquared)
    f,n=ols(w.gap,pd.DataFrame({"rcorr":rc}).reindex(w.index)); O["T6"][f"{key}_uni"]=(f.params["rcorr"],f.bse["rcorr"],f.params["const"],n)
rcs=rc.loc["2010":].dropna(); O["rc_stats"]=(rcs.mean(),rcs.std(),len(rcs))
crp=(RL["ic"]-RL["rc_fwd"]).loc["2010":"2026-11-30"].resample("W-FRI").mean().dropna(); m,se,n,_=hacm(crp)
O["crp"]=dict(mean=m,se=se,weeks=n,pos=(crp>0).mean(),ic=RL["ic"].loc["2010":"2026-11-30"].resample("W-FRI").mean().dropna().mean(),rf=RL["rc_fwd"].loc["2010":"2026-11-30"].resample("W-FRI").mean().dropna().mean())
P("T6",json.dumps(O["T6"],default=float)[:1500]); P("rc",O["rc_stats"],"crp",O["crp"])
# ---------- Table 7: order of adjustment ----------
dlv=lv.diff()
def wald(dy,dx,ctrl,L):
    Z=pd.DataFrame({f"y{k}":dy.shift(k) for k in range(1,L+1)}); X=pd.DataFrame({f"x{k}":dx.shift(k) for k in range(1,L+1)})
    m=pd.concat([dy.rename("y"),Z,X]+([ctrl] if ctrl is not None else []),axis=1).dropna(); f=sm.OLS(m["y"],sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":4})
    R=np.zeros((L,len(f.params)))
    for i,c in enumerate(X.columns): R[i,list(f.params.index).index(c)]=1
    return float(f.wald_test(R,scalar=True).pvalue),len(m)
rk=Wt.rank(axis=1,ascending=False); W5=Wt.where(rk<=5).fillna(0)
O["T7"]={}
for key,S in (("NSE",NSL),("BBG",BBS)):
    for lab,w in (("all",WKS[key]),("top5",gapx(S,cov_min=0.6,Wuse=W5))):
        d=w[["idx","mem"]].diff(); C=pd.DataFrame({"r0":r1,**{f"r{k}":r1.shift(k) for k in range(1,5)},"v0":dlv,**{f"v{k}":dlv.shift(k) for k in range(1,5)}}).reindex(d.index)
        for L in (1,2,4):
            res=[]
            for ctl in (None,C):
                p1,n1=wald(d.idx,d.mem,ctl,L); p2,n2=wald(d.mem,d.idx,ctl,L); res.append((p1,p2,n1))
            O["T7"][f"{key}_{lab}_{L}"]=res
        if lab=="all": O["T7"][f"{key}_xc"]=[d.idx.corr(d.mem.shift(j)) for j in (-2,-1,0,1,2)]
P("T7",O["T7"])
# ---------- Table 8: expiry changes ----------
EV16=pd.Timestamp("2016-05-27"); A24,E24=pd.Timestamp("2024-10-01"),pd.Timestamp("2024-11-20")
pl24=list(pd.date_range("2012-07-06","2022-09-30",freq="W-FRI"))
pl16=[t for t in pl24 if not (pd.Timestamp("2014-05-01")<=t<=pd.Timestamp("2018-06-30")) and t<pd.Timestamp("2022-11-01")-pd.Timedelta(weeks=104)]
O["n_placebo"]=(len(pl24),len(pl16))
OUTC={}
for key,S in (("NSE",NSL),("BBG",BBS)):
    w=WKS[key].asfreq("W-FRI"); OUTC[f"gap_{key}"]=w.gap; OUTC[f"idx_{key}"]=w.idx; OUTC[f"mem_{key}"]=w.mem; OUTC[f"bnn_{key}"]=wk(S["BANKNIFTY"]-S["NIFTY"])
O["T8"]={}
for k,y in OUTC.items():
    for ev,(a,e),pls,shift in (("2024",(A24,E24),pl24,pd.Timedelta(weeks=7)),("2016",(EV16,EV16),pl16,pd.Timedelta(0))):
        b,se,p,n=reg(y,a,e); pl=np.array([reg(y,t,t+shift)[0] for t in pls])
        O["T8"][f"{k}_{ev}"]=dict(b=b,se=se,p=p,n=n,share=float(np.mean(np.abs(pl)>=abs(b))),npl=len(pl))
    P(k,{ev:np.round([O['T8'][f'{k}_{ev}'][z] for z in ('b','se','p','n','share')],3).tolist() for ev in ("2024","2016")})
# ---------- composition checks ----------
EQ=(Wt>0).astype(float).div((Wt>0).sum(axis=1),axis=0)
for key,S in (("NSE",NSL),("BBG",BBS)):
    we=gapx(S,Wuse=EQ); wf=WKS[key]; O[f"eq_{key}"]=dict(mem_float=wf.mem.mean(),mem_equal=we.mem.mean(),gap_equal=we.gap.mean(),weeks=len(we))
P("eq",O["eq_NSE"],O["eq_BBG"])
# ---------- 20% cap ----------
def capW(Wb,cap):
    A=Wb.values.copy()
    for _ in range(50):
        over=A>cap+1e-12
        if not over.any(): break
        ex=np.where(over,A-cap,0).sum(axis=1,keepdims=True); A=np.where(over,cap,A); room=np.where(A<cap-1e-12,A,0); tot=room.sum(axis=1,keepdims=True); A=A+np.where(tot>0,room/np.where(tot>0,tot,1)*ex,0)
    return pd.DataFrame(A,index=Wb.index,columns=Wb.columns)
W20=capW(Wt,0.20)
for key,S in (("NSE",NSL),("BBG",BBS)):
    w=gapx(S,Wuse=W20); m,se,n,_=hacm(w.gap)
    f,_=ols(w.gap,pd.DataFrame({"rcorr":rc,"lnRV":lrv,"r1":r1,"r4":r4}).reindex(w.index))
    d=w[["idx","mem"]].diff(); ll={L:(wald(d.idx,d.mem,None,L)[0],wald(d.mem,d.idx,None,L)[0]) for L in (2,4)}
    wa=w.asfreq("W-FRI"); e24=reg(wa.gap,A24,E24); e16=reg(wa.gap,EV16,EV16)
    O[f"cap20_{key}"]=dict(mean=m,se=se,weeks=n,rcorr=(f.params["rcorr"],f.bse["rcorr"],f.pvalues["rcorr"]),ll=ll,e24=e24,e16=e16)
    P("cap20",key,O[f"cap20_{key}"])
pickle.dump(dict(WKS=WKS,rc=rc),open("final_series.pkl","wb"))
json.dump(O,open("final_all.json","w"),indent=1,default=lambda x:float(x) if np.isscalar(x) else str(x))
P("DONE")
