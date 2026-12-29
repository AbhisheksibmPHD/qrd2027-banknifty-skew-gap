# Is the rise in the bank-specific part of member skew real? Tests fixed before running:
# composition (fixed banks, bank effects, leave-one-out), weights (fixed weights), liquidity (strikes), correlation (weight on the bank-specific term) versus skewness itself,
# outliers (Covid window, median), leg test in the index, and sector merger of July 2023. Then one validity test: does the part forecast a bank's own large falls?
import io,contextlib,json,itertools,warnings; warnings.simplefilter("ignore")
s1=open("final_support.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s1[:s1.index("O={}; days=")])
from scipy.stats import t as tt
O={}; fac=-6*np.sqrt(30/365)/.105/100
cols0=[c for c in R.columns if c in Wt.columns]
be=pd.DataFrame({c:R[c].rolling(252,min_periods=200).cov(RI)/RI.rolling(252,min_periods=200).var() for c in R}).shift(1); E=R.sub(be.mul(RI,axis=0))[cols0]
def yrs(ix): return pd.Series((ix-pd.Timestamp("2010-01-01")).days/365.25,index=ix)
def trend(y,L=26,X=None):
    y=y.dropna(); Z=pd.DataFrame({"t":yrs(y.index)}); 
    if X is not None: Z=Z.join(X.reindex(y.index)); 
    Z=Z.dropna(); y=y.reindex(Z.index); f=sm.OLS(y,sm.add_constant(Z)).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return [f.params["t"],f.bse["t"],f.pvalues["t"],len(y)]
def pm(y): return [float(y.loc[a:b].mean()) for a,b in (("2010","2014"),("2015","2019"),("2020","2023"),("2024","2026"))]
def panel(L,y,xs,fe=("b",)):  # bank effects; two-way clustering by bank and month; t with G-1 df
    Z=L[[y]+xs+["b","w"]].dropna().copy(); A=Z[[y]+xs].astype(float).copy()
    for _ in range(60):
        for g in fe: A=A-A.groupby(Z[g]).transform("mean")
    X=A[xs].values; b=np.linalg.lstsq(X,A[y].values,rcond=None)[0]; u=A[y].values-X@b; br=np.linalg.inv(X.T@X)
    def me(g): q=pd.DataFrame(X*u[:,None]).groupby(np.asarray(g)).sum().values; n=len(q); return q.T@q*n/(n-1),n
    mth=Z.w.dt.to_period("Q").astype(str); V=br@(me(Z.b)[0]+me(mth)[0]-me(Z.b+mth)[0])@br; V1=br@me(Z.b)[0]@br; v=np.maximum(np.diag(V),np.diag(V1)); se=np.sqrt(v); G=Z.b.nunique()
    return {x:[float(b[i]),float(se[i]),float(2*tt.sf(abs(b[i]/se[i]),G-1))] for i,x in enumerate(xs)}|{"n":len(Z),"banks":int(G)}
try: ns=NSTR
except NameError: ns=None
for k,S in (("NSE",NSL),("BBG",BBS)):
    c_=[c for c in S.columns if c in C.columns]; com=(C[c_]**3).mul(S["BANKNIFTY"],axis=0); ok=S[c_].notna()&com.notna()&(Wt[c_]>0); raw=S[c_].where(ok).loc["2010":]; cm=com.where(ok).loc["2010":]; sp=raw-cm; ke=((1-C[c_]**2)**1.5).where(ok).loc["2010":]
    w_=Wt[c_].loc["2010":].where(ok.loc["2010":],0); cov=w_.sum(axis=1); wn=w_.div(cov.replace(0,np.nan),axis=0); good=SER[k].gap.reindex(wn.index).notna()&(cov>=.8); A=lambda X:wkm((wn*X.fillna(0)).sum(axis=1).where(good)).dropna(); o={}
    P=A(sp); M=A(raw); K=A(cm); KE=A(ke); IX=wkm(S["BANKNIFTY"].loc["2010":].where(good)).dropna(); o["weighted"]={"trend":trend(P),"trend52":trend(P,52),"periods":pm(P),"member":pm(M),"common":pm(K),"share":[a/b for a,b in zip(pm(P),pm(M))],"trend_member":trend(M),"trend_common":trend(K),"trend_index":trend(IX),"index":pm(IX)}
    o["weight_on_term"]={"periods":pm(KE),"trend":trend(KE)}; Se=(P/KE); o["own_skew"]={"periods":[a/b for a,b in zip(pm(P),pm(KE))],"trend":trend(Se)}
    ws=wkm(sp); cnt=ws.loc["2010":].notna().resample("YE").sum(); pres=[c for c in c_ if (cnt[c]>=26).all()]; o["fixed_banks"]={"banks":pres,"trend":trend(ws[pres].mean(axis=1).where(ws[pres].notna().all(axis=1))),"periods":pm(ws[pres].mean(axis=1))}
    fw=Wt[c_].loc["2010":].mean()[pres]; fw=fw/fw.sum(); o["fixed_weights"]={"trend":trend((ws[pres]*fw).sum(axis=1).where(ws[pres].notna().all(axis=1))),"periods":pm((ws[pres]*fw).sum(axis=1).where(ws[pres].notna().all(axis=1)))}
    o["ex_covid"]=trend(P[(P.index<"2020-02-01")|(P.index>"2021-06-30")]); o["ex_2024_26"]=trend(P.loc[:"2023"]); o["ex_2010_11"]=trend(P.loc["2012":])
    ann=P.groupby(P.index.year).mean(); o["annual"]={int(a):float(b) for a,b in ann.items()}; o["annual_spearman"]=[float(x) for x in __import__("scipy.stats",fromlist=["x"]).spearmanr(ann.index,ann.values)]
    lv=np.log(wkm(DSX["ctrl"]["indiavix"])).rename("lv"); at=wkm(VOL[c_]); X=pd.DataFrame({"lv":lv,"rc":rc,"lrv":lrv}); o["controls"]=trend(P,26,X)
    L=pd.concat({"sp":ws.stack(),"lw":np.log(wkm(Wt[c_].where(Wt[c_]>0))).stack(),"lvol":np.log(at).stack()}|({"ns":np.log(wkm(ns[c_])).stack()} if ns is not None and k=="NSE" else {}),axis=1).reset_index(); L.columns=["w","b"]+list(L.columns[2:]); L=L[(L.w>="2010")&L.sp.notna()]; L["t"]=yrs(pd.DatetimeIndex(L.w)).values
    o["bank_effects"]=panel(L,"sp",["t"]); o["bank_effects_ctl"]=panel(L,"sp",["t","lw","lvol"]+(["ns"] if "ns" in L else []))
    o["by_bank"]={c:trend(ws[c])[:3] for c in c_ if ws[c].notna().sum()>=300}
    loo=[]
    for d in c_:
        q=wn.drop(columns=d); q=q.div(q.sum(axis=1),axis=0); loo.append((d,trend(wkm((q*sp.drop(columns=d).fillna(0)).sum(axis=1).where(good)))[0]))
    o["leave_one_out"]=[min(loo,key=lambda z:z[1]),max(loo,key=lambda z:z[1])]
    st=[c for c in c_ if c in psu]; pr=[c for c in c_ if c not in psu]; o["private"]=[trend(ws[pr].mean(axis=1))[:3],pm(ws[pr].mean(axis=1))]; o["state"]=[trend(ws[st].mean(axis=1))[:3],pm(ws[st].mean(axis=1))]
    # validity: next 21 trading days, bank-specific fall beyond 2 trailing standard deviations; signals = last weekly value, standardised
    F=pd.DataFrame({c:E[c].rolling(21).sum().shift(-21) for c in c_}); sd=E[c_].rolling(252,min_periods=200).std()*np.sqrt(21); z=(F/sd).where(Wt[c_]>0).loc["2010":]
    zf=z.resample("W-FRI").last(); V=pd.concat({"z":zf.stack(),"sp":wkm(sp).stack(),"cm":wkm(cm).stack(),"lvol":np.log(at).stack()},axis=1).dropna().reset_index(); V.columns=["w","b","z","sp","cm","lvol"]; V["crash"]=(V.z<-2)*100.; V["boom"]=(V.z>2)*100.; V["asym"]=V.crash-V.boom
    for c in ("sp","cm"): V[c]=V[c].clip(*V[c].quantile([.005,.995])); V[c]=V[c]/V[c].std()
    o["forecast"]={y:panel(V,y,["sp","cm","lvol"],("w",)) for y in ("crash","boom","asym")}|{"base":[float(V.crash.mean()),float(V.boom.mean())]}|{y+"_bankfe":panel(V,y,["sp","cm","lvol"],("w","b")) for y in ("crash","boom","asym")}
    O[k]=o; print("=====",k)
    for a,b in o.items(): print(a,json.dumps(b,default=lambda z:float(z)) if not isinstance(b,(list,)) else b)
json.dump(O,open("final_growth.json","w"),indent=1,default=float)
