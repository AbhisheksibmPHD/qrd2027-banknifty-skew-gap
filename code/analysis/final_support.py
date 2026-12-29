# Ownership difference in the bank-specific part of skew: common versus specific, put and call side, realised tails, news about state support.
# Events and predicted signs were fixed before estimation. D = state-owned minus private (bank-specific part, volatility points).
import io,contextlib,json,itertools
s0=open("final_law.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s0[:s0.rindex('for k,S in (("NSE"')])
psu=["BANKBARODA","BANKINDIA","CANBK","PNB","SBIN","UNIONBANK"]
EV=[("Indradhanush capital plan","2015-08-14",-1),("FRDI Bill introduced (bail-in clause)","2017-08-10",1),("Recapitalisation of INR 2.11 trillion","2017-10-24",-1),("FRDI Bill withdrawn","2018-08-07",-1),("Merger of ten state-owned banks","2019-08-30",-1),("Yes Bank moratorium","2020-03-05",-1),("Budget plan to privatise two state-owned banks","2021-02-01",1)]
O={}; days=DSX["days"]
def perm(T,labs):
    bs=list(T.columns); f=lambda l:(T[[b for b in bs if b in l]].mean(axis=1)-T[[b for b in bs if b not in l]].mean(axis=1)).mean(); a=f(set(labs)); n=len([b for b in bs if b in labs]); al=np.array([f(set(z)) for z in itertools.combinations(bs,n)]); return float(a),float((abs(al)>=abs(a)).mean()),len(al)
for k,S in (("NSE",NSL),("BBG",BBS)):
    cols=[c for c in S.columns if c in C.columns]; m=(Wt[cols]>0); st=[c for c in cols if c in psu]; pr=[c for c in cols if c not in psu]
    com=(C[cols]**3).mul(S["BANKNIFTY"],axis=0); ok=S[cols].notna()&com.notna()&m; raw=S[cols].where(ok).loc["2010":]; cm=com.where(ok).loc["2010":]; sp=raw-cm
    dif=lambda X:(X[st].mean(axis=1)-X[pr].mean(axis=1))
    o={"state_banks":st,"private_banks":pr}
    for nm,X in (("raw",raw),("common",cm),("specific",sp)):
        w=wkm(X).dropna(how="all"); o[nm]=[*hacm(dif(w).dropna(),26)[:3],float(w[st].mean(axis=1).mean()),float(w[pr].mean(axis=1).mean())]
    D=dif(sp); d=D.dropna()
    def chg(t,L):
        i=d.index.searchsorted(pd.Timestamp(t),side="right"); a,b=d.iloc[max(0,i-L):i],d.iloc[i:i+L]
        return np.nan if len(a)<L*.7 or len(b)<L*.7 or (b.index[-1]-a.index[0]).days>L*3.2 else b.mean()-a.mean()
    for L in (10,20,40):
        ev=[chg(t,L) for _,t,_ in EV]; sg=np.array([s for *_,s in EV]); near=[pd.Timestamp(t) for _,t,_ in EV]
        pool=np.array([chg(t,L) for t in d.index if all(abs((t-n).days)>L*1.6 for n in near)]); pool=pool[~np.isnan(pool)]
        rng=np.random.default_rng(7); sims=np.array([(rng.choice(pool,len(EV))*sg).mean() for _ in range(20000)]); stat=float(np.nanmean(np.array(ev)*sg))
        o[f"ev{L}"]=dict(change=[float(x) for x in ev],p=[float((abs(pool)>=abs(x)).mean()) for x in ev],signed_mean=stat,p_one=float((sims>=stat).mean()),p_two=float((abs(sims)>=abs(stat)).mean()),right=int(sum(np.array(ev)*sg>0)),pool=len(pool),pool_sd=float(pool.std()))
    O[k]=o; print(k,"state",st,"private",pr); 
    for nm in ("raw","common","specific"): print("  ",nm,np.round(o[nm],3).tolist())
    for L in (10,20,40): e=o[f"ev{L}"]; print("  events",L,"change",np.round(e["change"],2).tolist(),"p",np.round(e["p"],2).tolist(),"signed mean %.3f p1 %.3f right %d/7 pool %d sd %.2f"%(e["signed_mean"],e["p_one"],e["right"],e["pool"],e["pool_sd"]))
# put side and call side (volatility points, 30 days): Bloomberg 90/100/110, NSE 95/100/105
n30=pd.read_pickle("../nse/nse_30d.pkl"); P=lambda c:n30.pivot(index="date",columns="sym",values=c)*100
bb={}
for m_ in ("90.0","95.0","100.0","105.0","110.0"):
    bb[m_]=pd.DataFrame({code2nse[c]:(panel[k] if t=="p" else extra[k])[f"30DAY_IMPVOL_{m_}%MNY_DF"].astype(float) for c,(t,k) in code2bb.items()})
for nm,lo,at,hi in (("NSE 95/105",P("iv95"),P("iv100"),P("iv105")),("BBG 90/110",bb["90.0"],bb["100.0"],bb["110.0"]),("BBG 95/105",bb["95.0"],bb["100.0"],bb["105.0"])):
    cols=[c for c in at.columns if c in C.columns]; m=(Wt.reindex(at.index)[cols]>0); st=[c for c in cols if c in psu]; pr=[c for c in cols if c not in psu]; r={}
    for w,X in (("put",(lo-at)[cols]),("call",(at-hi)[cols]),("atm",at[cols])):
        X=X.where(m&X.notna()); X=X.where(X.abs()<(200 if w=="atm" else 25)); W_=wkm(X.loc["2010":]).dropna(how="all"); q=(W_[st].mean(axis=1)-W_[pr].mean(axis=1)).dropna(); r[w]=[*hacm(q,26)[:3],float(W_[st].mean(axis=1).mean()),float(W_[pr].mean(axis=1).mean())]; pw_=perm(W_,psu); r[w+"_perm"]=pw_[1]
    O["wing_"+nm]=r; print(nm,{a:np.round(b,3).tolist() for a,b in r.items()})
# realised tails of bank-specific returns: residual from a rolling 252-day regression on the index, scaled by its own rolling volatility
be=pd.DataFrame({c:R[c].rolling(252,min_periods=200).cov(RI)/RI.rolling(252,min_periods=200).var() for c in R}).shift(1); E=R.sub(be.mul(RI,axis=0)); Z=E/E.rolling(63,min_periods=50).std().shift(1)
cols=[c for c in R.columns if c in Wt.columns]; mk=(Wt[cols]>0); z=Z[cols].where(mk).loc["2010":]; e=E[cols].where(mk).loc["2010":]
E21=e.rolling(21,min_periods=18).sum(); 
rows={}
for c in cols:
    x=e[c].dropna(); y=z[c].dropna()
    if len(x)<500: continue
    q=E21[c].dropna(); rows[c]=dict(n=len(x),state=c in psu,sk1=float(((x-x.mean())**3).mean()/x.std(ddof=0)**3),sk21=float(((q-q.mean())**3).mean()/q.std(ddof=0)**3),med21=float((q.quantile(.05)+q.quantile(.95)-2*q.median())/(q.quantile(.95)-q.quantile(.05))),dn=float((y<-3).mean()*100),up=float((y>3).mean()*100),minr=float(x.min()),maxr=float(x.max()))
T=pd.DataFrame(rows).T; print(T.astype({"state":bool}).round(3).to_string()); T["net"]=T.dn-T.up; r={}
bs=list(T.index); ns=int(T.state.sum())
for v in ("sk1","sk21","med21","dn","up","net"):
    x=T[v].astype(float); a=x[T.state.astype(bool)].mean()-x[~T.state.astype(bool)].mean(); al=np.array([x[list(q)].mean()-x[[b for b in bs if b not in q]].mean() for q in itertools.combinations(bs,ns)]); r[v]=[float(x[T.state.astype(bool)].mean()),float(x[~T.state.astype(bool)].mean()),float(a),float((abs(al)>=abs(a)).mean())]; print("realised",v,np.round(r[v],3).tolist())
O["realised"]=r; O["realised_banks"]=len(bs); json.dump(O,open("final_support.json","w"),indent=1,default=float)
