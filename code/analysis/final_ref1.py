# (A) Split of member skew with option-implied correlations (Buss-Vilkov form); (B) the same with weights capped at 20% in the index variance
import io,contextlib,json,warnings; warnings.simplefilter("ignore")
s1=open("final_support.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s1[:s1.index("O={}; days=")])
RLX=pickle.load(open("realised.pkl","rb")); ATM=RLX["ATM"]/100
PE=(("2010","2014"),("2015","2019"),("2020","2023"),("2024","2026")); O={}
banks=[c for c in Wt.columns if c in R.columns and c in ATM.columns]; print("banks",len(banks),banks)
days=[d for d in Wt.index if d>=pd.Timestamp("2010-01-01") and d in R.index]
RA=R[banks].values; pos={d:i for i,d in enumerate(R.index)}
def cap(w,c):
    w=w/w.sum()
    if c is None or c*len(w)<=1: return w
    for _ in range(100):
        o=w>c+1e-12
        if not o.any(): break
        ex=(w[o]-c).sum(); w=w.copy(); w[o]=c; u=w<c-1e-12; w[u]+=ex*w[u]/w[u].sum()
    return w
def implied(capw=None,win=63,mp=50):
    out=pd.DataFrame(np.nan,index=days,columns=banks); info=[]
    for d in days:
        i=pos[d]
        if i<win-1: continue
        w=Wt.loc[d,banks].values.astype(float); s=ATM[banks].loc[d].values.astype(float) if d in ATM.index else np.full(len(banks),np.nan); sI=ATM["BANKNIFTY"].get(d,np.nan)
        X=RA[i-win+1:i+1]; n=np.isfinite(X).sum(0); full=np.nansum(Wt.loc[d].values.astype(float))
        g=np.isfinite(w)&(w>0)&np.isfinite(s)&(s>0)&(n>=mp)
        if not np.isfinite(sI) or g.sum()<3 or w[g].sum()/full<.8: continue
        C=pd.DataFrame(X[:,g]).corr(min_periods=mp).values
        if not np.isfinite(C).all(): continue
        ww=cap(w[g],capw); a=ww*s[g]; S1=a@C@a; S0=a.sum()**2; SD=(a**2).sum(); T=sI**2
        if T>=S1: k=(T-S1)/(S0-S1); Q=C+k*(1-C); up=1
        else: k=(S1-T)/(S1-SD); Q=C*(1-k)+k*np.eye(len(a)); up=0
        if k>1 or k<0: info.append((d,k,up,np.nan,np.nan,0)); continue
        ri=(Q@a)/sI; out.loc[d,np.array(banks)[g]]=ri
        off=~np.eye(len(a),dtype=bool); aa=np.outer(a,a)
        info.append((d,k,up,(aa*Q)[off].sum()/aa[off].sum(),(aa*C)[off].sum()/aa[off].sum(),1))
    return out,pd.DataFrame(info,columns=["d","k","up","rhoQ","rhoP","ok"]).set_index("d")
def build2(S,k,CC):
    ok=SER[k].gap.notna(); cols=[c for c in banks if c in S.columns]
    have=(S[cols].notna()&CC[cols].reindex(S.index).notna()).loc["2010":]; w_=Wt[cols].loc["2010":].where(have,0); cov=w_.sum(axis=1); wn=w_.div(cov.replace(0,np.nan),axis=0); good=ok&(cov>=.8)
    c=CC[cols].reindex(S.index).loc["2010":]; f=lambda q:(wn*q.fillna(0)).sum(axis=1).where(good); idx=S["BANKNIFTY"].loc["2010":].where(good)
    D=pd.DataFrame({"idx":idx,"act":f(S[cols].loc["2010":]),"r":f(c),"k3":f(c**3),"ke":f((1-c**2)**1.5),"sys":f(c**3)*idx}).resample("W-FRI").mean().dropna(); D["sp"]=D.act-D.sys; return D
def summ(D,seed=11):
    o={}; rng=np.random.default_rng(seed); B={}
    def bs(a,b,n=5000,L=26):
        x=D.loc[a:b][["sp","act"]].values; m=len(x); st=rng.integers(0,m,size=(n,m//L+1)); ix=((st[:,:,None]+np.arange(L))%m).reshape(n,-1)[:,:m]; q=x[ix].mean(axis=1); return q[:,0]/q[:,1]
    for a,b in PE: q=D.loc[a:b]; B[a]=bs(a,b); o[a]=dict(weeks=len(q),act=q.act.mean(),sys=q.sys.mean(),sp=q.sp.mean(),share=q.sp.mean()/q.act.mean(),ci=np.percentile(B[a],[2.5,97.5]).tolist(),r=q.r.mean(),k3=q.k3.mean())
    d=B["2024"]-B["2010"]; o["change"]=dict(diff=o["2024"]["share"]-o["2010"]["share"],ci=np.percentile(d,[2.5,97.5]).tolist())
    z=D[(D.index<"2015")|(D.index>="2024")]; f=sm.OLS(z.sp.values,sm.add_constant((z.index>="2024").astype(float))).fit(cov_type="HAC",cov_kwds={"maxlags":26}); o["rise"]=[f.params[1],f.bse[1],f.pvalues[1]]
    o["full"]=dict(weeks=len(D),act=D.act.mean(),sys=D.sys.mean(),sp=D.sp.mean(),share=D.sp.mean()/D.act.mean(),r=D.r.mean(),k3=D.k3.mean())
    f=sm.OLS(D.act,D[["sys","ke"]]).fit(cov_type="HAC",cov_kwds={"maxlags":26}); o["law"]=[f.params["sys"],f.bse["sys"],float(f.t_test("sys = 1").pvalue),f.params["ke"],f.bse["ke"]]
    return o
real=pd.DataFrame({c:R[c].rolling(63,min_periods=50).corr(RI) for c in banks})
SR=pickle.load(open("share_series.pkl","rb"))
for nm,cp in (("uncapped",None),("cap20",.20)):
    Q,I=implied(cp); O["info_"+nm]=dict(days=len(I),dropped=int((I.ok==0).sum()),share_up=float(I[I.ok==1].up.mean()),rhoQ=float(I.rhoQ.mean()),rhoP=float(I.rhoP.mean()),maxR=float(np.nanmax(Q.values)),minR=float(np.nanmin(Q.values)),above1=int((Q.values>1).sum()))
    for a,b in PE: O["info_"+nm][a]=[float(I.loc[a:b].rhoQ.mean()),float(I.loc[a:b].rhoP.mean())]
    print(nm,json.dumps(O["info_"+nm]))
    pickle.dump(Q,open(f"implied_R_{nm}.pkl","wb"))
    for k,S in (("NSE",NSL),("BBG",BBS)):
        D=build2(S,k,Q); O[f"{k}_{nm}"]=summ(D); print(k,nm,json.dumps(O[f"{k}_{nm}"],default=lambda x:float(x)))
        # same weeks and days, realised correlation
        D0=build2(S,k,real.where(Q.reindex(real.index).notna())); O[f"{k}_{nm}_same_days_realised"]=summ(D0); print("   realised, same days",json.dumps(O[f"{k}_{nm}_same_days_realised"],default=float))
for k,S in (("NSE",NSL),("BBG",BBS)):
    D=build2(S,k,real); print("CHECK baseline",k,len(D),D.sp.mean(),SR[k].sp.mean(),np.abs(D.sp-SR[k].sp).max())
json.dump(O,open("final_ref1.json","w"),indent=1,default=float)
