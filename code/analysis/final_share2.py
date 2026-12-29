# The rise in the bank-specific share under other choices (2010-2014 against 2024-2026)
import io,contextlib,json,warnings; warnings.simplefilter("ignore")
s1=open("final_support.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s1[:s1.index("O={}; days=")])
liq=pickle.load(open("liq.pkl","rb")); print(type(liq), list(liq.keys())[:5] if isinstance(liq,dict) else getattr(liq,"shape",None))
def capw(W0,cap):
    W1=W0.div(W0.sum(axis=1),axis=0).fillna(0).values.copy()
    for _ in range(60):
        o=W1>cap+1e-12
        if not o.any(): break
        for i in np.where(o.any(axis=1))[0]:
            r=W1[i]; hi=r>=cap-1e-12; ex=(r[hi]-cap).sum(); r[hi]=cap; lo=(r>0)&~hi
            if lo.any(): r[lo]+=ex*r[lo]/r[lo].sum()
            W1[i]=r
    return pd.DataFrame(W1,index=W0.index,columns=W0.columns)
W0=Wt.copy(); CO=[c for c in Wt.columns if c in C.columns]
def ser(S,W1,win=63,mp=50,covmin=.8,base=None):
    CC=pd.DataFrame({c:R[c].rolling(win,min_periods=mp).corr(RI) for c in CO}); cols=[c for c in CO if c in S.columns]; have=(S[cols].notna()&CC[cols].notna()).loc["2010":]; w=W1.loc["2010":]; tot=w.sum(axis=1); w_=w[cols].where(have,0); cov=w_.sum(axis=1)/tot; wn=w_.div(w_.sum(axis=1).replace(0,np.nan),axis=0); idx=S["BANKNIFTY"].loc["2010":]; good=(cov>=covmin)&idx.notna(); f=lambda q:(wn*q.fillna(0)).sum(axis=1).where(good)
    c=CC[cols].loc["2010":]; D=pd.DataFrame({"idx":idx.where(good),"act":f(S[cols].loc["2010":]),"k3":f(c**3)}); D["sys"]=D.k3*D.idx; D=D.resample("W-FRI").mean().dropna(); D["sp"]=D.act-D.sys; return D
def summ(D,seed=11,n=5000,L=26):
    rng=np.random.default_rng(seed); r=[]; B=[]
    for a,b in (("2010","2014"),("2024","2026")):
        x=D.loc[a:b][["sp","act"]].values; m=len(x); st=rng.integers(0,m,size=(n,m//L+1)); ix=((st[:,:,None]+np.arange(L))%m).reshape(n,-1)[:,:m]; q=x[ix].mean(axis=1); B.append(q[:,0]/q[:,1]); r+=[x[:,0].mean()/x[:,1].mean(),m]
    return {"early":r[0],"late":r[2],"weeks":[r[1],r[3]],"diff":r[2]-r[0],"ci":np.percentile(B[1]-B[0],[2.5,97.5]).tolist()}
O={}
nm=liq["nmax"] if isinstance(liq,dict) and "nmax" in liq else (liq if hasattr(liq,"columns") else None)
for k,S in (("NSE",NSL),("BBG",BBS)):
    o={"baseline":summ(ser(S,W0)),"corr126":summ(ser(S,W0,126,100)),"corr252":summ(ser(S,W0,252,200)),"cap20":summ(ser(S,capw(W0,.20))),"equal":summ(ser(S,(W0>0).astype(float)))}
    t5=W0.where(W0.rank(axis=1,ascending=False)<=5,0); D=ser(S,t5,covmin=.8); o["top5"]=summ(D)
    if k=="NSE" and nm is not None:
        for thr in (6,10):
            S1=S.copy(); cc=[c for c in CO if c in S1.columns and c in nm.columns]; S1[cc]=S1[cc].where(nm.reindex(S1.index)[cc]>=thr); o[f"strikes{thr}"]=summ(ser(S1,W0))
    O[k]=o
    for a,b in o.items(): print(k,a,{x:np.round(y,3).tolist() for x,y in b.items()})
json.dump(O,open("final_share2.json","w"),indent=1,default=float)
