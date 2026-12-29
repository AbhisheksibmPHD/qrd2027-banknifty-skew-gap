# Realised asymmetry of bank-specific returns by ownership: robustness; comparison with the option-implied difference; replication of 2013-2021 window
import io,contextlib,json,itertools
s1=open("final_support.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s1[:s1.index("O={}; days=")]); 
O={}; cols=[c for c in R.columns if c in Wt.columns]
be=pd.DataFrame({c:R[c].rolling(252,min_periods=200).cov(RI)/RI.rolling(252,min_periods=200).var() for c in R}).shift(1); E=R.sub(be.mul(RI,axis=0))[cols].where(Wt[cols]>0).loc["2010":]
big=E.loc["2017-10-25"].dropna().round(3).to_dict(); print("bank-specific return 25 Oct 2017",big)
sk=lambda x:((x-x.mean())**3).mean()/x.std(ddof=0)**3
def table(E,h=21,minn=500,only=None):
    H=E if h==1 else E.rolling(h,min_periods=int(h*.85)).sum(); out={}
    for c in E:
        if E[c].notna().sum()<minn or (only and c not in only): continue
        q=H[c].dropna(); out[c]=[sk(q),(q.quantile(.05)+q.quantile(.95)-2*q.median())/(q.quantile(.95)-q.quantile(.05))]
    return pd.DataFrame(out,index=["skew","qskew"]).T
def test(T,v):
    bs=list(T.index); st=[b for b in bs if b in psu]; f=lambda q:T.loc[list(q),v].mean()-T.loc[[b for b in bs if b not in q],v].mean(); a=f(st); al=np.array([f(q) for q in itertools.combinations(bs,len(st))]); return [float(T.loc[st,v].mean()),float(T.loc[[b for b in bs if b not in psu],v].mean()),float(a),float((abs(al)>=abs(a)-1e-12).mean()),len(bs),len(al)]
X17=E.copy(); X17.loc["2017-10-25"]=np.nan
wd=E.copy(); 
for c in wd: lo,hi=wd[c].quantile([.005,.995]); wd[c]=wd[c].clip(lo,hi)
long=[c for c in cols if E[c].notna().sum()>=2500]
for nm,D,kw in (("all_1d",E,dict(h=1)),("all_21d",E,{}),("ex25Oct2017_1d",X17,dict(h=1)),("ex25Oct2017_21d",X17,{}),("winsor_1d",wd,dict(h=1)),("winsor_21d",wd,{}),("long_banks_21d",X17,dict(only=long)),("2010-2017Sep_21d",E.loc[:"2017-09"],{}),("2018-2026_21d",E.loc["2018":],{}),("2013-2021_21d",E.loc["2013":"2021"],{}),("63d",E,dict(h=63))):
    T=table(D,**kw); O[nm]={v:test(T,v) for v in ("skew","qskew")}; print(nm,{v:np.round(x,3).tolist() for v,x in O[nm].items()})
# joint block bootstrap over dates (126-day blocks) of the 21-day skewness difference without 25 Oct 2017
rng=np.random.default_rng(3); A=X17.values; n=len(A); stI=np.array([c in psu for c in cols]); H=X17.rolling(21,min_periods=18).sum().values; bs_=[]
for _ in range(2000):
    s=rng.integers(0,n-126,size=n//126+1); Q=H[(s[:,None]+np.arange(126)).ravel()[:n]]; mu=np.nanmean(Q,0); sd=np.nanstd(Q,0); z=np.nanmean((Q-mu)**3,0)/sd**3; ok=(~np.isnan(Q)).sum(0)>=300; bs_.append(np.nanmean(z[stI&ok])-np.nanmean(z[~stI&ok]))
O["boot"]=[float(np.mean(bs_)),*map(float,np.percentile(bs_,[2.5,97.5])),float((np.array(bs_)<=0).mean())]; print("bootstrap 21d diff",np.round(O["boot"],3))
# option-implied bank-specific skewness by ownership, in skewness units (one volatility point = -0.1638)
fac=-6*np.sqrt(30/365)/.105/100
for k,S in (("NSE",NSL),("BBG",BBS)):
    c_=[c for c in S.columns if c in C.columns]; sp=(S[c_]-(C[c_]**3).mul(S["BANKNIFTY"],axis=0)).where(Wt[c_]>0).loc["2010":]; se=wkm(sp/((1-C[c_]**2)**1.5))*fac; ow=wkm(S[c_].where(Wt[c_]>0).loc["2010":])
    st=[c for c in c_ if c in psu]; pr=[c for c in c_ if c not in psu]; d=(se[st].mean(axis=1)-se[pr].mean(axis=1)).dropna(); O["implied_"+k]=[float(se[st].mean(axis=1).mean()),float(se[pr].mean(axis=1).mean()),*hacm(d,26)[:2]]
    q=wkm(S[c_].where(Wt[c_]>0)).loc["2013":"2021"]; dq=(q[st].mean(axis=1)-q[pr].mean(axis=1)).dropna(); O["window1321_"+k]=hacm(dq,26)[:3]; print(k,"implied specific skewness state, private, diff, se",np.round(O["implied_"+k],3),"raw diff 2013-2021",np.round(O["window1321_"+k],3))
json.dump(O,open("final_support2.json","w"),indent=1,default=float)
