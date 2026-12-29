# Covid-19 widening of the ownership difference: other windows, placebo windows, monthly path; seed fixed
import io,contextlib,json,warnings; warnings.simplefilter("ignore")
s1=open("final_support.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s1[:s1.index("O={}; days=")])
O={}
for k,S in (("NSE",NSL),("BBG",BBS)):
    c_=[c for c in S.columns if c in C.columns]; st=[c for c in c_ if c in psu]; pr=[c for c in c_ if c not in psu]
    com=(C[c_]**3).mul(S["BANKNIFTY"],axis=0); ok=S[c_].notna()&com.notna()&(Wt[c_]>0); sp=(S[c_]-com).where(ok).loc["2010":]; W=wkm(sp); d=(W[st].mean(axis=1)-W[pr].mean(axis=1)).dropna(); o={}
    for nm,a,b in (("Feb-Jul 2020","2020-02-01","2020-07-31"),("Mar-Jun 2020","2020-03-01","2020-06-30"),("Feb-Dec 2020","2020-02-01","2020-12-31")):
        x=d.loc["2018":"2022"]; i=(x.index>=a)&(x.index<=b); f=sm.OLS(x.values,sm.add_constant(i.astype(float))).fit(cov_type="HAC",cov_kwds={"maxlags":26}); o[nm]=[f.params[1],f.bse[1],f.pvalues[1],int(i.sum())]
    dev=[]; ix=d.index
    for s in range(104,len(d)-130):   # same 26-week window against the surrounding five years, one start every week, windows not touching 2020-21
        w=d.iloc[s:s+26]; e=d.iloc[max(0,s-104):s+156].drop(w.index); 
        if w.index[-1]<pd.Timestamp("2020-02-01") or w.index[0]>pd.Timestamp("2021-06-30"): dev.append(w.mean()-e.mean())
    dev=np.array(dev); o["placebo"]={"n":len(dev),"share_abs":float((np.abs(dev)>=abs(o["Feb-Jul 2020"][0])).mean()),"share_low":float((dev<=o["Feb-Jul 2020"][0]).mean()),"min":float(dev.min()),"max":float(dev.max())}
    m=d.loc["2019-10":"2021-06"].resample("ME").mean(); o["monthly"]={str(a.date())[:7]:round(float(b),2) for a,b in m.items()}
    g=W.loc["2018":"2022"]; i=(g.index>="2020-02-01")&(g.index<="2020-07-31"); o["legs"]={"state":[float(g[st].mean(axis=1)[i].mean()),float(g[st].mean(axis=1)[~i].mean())],"private":[float(g[pr].mean(axis=1)[i].mean()),float(g[pr].mean(axis=1)[~i].mean())]}
    lo=[]
    for q in c_:
        s2=[c for c in st if c!=q]; p2=[c for c in pr if c!=q]; x=(W[s2].mean(axis=1)-W[p2].mean(axis=1)).loc["2018":"2022"]; j=(x.index>="2020-02-01")&(x.index<="2020-07-31"); lo.append((q,float(x[j].mean()-x[~j].mean())))
    o["loo"]=[min(lo,key=lambda z:z[1]),max(lo,key=lambda z:z[1])]; O[k]=o; print(k,json.dumps(o,default=float))
json.dump(O,open("final_covid.json","w"),indent=1,default=float)
