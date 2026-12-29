# Table A2 (co-movement by leg and specification) and Table A3 (order of adjustment with the lagged gap)
import io,contextlib,json
fa=open("final_all.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(fa.split("# ---------- Table 2")[0])
exec(fa.split("# ---------- Table 5: conventions ----------")[1].split("T=30/365")[0]); exec(fa[fa.index("def capW"):fa.index("W20=capW")])
wkm=lambda s:s.resample("W-FRI").mean(); px=RAWX["NSEBANK"]["PX_LAST"]; pw=np.log(px.resample("W-FRI").last()); r1=pw.diff()*100; r4=pw.diff(4)*100; rc=wkm(RL["rc_back"]); lrv=wkm(RL["rv21"])
W20=capW(Wt,.20); W5=Wt.where(Wt.rank(axis=1,ascending=False)<=5).fillna(0); Q={"A2":{},"A3":{},"H1":{},"P":{}}
for k,w in WKS.items():
    X=pd.DataFrame({"rcorr":rc,"lnRV":lrv,"r1":r1,"r4":r4}).reindex(w.index); D=pd.get_dummies(X.index.year,drop_first=True).astype(float); D.index=X.index; D.columns=[f"y{c}" for c in D.columns]
    def g(y,X,L=26): f,n=ols(y,X,L); return [f.params.rcorr,f.bse.rcorr,f.pvalues.rcorr,n]
    ex=~((w.index>="2020-02-01")&(w.index<="2021-06-30"))
    Q["A2"][k]={"gap_8":g(w.gap,X,8),"gap_26":g(w.gap,X),"idx":g(w.idx,X),"mem":g(w.mem,X),"yearFE":g(w.gap,X.join(D)),"2010-2014":g(w.gap.loc["2010":"2014"],X.loc["2010":"2014"]),"2015-2019":g(w.gap.loc["2015":"2019"],X.loc["2015":"2019"]),"2020-2026":g(w.gap.loc["2020":],X.loc["2020":]),"exCovid":g(w.gap[ex],X[ex])}
    Q["H1"][k]={L:hacm(w.gap,L)[:4] for L in (8,26,52)}
def ec(w,L):
    d=w[["idx","mem"]].diff(); Z=pd.DataFrame({**{f"i{j}":d.idx.shift(j) for j in range(1,L+1)},**{f"m{j}":d.mem.shift(j) for j in range(1,L+1)},"ec":w.gap.shift(1)}); o=[]
    for dep,x in (("idx","m"),("mem","i")):
        m=pd.concat([d[dep].rename("y"),Z],axis=1).dropna(); f=sm.OLS(m.y,sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":4}); R=np.zeros((L,len(f.params)))
        for j in range(L): R[j,list(f.params.index).index(f"{x}{j+1}")]=1
        o+= [float(f.wald_test(R,scalar=True).pvalue),f.params.ec,f.bse.ec,f.pvalues.ec]
    return o+[len(m)]
for k,S in (("NSE",NSL),("BBG",BBS)):
    for lab,w in (("all",WKS[k]),("top5",gapx(S,cov_min=.6,Wuse=W5)),("cap20",gapx(S,Wuse=W20))):
        for L in (1,2,4): Q["A3"][f"{k}_{lab}_{L}"]=ec(w,L)
EV16=pd.Timestamp("2016-05-27"); A24,E24=pd.Timestamp("2024-10-01"),pd.Timestamp("2024-11-20"); pl24=list(pd.date_range("2012-07-06","2022-09-30",freq="W-FRI")); pl16=[t for t in pl24 if not (pd.Timestamp("2014-05-01")<=t<=pd.Timestamp("2018-06-30")) and t<pd.Timestamp("2022-11-01")-pd.Timedelta(weeks=104)]
# 2024 placebo windows (104 weeks before t to 104 weeks after t+7) that contain neither the 2016 launch nor the 2024 circular
cl=[t for t in pl24 if not (t-pd.Timedelta(weeks=104)<=EV16<=t+pd.Timedelta(weeks=111)) and t+pd.Timedelta(weeks=111)<A24]
for k,w in WKS.items():
    for c in ("gap","idx","mem"):
        y=w.asfreq("W-FRI")[c]; b24=reg(y,A24,E24)[0]; b16=reg(y,EV16,EV16)[0]; pc=np.array([reg(y,t,t+pd.Timedelta(weeks=7))[0] for t in cl]); p16=np.array([reg(y,t,t)[0] for t in pl16])
        Q["P"][f"{k}_{c}"]=dict(b24=b24,clean_n=len(cl),clean_share=float((abs(pc)>=abs(b24)).mean()),b16=b16,min16=p16.min(),med16=float(np.median(p16)),max16=p16.max(),ge16=float((p16>=b16).mean()),le16=float((p16<=b16).mean()))
json.dump(Q,open("final_review.json","w"),indent=1,default=float)
for t in Q:
    for a,b in Q[t].items(): print(t,a,{x:np.round(y,3).tolist() for x,y in b.items()} if isinstance(b,dict) else np.round(b,3).tolist())
