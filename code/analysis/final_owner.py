# Ownership and the bank-specific part of member skew: weekly cross-sections with controls, permutation of ownership labels
import io,contextlib,json,itertools
s0=open("final_law.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s0[:s0.rindex('for k,S in (("NSE"')])
psu=["BANKBARODA","BANKINDIA","CANBK","PNB","SBIN","UNIONBANK"]; O={}
import glob
iv=pd.concat([pd.read_pickle(f)[["date","sym","exp","T","n"]] for f in sorted(glob.glob("../nse/iv_*.pkl"))]); iv=iv[(iv["T"]>=8/365)&(iv["T"]<=45/365)]; NK=iv.groupby(["date","sym"]).n.max().unstack()
for k,S in (("NSE",NSL),("BBG",BBS)):
    cols=[c for c in S.columns if c in C.columns]; m=(Wt[cols]>0)
    e=wkm((S[cols]-(C[cols]**3).mul(S["BANKNIFTY"],axis=0)).where(m).loc["2010":])
    ke=wkm((1-C[cols]**2)**1.5); raw=wkm(S[cols].where(m).loc["2010":])
    L=pd.concat({"e":e.stack(),"raw":raw.stack(),"se":(e/ke.reindex(e.index)).stack(),"lw":np.log(wkm(Wt[cols].where(m))).stack(),"lv":np.log(wkm(VOL[cols])).stack(),"R2":(wkm(C[cols])**2).stack(),"ln":np.log(wkm(NK.reindex(columns=cols).reindex(DSX["days"]))).stack()},axis=1).dropna().reset_index(); L.columns=["w","b"]+list(L.columns[2:]); L=L[L.w>="2010"]; L["st"]=L.b.isin(psu).astype(float)
    def fm(y,xs,D=L):
        r=[]
        for w,g in D.groupby("w"):
            if len(g)<len(xs)+3 or g.st.nunique()<2: continue
            r.append(pd.Series(np.linalg.lstsq(np.c_[np.ones(len(g)),g[xs].values],g[y].values,rcond=None)[0][1:],index=xs,name=w))
        r=pd.DataFrame(r).asfreq("W-FRI"); return {x:[float(v) for v in hacm(r[x],26)[:3]] for x in xs}
    o={"banks":L.b.nunique(),"n":len(L),"uni":fm("e",["st"]),"ctrl":fm("e",["st","lw","lv"]),"ctrl4":fm("e",["st","lw","lv","ln"]),"se":fm("se",["st"]),"raw":fm("raw",["st","lw","lv","R2"])}
    big=L[L.b.isin(["HDFCBANK","ICICIBANK","AXISBANK","KOTAKBANK","SBIN","BANKBARODA","PNB","CANBK","INDUSINDBK","FEDERALBNK"])]
    for a,b in (("2010","2014"),("2015","2019"),("2020","2026")): o["uni_"+a]=fm("e",["st"],L[(L.w>=a)&(L.w<=b+"-12-31")])
    # permutation over ownership labels: week-demeaned pooled difference
    P_=L.copy(); P_["ed"]=P_.e-P_.groupby("w").e.transform("mean"); bs=sorted(P_.b.unique()); sm_=P_.groupby("b").ed.sum(); nn=P_.groupby("b").size()
    T_=L.pivot(index="w",columns="b",values="e")[bs]
    def stat(lab): a=T_[[b for b in bs if b in lab]].mean(axis=1); c=T_[[b for b in bs if b not in lab]].mean(axis=1); return (a-c).mean()
    act=stat(set(psu)); allp=[stat(set(z)) for z in itertools.combinations(bs,len([b for b in bs if b in psu]))]; o["perm"]=[act,float(np.mean(np.array(allp)<=act)),float(np.mean(np.abs(allp)>=abs(act))),len(allp)]
    j=[]; 
    for b in bs: q=T_.drop(columns=b); a=q[[c for c in q if c in psu]].mean(axis=1)-q[[c for c in q if c not in psu]].mean(axis=1); j.append((b,round(float(a.mean()),2)))
    o["leave_one_out"]=[min(x[1] for x in j),max(x[1] for x in j)]
    ff=PX[cols]; o["means"]={"state":float(L[L.st==1].groupby("w").e.mean().mean()),"private":float(L[L.st==0].groupby("w").e.mean().mean())}
    O[k]=o; print(k,json.dumps(o,default=lambda x:round(float(x),3)))
json.dump(O,open("final_owner.json","w"),indent=1,default=float)
