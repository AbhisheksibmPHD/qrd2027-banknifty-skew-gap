# Stress tests of the skew-law result: intercept, weights, largest banks, trend, break-even correlation
import io,contextlib,json
s0=open("final_law.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s0[:s0.rindex('for k,S in (("NSE"')])
fa=open("final_all.py").read(); exec(fa[fa.index("def capW"):fa.index("W20=capW")]); W0=Wt.copy(); W20=capW(W0,.20); W5=W0.where(W0.rank(axis=1,ascending=False)<=5).fillna(0); W5n=W5.div(W5.sum(axis=1),axis=0); EQ=(W0>0).astype(float).div((W0>0).sum(axis=1),axis=0)
O={}
for k,S in (("NSE",NSL),("BBG",BBS)):
    D=build(S,k); D["exc"]=D.act-D.sys; o={}
    X=D[["sys","ke"]].assign(c=1.); f=nocon(D.act,X); o["with_const"]=[[f.params[z],f.bse[z]] for z in X]; f0=nocon(D.act,D[["sys","ke"]]); o["R2_centered_nocon"]=1-(f0.resid**2).sum()/((D.act-D.act.mean())**2).sum(); o["R2_const"]=f.rsquared
    t=pd.DataFrame({"t":np.arange(len(D))/52.18},index=D.index); g,n=ols(D.exc,t,26); o["trend_per_year"]=[g.params.t,g.bse.t,g.pvalues.t]; Se=D.exc/D.ke; g,n=ols(Se,t,26); o["trend_Se"]=[g.params.t,g.bse.t,g.pvalues.t]; g,n=ols(D.sys,t,26); o["trend_sys"]=[g.params.t,g.bse.t,g.pvalues.t]
    g,n=ols(D.exc,t.assign(lv=np.log(DSX["ctrl"]["indiavix"]).resample("W-FRI").mean().reindex(D.index),k3=D.k3),26); o["trend_ctrl"]=[g.params.t,g.bse.t,g.pvalues.t]
    o["breakeven_R"]=float((D.act.mean()/D.idx.mean())**(1/3)); o["R_eff"]=float(D.k3.mean()**(1/3)); o["share_common"]=float(D.sys.mean()/D.act.mean())
    for lab,WW in (("cap20",W20),("top5",W5n),("equal",EQ)):
        Wt=WW; D2=build(S,k); e=D2.act-D2.sys; q=nocon(D2.act,D2[["sys","ke"]]); o[lab]=[*hacm(e,26)[:3],D2.sys.mean(),D2.act.mean(),q.params["sys"],q.bse["sys"]]
    Wt=W0
    # state-owned vs private banks: bank-specific part per bank
    cols=[c for c in S.columns if c in C.columns]; m=(W0[cols]>0); E=(S[cols]-(C[cols]**3).mul(S["BANKNIFTY"],axis=0)).where(m).loc["2010":]
    psu=["BANKBARODA","BANKINDIA","CANBK","PNB","SBIN","UNIONBANK"]; a=E[[c for c in cols if c in psu]].mean(axis=1).resample("W-FRI").mean(); b=E[[c for c in cols if c not in psu]].mean(axis=1).resample("W-FRI").mean()
    o["state"]=hacm(a,26)[:3]; o["private"]=hacm(b,26)[:3]; o["priv_minus_state"]=hacm((b-a).dropna(),26)[:4]
    o["by_bank"]={c:round(E[c].mean(),2) for c in cols if E[c].notna().sum()>400}
    O[k]=o; print(k,{x:(np.round(y,3).tolist() if not isinstance(y,dict) else y) for x,y in o.items()})
json.dump(O,open("final_law2.json","w"),indent=1,default=float)
