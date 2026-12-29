# Skew law by leg with bank-specific skewness: member = k3*index + ke*Se ; k3=sum w R^3, ke=sum w (1-R^2)^1.5
import io,contextlib,json
s0=open("final_contrib.py").read(); 
with contextlib.redirect_stdout(io.StringIO()): exec(s0.split('for k,S in (("NSE"')[0])
O={}
def build(S,k,win=63,mp=50,Csrc=None):
    CC=pd.DataFrame({c:R[c].rolling(win,min_periods=mp).corr(RI) for c in R}); ok=SER[k].gap.notna(); cols=[c for c in Wt.columns if c in S.columns and c in CC.columns]
    have=(S[cols].notna()&CC[cols].notna()).loc["2010":]; w_=Wt[cols].loc["2010":].where(have,0); cov=w_.sum(axis=1); wn=w_.div(cov.replace(0,np.nan),axis=0); good=ok&(cov>=.8)
    c=CC[cols].loc["2010":]; f=lambda q:(wn*q.fillna(0)).sum(axis=1).where(good); idx=S["BANKNIFTY"].loc["2010":].where(good)
    return pd.DataFrame({"idx":idx,"act":f(S[cols].loc["2010":]),"k3":f(c**3),"ke":f((1-c**2)**1.5),"sys":f(c**3)*idx}).resample("W-FRI").mean().dropna()
def nocon(y,X,L=26): f=sm.OLS(y,X).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return f
for k,S in (("NSE",NSL),("BBG",BBS)):
    for win,mp in ((63,50),(126,100),(252,200)):
        D=build(S,k,win,mp); D["exc"]=D.act-D.sys; D["Se"]=D.exc/D.ke; o=dict(weeks=len(D),k3=D.k3.mean(),ke=D.ke.mean(),idx=D.idx.mean(),act=D.act.mean(),sys=D.sys.mean(),gap=(D.idx-D.act).mean(),pgap=hacm(D.idx-D.sys,26)[:2],exc=hacm(D.exc,26)[:4],exc52=hacm(D.exc,52)[:4],pos=(D.exc>0).mean(),Se=hacm(D.Se,26)[:4])
        for a,b in (("2010","2014"),("2015","2019"),("2020","2023"),("2024","2026")): o["exc_"+a]=hacm(D.exc.loc[a:b],26)[:4]
        f=nocon(D.act,D[["sys","ke"]]); w=f.t_test("sys = 1"); o["two"]=[f.params["sys"],f.bse["sys"],f.params["ke"],f.bse["ke"],float(w.pvalue)]
        sbar=(D.exc.sum()/D.ke.sum()); D["law"]=D.sys+sbar*D.ke; X=pd.DataFrame({"rcorr":rc,"lnRV":lrv,"r1":r1,"r4":r4}).reindex(D.index); o["sbar"]=sbar
        for y,z in (("idx",D.idx),("act",D.act),("law",D.law),("act_minus_law",D.act-D.law),("Se",D.Se),("gap",D.idx-D.act),("lawgap",D.idx-D.law)):
            f,n=ols(z,X,26); o["rho_"+y]=[f.params.rcorr,f.bse.rcorr,f.pvalues.rcorr]
        yr=pd.get_dummies(X.index.year,drop_first=True).astype(float); yr.index=X.index; yr.columns=[f"y{c}" for c in yr.columns]
        f,n=ols(D.act-D.law,X.join(yr),26); o["rho_dev_yearFE"]=[f.params.rcorr,f.bse.rcorr,f.pvalues.rcorr]
        for a,b in (("2010","2014"),("2015","2019"),("2020","2026")): f,n=ols((D.act-D.law).loc[a:b],X.loc[a:b],26); o["rho_dev_"+a]=[f.params.rcorr,f.bse.rcorr,f.pvalues.rcorr]
        O[f"{k}_{win}"]=o; print(k,win,{a:np.round(b,3).tolist() for a,b in o.items()} if win==63 else {a:np.round(o[a],3).tolist() for a in ("weeks","k3","sys","act","pgap","exc","rho_act_minus_law","two")})
json.dump(O,open("final_law.json","w"),indent=1,default=float)
