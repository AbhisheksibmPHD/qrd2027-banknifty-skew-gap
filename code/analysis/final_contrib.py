# One-factor skew law (Bakshi, Kapadia and Madan 2003): S_i = R_i^3 S_I + (1-R_i^2)^{3/2} S_e,i ; R_i = correlation of bank i with the index.
# (1) predicted member skew and gap with symmetric bank-specific risk; (2) bank panel test; (3) Nifty 50 comparison.
import io,contextlib,json
fa=open("final_all.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(fa.split("# ---------- Table 2")[0])
wkm=lambda s:s.resample("W-FRI").mean()
panel=pickle.load(open("panel_raw.pkl","rb")); extra=pickle.load(open("extra.pkl","rb")); src=open("build_ds.py").read(); exec("\n".join(l for l in src.split("\n") if l.startswith(("code2nse=","code2bb="))))
PX=pd.DataFrame({code2nse[c]:(panel[k] if t=="p" else extra[k])["PX_LAST"].astype(float).reindex(DSX["days"]) for c,(t,k) in code2bb.items()}); RI=np.log(RAWX["NSEBANK"]["PX_LAST"].reindex(DSX["days"])).diff(); R=np.log(PX).diff()
C=pd.DataFrame({c:R[c].rolling(63,min_periods=50).corr(RI) for c in R}); VOL=R.rolling(63,min_periods=50).std()*252**.5*100
px=RAWX["NSEBANK"]["PX_LAST"]; pw=np.log(px.resample("W-FRI").last()); r1=pw.diff()*100; r4=pw.diff(4)*100; rc=wkm(RL["rc_back"]); lrv=wkm(RL["rv21"]); O={}
print("bank-index corr: mean by bank",C.loc["2010":].mean().round(2).to_dict())
for k,S in (("NSE",NSL),("BBG",BBS)):
    ok=SER[k].gap.notna(); cols=[c for c in Wt.columns if c in S.columns and c in C.columns]
    have=(S[cols].notna()&C[cols].notna()).loc["2010":]; w_=Wt[cols].loc["2010":].where(have,0); cov=w_.sum(axis=1); wn=w_.div(cov.replace(0,np.nan),axis=0); good=ok&(cov>=.8)
    idx=S["BANKNIFTY"].loc["2010":].where(good); act=(wn*S[cols].loc["2010":].fillna(0)).sum(axis=1).where(good); k3=(wn*(C[cols].loc["2010":]**3).fillna(0)).sum(axis=1).where(good); pred=k3*idx
    D=pd.DataFrame({"idx":idx,"act":act,"k3":k3,"pred":pred}).resample("W-FRI").mean().dropna(); D["gap"]=D.idx-D.act; D["pgap"]=D.idx-D.pred; D["exc"]=D.act-D.pred
    o=dict(weeks=len(D),k3=D.k3.mean(),idx=D.idx.mean(),act=D.act.mean(),pred=D.pred.mean(),gap=hacm(D.gap,26)[:2],pgap=hacm(D.pgap,26)[:2],exc=hacm(D.exc,26)[:2]); 
    X=pd.DataFrame({"rcorr":rc,"lnRV":lrv,"r1":r1,"r4":r4}).reindex(D.index)
    for y in ("k3","pred","act","exc","pgap","gap"): f,n=ols(D[y],X,26); o["rho_"+y]=[f.params.rcorr,f.bse.rcorr,f.pvalues.rcorr]
    f,n=ols(D.act,D[["pred"]],26); o["act_on_pred"]=[f.params.pred,f.bse.pred,f.params.const,f.bse.const]
    O["law_"+k]=o; print(k,{a:np.round(b,3).tolist() for a,b in o.items()})
    # panel: bank-week, bank and week effects, two-way (bank, week) clustered
    m=(Wt[cols]>0)
    L=pd.concat({"s":wkm(S[cols].where(m)).stack(),"R":wkm(C[cols]).stack(),"v":np.log(wkm(VOL[cols])).stack()},axis=1).dropna().loc["2010":].reset_index(); L.columns=["w","b","s","R","v"]; L["i"]=L.w.map(wkm(S["BANKNIFTY"])); L=L.dropna(); L["R2"]=L.R**2; L["law"]=L.R**3*L.i
    def fe(df,y,xs,wk=True):
        Z=df[[y]+xs].copy()
        for _ in range(200):
            Z0=Z.copy(); Z=Z-Z.groupby(df.b).transform("mean"); 
            if wk: Z=Z-Z.groupby(df.w).transform("mean")
            if (Z-Z0).abs().max().max()<1e-10: break
        Xm=Z[xs].values; b=np.linalg.lstsq(Xm,Z[y].values,rcond=None)[0]; u=Z[y].values-Xm@b; br=np.linalg.inv(Xm.T@Xm)
        def me(g): 
            q=pd.DataFrame(Xm*u[:,None]).groupby(np.asarray(g)).sum().values; G=len(q); return q.T@q*G/(G-1)
        V=br@(me(df.b)+me(df.w)-me(df.b.astype(str)+df.w.astype(str)))@br
        # Driscoll-Kraay, 26 lags
        h=pd.DataFrame(Xm*u[:,None]).groupby(df.w.values).sum().values; Sx=h.T@h
        for l in range(1,27): Gm=h[l:].T@h[:-l]; Sx+=(1-l/27)*(Gm+Gm.T)
        dk=np.sqrt(np.diag(br@Sx@br)); G=df.b.nunique()
        from scipy.stats import t as tt
        se=np.sqrt(np.maximum(np.diag(V),0)); return {x:[b[i],se[i],2*tt.sf(abs(b[i]/se[i]),G-1),dk[i]] for i,x in enumerate(xs)}|{"n":len(df),"banks":G}
    for lab,xs,wk_ in (("R2_twoway",["R2","v"],True),("R2_bankFE",["R2","v"],False),("law_twoway",["law","v"],True)):
        O[f"panel_{k}_{lab}"]=fe(L,"s",xs,wk_); print(k,lab,{a:np.round(b,3).tolist() if isinstance(b,list) else b for a,b in O[f"panel_{k}_{lab}"].items()})
    # between-bank relation of time means
    B=L.groupby("b").agg(s=("s","mean"),R2=("R2","mean"),n=("s","size")); B=B[B.n>=100]; print(k,"between-bank corr(mean skew, mean R2) %.2f n %d"%(B.s.corr(B.R2),len(B)))
# (3) Nifty 50 comparison: same regression on Bank Nifty, Nifty 50 and the difference
for k,S in (("NSE",NSL),("BBG",BBS)):
    ok=S["BANKNIFTY"].notna()&S["NIFTY"].notna(); a=wkm(S["BANKNIFTY"].where(ok)).loc["2010":].dropna(); b=wkm(S["NIFTY"].where(ok)).loc["2010":].dropna(); X=pd.DataFrame({"rcorr":rc,"lnRV":lrv,"r1":r1,"r4":r4}).reindex(a.index)
    dd=(pw-pw.rolling(52,min_periods=20).max()).reindex(a.index)*100; atm=np.log(wkm(RL["ATM"]["BANKNIFTY"])).reindex(a.index)
    for y,s in (("BankNifty",a),("Nifty50",b),("diff",a-b)):
        f,n=ols(s,X,26); g,n2=ols(s,X.assign(dd=dd,atm=atm),26); O[f"n50_{k}_{y}"]=[f.params.rcorr,f.bse.rcorr,f.pvalues.rcorr,n,g.params.rcorr,g.bse.rcorr,g.pvalues.rcorr]; print(k,y,np.round(O[f"n50_{k}_{y}"],3).tolist())
json.dump(O,open("final_contrib.json","w"),indent=1,default=float)
