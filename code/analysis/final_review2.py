# Section 6.4 (lagged gap instrumented by the other source) and Section 8 (capped weights in the correlation measure)
import json
import io,contextlib,os
pass
src=open("final_all.py").read().split("# ---------- Table 2")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
t5=open("final_all.py").read().split("# ---------- Table 5: conventions ----------")[1].split("T=30/365")[0]
exec(t5)
lvix=np.log(DSX["ctrl"]["indiavix"]); px=RAWX["NSEBANK"]["PX_LAST"]; pw=np.log(px.resample("W-FRI").last()); r1=pw.diff()*100; r4=pw.diff(4)*100
rc=RL["rc_back"].resample("W-FRI").mean(); lrv=RL["rv21"].resample("W-FRI").mean(); lv=lvix.resample("W-FRI").mean(); ic=RL["ic"].resample("W-FRI").mean()

# H3: error correction with other source's gap as instrument
from statsmodels.sandbox.regression.gmm import IV2SLS
print("== H3 EC using the OTHER source's lagged gap (reduced form and IV)")
J=pd.concat({k:WKS[k] for k in WKS},axis=1)
for k,o in (("NSE","BBG"),("BBG","NSE")):
    d=J[k][["idx","mem"]].diff()
    for dep in ("idx","mem"):
        L=2; Z=pd.DataFrame({**{f"i{j}":d.idx.shift(j) for j in range(1,L+1)},**{f"m{j}":d.mem.shift(j) for j in range(1,L+1)}})
        mm=pd.concat([d[dep].rename("y"),Z,J[k].gap.shift(1).rename("ec"),J[o].gap.shift(1).rename("oc")],axis=1).dropna()
        f=sm.OLS(mm.y,sm.add_constant(mm[list(Z.columns)+["oc"]])).fit(cov_type="HAC",cov_kwds={"maxlags":4})
        X1=sm.add_constant(mm[list(Z.columns)]); fs=sm.OLS(mm.ec,X1.assign(oc=mm.oc)).fit(); hat=fs.fittedvalues
        b=IV2SLS(mm.y,X1.assign(ec=mm.ec),X1.assign(oc=mm.oc)).fit(); 
        # HAC se for IV
        Xh=X1.assign(ec=hat).values; u=(mm.y-X1.assign(ec=mm.ec)@b.params).values; g=Xh*u[:,None]; Sx=g.T@g
        for l in range(1,5): G=g[l:].T@g[:-l]; Sx+=(1-l/5)*(G+G.T)
        br=np.linalg.inv(Xh.T@Xh); se=np.sqrt(np.diag(br@Sx@br))[-1]
        print(k,"d"+dep,"reduced form other-source lagged gap %.3f (p %.4f) | IV EC %.3f (se %.3f, t %.1f), first-stage t %.1f n %d"%(f.params.oc,f.pvalues.oc,b.params["ec"],se,b.params["ec"]/se,fs.tvalues["oc"],len(mm)))

fa=open("final_all.py").read()
exec(fa[fa.index("def capW"):fa.index("W20=capW")]); W20=capW(Wt,.20); W33=capW(Wt,.33)
rk=Wt.rank(axis=1,ascending=False); W5=Wt.where(rk<=5).fillna(0)
ex=open("an21.py").read(); i=ex.index("def corr_from_vols"); exec(ex[i:ex.index("memb=[c for c")])
# rebuild PX
panel=pickle.load(open("panel_raw.pkl","rb")); extra=pickle.load(open("extra.pkl","rb")); src=open("build_ds.py").read(); exec("\n".join(l for l in src.split("\n") if l.startswith(("code2nse=","code2bb="))))
PX=pd.DataFrame({code2nse[c]:(panel[k] if t=="p" else extra[k])["PX_LAST"].astype(float).reindex(DSX["days"]) for c,(t,k) in code2bb.items()}); PX["BANKNIFTY"]=RAWX["NSEBANK"]["PX_LAST"].reindex(DSX["days"])
R=np.log(PX).diff(); mb=[c for c in PX.columns if c!="BANKNIFTY"]; ATM=RL["ATM"]
sd=R.rolling(63,min_periods=50).std()*252**.5; sf=R[::-1].rolling(21,min_periods=18).std()[::-1].shift(-1)*252**.5
wkm=lambda s:s.resample("W-FRI").mean()
out={}
for nm,WW in (("uncapped",Wt),("cap33",W33),("cap20",W20)):
    b=corr_from_vols(sd["BANKNIFTY"],sd[mb],WW); f=corr_from_vols(sf["BANKNIFTY"],sf[mb],WW); i_=corr_from_vols(ATM["BANKNIFTY"]/100,ATM[[c for c in ATM.columns if c!="BANKNIFTY"]]/100,WW)
    c=wkm((i_-f).loc["2010":"2026-11-30"]).dropna(); out[nm]=b
    print(nm,"implied %.3f fwd %.3f premium %.4f se %.4f n %d"%(wkm(i_.loc["2010":"2026-11-30"]).mean(),wkm(f.loc["2010":"2026-11-30"]).mean(),*hacm(c)[:3]),"| back rc check",round(abs(b-RL["rc_back"]).max(),6) if nm=="uncapped" else "")
px=RAWX["NSEBANK"]["PX_LAST"]; pw=np.log(px.resample("W-FRI").last()); r1=pw.diff()*100; r4=pw.diff(4)*100; lrv=wkm(RL["rv21"])
for k,S in (("NSE",NSL),("BBG",BBS)):
    for nm,WW in (("uncapped",Wt),("cap20",W20)):
        w=gapx(S,Wuse=WW); X=pd.DataFrame({"rcorr":wkm(out[nm]),"lnRV":lrv,"r1":r1,"r4":r4}).reindex(w.index)
        print(k,nm,"corr & gap same weights:",*[ "%s %.2f (p26 %.3f)"%(y,ols(w[y],X,26)[0].params.rcorr,ols(w[y],X,26)[0].pvalues.rcorr) for y in ("gap","idx","mem")])
