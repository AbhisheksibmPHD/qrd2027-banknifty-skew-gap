import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
exec(open("an4.py").read().split("res=[]")[0])
dd=pickle.load(open("ds.pkl","rb")); WW=dd["W"]; rawd=pickle.load(open("raw.pkl","rb"))
def build(skew,cap=None,cov_min=0.8):
    cols=[c for c in WW.columns if c in skew.columns]; S=skew[cols]; have=S.notna(); Wb=WW[cols].copy()
    if cap:
        A=Wb.values.copy()
        for _ in range(50):
            over=A>cap+1e-12
            if not over.any(): break
            ex=np.where(over,A-cap,0).sum(axis=1,keepdims=True); A=np.where(over,cap,A); room=np.where(A<cap-1e-12,A,0); tot=room.sum(axis=1,keepdims=True); A=A+np.where(tot>0,room/np.where(tot>0,tot,1)*ex,0)
        Wb=pd.DataFrame(A,index=Wb.index,columns=Wb.columns)
    Wc=Wb*have; cov=Wc.sum(axis=1); wavg=(Wc*S.fillna(0)).sum(axis=1)/cov.replace(0,np.nan)
    gap=(skew["BANKNIFTY"]-wavg).where(cov>=cov_min)
    ok=cov>=cov_min
    return pd.DataFrame({"idx":skew["BANKNIFTY"],"wavg":wavg.where(ok),"gap":gap}).loc["2010-01-01":]

ctl=dd["ctrl"]; vx=wk(ctl["indiavix"]); bnpx2=rawd["NSEBANK"]["PX_LAST"]
wret=np.log(bnpx2.resample("W-FRI").last()).diff()*100; ret4=np.log(bnpx2.resample("W-FRI").last()).diff(4)*100
def hac(y,X,lags=8):
    m=pd.concat([y.rename("y"),X],axis=1).dropna(); f=sm.OLS(m["y"],sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":lags}); return f,len(m)
A=pd.Timestamp("2024-10-01"); E=pd.Timestamp("2024-11-20"); EV=pd.Timestamp("2016-05-27")
for meas,sk in (("NSE slope",dd["nse_sl"]),("BBG 90-100",dd["bb"])):
    for lab,cap in (("uncapped",None),("cap 20%",0.20)):
        b=build(sk,cap); gw=wk(b.gap); iw=wk(b.idx); mw=wk(b.wavg)
        mean=sm.OLS(gw.dropna().values,np.ones(gw.notna().sum())).fit(cov_type="HAC",cov_kwds={"maxlags":8})
        X=pd.DataFrame({"lnVIX":np.log(vx),"r1":wret,"r4":ret4}).reindex(gw.index); f,n=hac(gw,X)
        # lead-lag, 4 lags
        w=pd.DataFrame({"idx":iw,"wavg":mw}).dropna(); D=w.diff().dropna(); res=[]
        for L in (2,4):
            for y,x in (("idx","wavg"),("wavg","idx")):
                Z=pd.DataFrame({f"{y}_l{k}":D[y].shift(k) for k in range(1,L+1)}); Z2=pd.DataFrame({f"{x}_l{k}":D[x].shift(k) for k in range(1,L+1)})
                m=pd.concat([D[y].rename("y"),Z,Z2],axis=1).dropna(); ff=sm.OLS(m["y"],sm.add_constant(m.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":4})
                R=np.zeros((L,len(ff.params)))
                for i,nm in enumerate(Z2.columns): R[i,list(ff.params.index).index(nm)]=1
                res.append((f"{x}->{y} L{L}",round(float(ff.wald_test(R,scalar=True).pvalue),3)))
        r24=reg(gw,A,E); r16=reg(gw,EV,EV)
        print(f"{meas:10s} {lab:9s} weeks {gw.notna().sum()} mean {mean.params[0]:.3f} se {mean.bse[0]:.3f} | lnVIX {f.params['lnVIX']:.3f} se {f.bse['lnVIX']:.3f} N {n} | 2024 post {r24[0]:.3f} p {r24[2]:.3f} | 2016 post {r16[0]:.3f} p {r16[2]:.3f}")
        print("    lead-lag Wald p:",res)
