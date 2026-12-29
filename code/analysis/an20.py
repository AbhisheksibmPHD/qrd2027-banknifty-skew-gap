import pickle, glob, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
src=open("build_ds.py").read(); exec(src.split("days=raw")[0])   # mappings, clean_bb, data
exec(open("an4.py").read().split("res=[]")[0])                    # reg(), wk()
G=pickle.load(open("gaps.pkl","rb")); D=pickle.load(open("ds.pkl","rb")); W=D["W"]; days=D["days"]
NS,BB=D["nse_sl"],D["bb"]
def hacmean(x,L=8):
    x=pd.Series(x).dropna(); f=sm.OLS(x.values,np.ones(len(x))).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return f.params[0],f.bse[0],len(x)
def gap_of(S,Wt=W,cov_min=0.8,cols=None):
    cols=[c for c in (cols or Wt.columns) if c in S.columns]; have=S[cols].notna(); Wc=Wt[cols].reindex(S.index)*have; cov=Wc.sum(axis=1)
    wavg=(Wc*S[cols].fillna(0)).sum(axis=1)/cov.replace(0,np.nan); ok=cov>=cov_min
    return pd.DataFrame({"idx":S["BANKNIFTY"].where(ok),"wavg":wavg.where(ok),"gap":(S["BANKNIFTY"]-wavg).where(ok),"cov":cov}).loc["2010":]
P=lambda s:print(s,flush=True)
# ---------- A. coverage audit ----------
P("== A. weeks per year with a valid gap ==")
gN=wk(G["NSE_slope"].gap).dropna(); gB=wk(G["BBG_90_100"].gap).dropna()
P(pd.DataFrame({"NSE":gN.groupby(gN.index.year).size(),"BBG":gB.groupby(gB.index.year).size()}).T.to_string())
P(f"last weeks: NSE {gN.index[-1].date()} BBG {gB.index[-1].date()}; BBG daily source last date {raw['NSEBANK'].index.max().date()}")
for nm,g in (("NSE",G["NSE_slope"]),("BBG",G["BBG_90_100"])):
    c=g["cov"].loc["2026"]; P(f"{nm} 2026 days with coverage>=0.8: {(c>=0.8).sum()} of {c.notna().sum()}; mean cov {c.mean():.3f}")
# ---------- B. leg decomposition ----------
P("== B. NSE vs Bloomberg: legs ==")
w=pd.DataFrame({k+"_"+s:wk(G[m][k]) for s,m in (("N","NSE_slope"),("B","BBG_90_100")) for k in ("idx","wavg","gap")}).dropna()
d=w.diff().dropna()
for k in ("idx","wavg","gap"):
    P(f"{k}: weeks {len(w)} corr level {w[k+'_N'].corr(w[k+'_B']):.3f} corr change {d[k+'_N'].corr(d[k+'_B']):.3f}; mean N {w[k+'_N'].mean():.3f} B {w[k+'_B'].mean():.3f}")
for lab,X in (("levels",w),("changes",d)):
    a=X.idx_N-X.idx_B; b=X.wavg_N-X.wavg_B; Dd=a-b; v=Dd.var()
    P(f"{lab}: var(gapN-gapB)={v:.3f}; share index leg {a.var()/v:.2f}, member leg {b.var()/v:.2f}, covariance term {-2*np.cov(a,b)[0,1]/v:.2f}")
P(f"mean gap difference {(w.gap_N-w.gap_B).mean():.3f} = index leg {(w.idx_N-w.idx_B).mean():.3f} minus member leg {(w.wavg_N-w.wavg_B).mean():.3f}")
# ---------- C. matched definitions and samples ----------
P("== C. matched definition / members / days ==")
NK=D["nse_sk"]
variants={}
variants["NSE slope (baseline)"]=gap_of(NS)
variants["NSE 90-100 spread (same definition as Bloomberg)"]=gap_of(NK)
bbcols=[c for c in BB.columns if c not in ("BANKNIFTY","NIFTY")]
variants["NSE slope, Bloomberg member set"]=gap_of(NS,cols=bbcols)
common=G["NSE_slope"].gap.notna()&G["BBG_90_100"].gap.notna()
variants["NSE slope, days with both measures"]=G["NSE_slope"].where(common,np.nan)
variants["Bloomberg 90-100, days with both measures"]=G["BBG_90_100"].where(common,np.nan)
for k,v in variants.items():
    gw=wk(v["gap"]); m,s,n=hacmean(gw); j=pd.concat([gw,gB],axis=1).dropna(); dj=j.diff().dropna()
    P(f"{k}: mean {m:.3f} se {s:.3f} weeks {n} | corr with Bloomberg gap: level {j.iloc[:,0].corr(j.iloc[:,1]):.3f} change {dj.iloc[:,0].corr(dj.iloc[:,1]):.3f}")
# ---------- D/E. liquidity screen from number of traded strikes ----------
P("== E. liquidity screens ==")
ivs=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("../nse/iv_*.pkl"))])
ivs=ivs[(ivs["T"]*365>=8)&(ivs["T"]*365<=45)]
nmax=ivs.groupby(["date","sym"]).n.max().unstack().reindex(days)
mem_cols=[c for c in NS.columns if c not in ("BANKNIFTY","NIFTY")]
P("median strikes per member-day (8-45 days): "+str(nmax[mem_cols].stack().describe()[["25%","50%","75%"]].round(1).to_dict()))
for thr in (6,10):
    S=NS.copy(); S[mem_cols]=S[mem_cols].where(nmax[mem_cols]>=thr)
    for lab,Wt in (("float",W),("equal",(W>0).astype(float).div((W>0).sum(axis=1),axis=0))):
        g=gap_of(S,Wt); m,s,n=hacmean(wk(g.gap)); P(f"NSE, members with >= {thr} strikes, {lab} weights: mean {m:.3f} se {s:.3f} weeks {n}")
# NSE median filter analogous to the Bloomberg spike filter
med=NS.rolling(5,center=True,min_periods=3).median(); bad=((NS-med).abs()>np.maximum(0.5*med.abs(),1.0))
g=gap_of(NS.where(~bad)); m,s,n=hacmean(wk(g.gap)); P(f"NSE with median-deviation filter: dropped share {bad.where(NS.notna()).stack().mean():.3f}; mean {m:.3f} se {s:.3f} weeks {n}; corr with BBG gap level {pd.concat([wk(g.gap),gB],axis=1).dropna().corr().iloc[0,1]:.3f}")
# top-5 members by weight each day (no coverage rule; renormalised)
rk=W.rank(axis=1,ascending=False); W5=W.where(rk<=5).fillna(0)
for nm,S in (("NSE",NS),("BBG",BB)):
    g=gap_of(S,W5,cov_min=0.0); have=(S[[c for c in W5.columns if c in S.columns]].notna()*(W5[[c for c in W5.columns if c in S.columns]]>0)).sum(axis=1)
    gg=g.gap.where(have.reindex(g.index)>=4); m,s,n=hacmean(wk(gg)); P(f"{nm}, five largest members only (at least 4 present): mean {m:.3f} se {s:.3f} weeks {n}")
pickle.dump(dict(nmax=nmax,mem_cols=mem_cols),open("liq.pkl","wb"))
