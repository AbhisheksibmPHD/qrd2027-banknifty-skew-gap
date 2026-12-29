import pickle, pandas as pd, numpy as np
from statsmodels.tsa.stattools import adfuller, kpss
d=pickle.load(open("ds.pkl","rb")); W=d["W"]; days=d["days"]
def gap(skew,idx="BANKNIFTY",cov_min=0.8):
    mem_cols=[c for c in W.columns if c in skew.columns]
    S=skew[mem_cols]; have=S.notna()
    Wc=W[mem_cols]*have; cov=Wc.sum(axis=1)
    wavg=(Wc*S.fillna(0)).sum(axis=1)/cov.replace(0,np.nan)
    g=(skew[idx]-wavg).where(cov>=cov_min)
    return pd.DataFrame({"idx":skew[idx],"wavg":wavg.where(cov>=cov_min),"gap":g,"cov":cov})
res={}
for nm,sk in (("NSE_slope",d["nse_sl"]),("NSE_90_100",d["nse_sk"]),("BBG_90_100",d["bb"])):
    r=gap(sk); r=r.loc["2010-01-01":]; res[nm]=r
    print(f"== {nm}: days with gap {r.gap.notna().sum()} of {len(r)}; mean idx {r.idx.mean():.2f}, mean wavg {r.wavg.mean():.2f}, mean gap {r.gap.mean():.2f}, sd gap {r.gap.std():.2f}")
    y=r.gap.groupby(r.index.year)
    print(pd.DataFrame({"n":y.count(),"mean":y.mean().round(2),"sd":y.std().round(2)}).T.to_string())
pickle.dump(res,open("gaps.pkl","wb"))
print("== Weekly series, unit-root tests (ADF with constant, AIC lags; KPSS level) ==")
for nm,r in res.items():
    w=r[["idx","wavg","gap"]].resample("W-FRI").mean().dropna()
    for c in ("idx","wavg","gap"):
        s=w[c]; a=adfuller(s,autolag="AIC"); k=kpss(s,regression="c",nlags="auto")
        print(f"{nm:10s} {c:5s} weeks {len(s):4d} ADF stat {a[0]:6.2f} p {a[1]:.4f} | KPSS stat {k[0]:.3f} p {k[1]:.3f}")
