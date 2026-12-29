import pickle, warnings, numpy as np, pandas as pd, statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
raw=pickle.load(open("raw.pkl","rb")); pc=pd.read_pickle("../nse/pcp_daily.pkl")
rows=[]
for s,k in (("BANKNIFTY","NSEBANK"),("NIFTY","NIFTY")):
    b=raw[k]; ok=b.PX_HIGH.notna()&b.PX_LOW.notna()&(b.PX_HIGH>=b.PX_LOW)
    d=pd.DataFrame({"date":b.index,"sym":s,"range":np.log(b.PX_HIGH/b.PX_LOW).values*100,"absret":(np.log(b.PX_LAST).diff().abs()*100).values,"ok":ok.values})
    rows.append(d)
D=pd.concat(rows); e=pc[["date","sym","lots_expday"]].copy(); e["E"]=(e.lots_expday>0).astype(int)
D=D.merge(e[["date","sym","E"]],on=["date","sym"],how="inner"); D=D[D.ok].dropna(); D["date"]=pd.to_datetime(D.date)
print("expiry-day counts by year (BN / Nifty):"); print(D.assign(y=D.date.dt.year).groupby(["y","sym"]).E.sum().unstack().T.to_string())
pre=(D.date>="2023-10-01")&(D.date<="2024-09-30"); post=(D.date>="2024-11-21")&(D.date<="2025-11-20")
W=D[pre|post].copy(); W["Post"]=(W.date>="2024-11-21").astype(int); W["BN"]=(W.sym=="BANKNIFTY").astype(int); W["dow"]=W.date.dt.dayofweek.astype(str)+W.sym; W["ds"]=W.date.dt.strftime("%Y%m%d")
print("\nwindow means (range %, expiry vs other days):"); print(W.groupby(["sym","Post","E"]).agg(range=("range","mean"),absret=("absret","mean"),n=("range","size")).round(3).to_string())
for y in ("range","absret"):
    f=smf.ols(f"{y} ~ E + E:Post + E:BN + E:BN:Post + BN:Post + C(dow) + C(ds)",data=W).fit(cov_type="cluster",cov_kwds={"groups":pd.factorize(W.ds)[0]})
    print(f"\n{y}: triple difference E:BN:Post = {f.params['E:BN:Post']:.3f} se {f.bse['E:BN:Post']:.3f} p {f.pvalues['E:BN:Post']:.3f} | BN expiry premium pre: {f.params['E']+f.params['E:BN']:.3f}  Nifty expiry premium pre: {f.params['E']:.3f} | E:Post (Nifty change) {f.params['E:Post']:.3f} se {f.bse['E:Post']:.3f} p {f.pvalues['E:Post']:.3f}  N={int(f.nobs)}")
