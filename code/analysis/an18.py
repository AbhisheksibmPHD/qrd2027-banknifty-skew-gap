import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
G=pickle.load(open("gaps.pkl","rb")); D=pickle.load(open("ds.pkl","rb")); WW=D["W"]
wk=lambda s:s.resample("W-FRI").mean()
state=["SBIN","BANKBARODA","PNB","CANBK","BANKINDIA","UNIONBANK","CRPBK","OBC","SNDB"]
st=pd.DataFrame({c:(c in state) for c in WW.columns},index=WW.index); st["IDBI"]=st.index<pd.Timestamp("2019-01-21")
print("IDBI weight after 2019-01-21:",WW.loc["2019-01-21":,"IDBI"].max(), "last date with IDBI weight:",WW.index[WW["IDBI"]>0].max())
ps=(WW*(~st)).sum(axis=1)
for meas in ("NSE_slope","BBG_90_100"):
    j=pd.concat([wk(G[meas].gap),wk(ps)],axis=1,keys=["gap","ps"]).dropna(); f=sm.OLS(j.gap,sm.add_constant(j.ps)).fit(cov_type="HAC",cov_kwds={"maxlags":8})
    print(f"{meas}: coef {f.params['ps']:.2f} se {f.bse['ps']:.2f} p {f.pvalues['ps']:.3f} N {len(j)}; private share mean {j.ps.mean():.2f} min {j.ps.min():.2f} max {j.ps.max():.2f}")
