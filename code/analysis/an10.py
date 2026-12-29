import pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
exec(open("an4.py").read().split("res=[]")[0])
g=pickle.load(open("gaps.pkl","rb")); sl=ds["nse_sl"]; bb=ds["bb"]
S={"Gap NSE":wk(g["NSE_slope"].gap),"Gap BBG":wk(g["BBG_90_100"].gap),"Index skew NSE":wk(g["NSE_slope"].idx),"Index skew BBG":wk(g["BBG_90_100"].idx),
"Member skew NSE":wk(g["NSE_slope"].wavg),"Member skew BBG":wk(g["BBG_90_100"].wavg),
"BN-Nifty skew NSE":wk(sl["BANKNIFTY"]-sl["NIFTY"]),"BN-Nifty skew BBG":wk(bb["BANKNIFTY"]-bb["NIFTY"])}
A=pd.Timestamp("2024-10-01"); E=pd.Timestamp("2024-11-20")
for k,y in S.items():
    for ctl in (False,True):
        b,se,p,n=reg(y,A,E,controls=ctl)
        print(f"{k:20s} controls={ctl!s:5s} N={n} post={b:7.3f} se={se:6.3f} p={p:5.3f}")
    pl=[]
    for t in pd.date_range("2012-07-06","2022-09-30",freq="W-FRI"):
        try: pl.append(reg(y,t,t+pd.Timedelta(weeks=7))[0])
        except Exception: pass
    pl=np.array(pl); b=reg(y,A,E)[0]; print(f"   placebo n={len(pl)} sd={pl.std():.3f} share>={np.mean(np.abs(pl)>=abs(b)):.3f}")
