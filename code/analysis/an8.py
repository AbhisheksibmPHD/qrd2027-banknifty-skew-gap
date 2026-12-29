import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
exec(open("an4.py").read().split("res=[]")[0])
g=pickle.load(open("gaps.pkl","rb")); sl=ds["nse_sl"]; bb=ds["bb"]
P=pc.pivot(index="date",columns="sym",values=["pcp_abs","pcp_signed"])
def cvb(df):
    c=["30DAY_IMPVOL_90.0%MNY_DF","30DAY_IMPVOL_100.0%MNY_DF","30DAY_IMPVOL_110.0%MNY_DF"]; x=df[c]; return x.iloc[:,0]+x.iloc[:,2]-2*x.iloc[:,1]
I=n30.pivot(index="date",columns="sym",values="iv100")*100
def rvf(p): r=np.log(p).diff(); return np.sqrt((r**2).rolling(21).mean().shift(-21)*252)*100
S={"Skew gap (NSE slope)":wk(g["NSE_slope"].gap),"Skew gap (BBG 90-100)":wk(g["BBG_90_100"].gap),
"BN minus Nifty skew (NSE slope)":wk(sl["BANKNIFTY"]-sl["NIFTY"]) if "NIFTY" in sl else None,
"BN minus Nifty skew (BBG 90-100)":wk(bb["BANKNIFTY"]-bb["NIFTY"]) if "NIFTY" in bb else None,
"Parity signed, BN minus Nifty":wk(P["pcp_signed"]["BANKNIFTY"]-P["pcp_signed"]["NIFTY"]),"Parity abs, BN minus Nifty":wk(P["pcp_abs"]["BANKNIFTY"]-P["pcp_abs"]["NIFTY"]),
"Curvature (BBG), BN minus Nifty":wk(cvb(raw["NSEBANK"])-cvb(raw["NIFTY"])),
"VRP, BN minus Nifty":wk((I["BANKNIFTY"]-rvf(bn).reindex(I.index))-(I["NIFTY"]-rvf(nf).reindex(I.index)))}
S={k:v for k,v in S.items() if v is not None}
EV=pd.Timestamp("2016-05-27")
def run(y,ev):
    return reg(y,ev,ev)
rows=[]
for k,y in S.items():
    try: b,se,p,n=run(y,EV)
    except Exception as e: print(k,"fail",e); continue
    pl=[]
    for t in pd.date_range("2012-07-06","2022-09-30",freq="W-FRI"):
        if pd.Timestamp("2014-05-01")<=t<=pd.Timestamp("2018-06-30"): continue
        if t>=pd.Timestamp("2022-11-01")-pd.Timedelta(weeks=104): continue
        try: pl.append(reg(y,t,t)[0])
        except Exception: pass
    pl=np.array(pl); rows.append((k,n,round(b,3),round(se,3),round(p,3),len(pl),round(pl.std(),3),round(np.mean(np.abs(pl)>=abs(b)),3)))
    print(f"{k:36s} N={n:4d} post={b:7.3f} se={se:6.3f} p={p:5.3f} placebo n={len(pl)} sd={pl.std():6.3f} share={np.mean(np.abs(pl)>=abs(b)):5.3f}")
pd.DataFrame(rows,columns=["Series","N","Post 27 May 2016","HAC se","HAC p","Placebo dates","Placebo sd","Share of placebos at least as large"]).to_pickle("an8_res.pkl")
