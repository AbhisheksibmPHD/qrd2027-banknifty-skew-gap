import pickle, pandas as pd, numpy as np
d=pickle.load(open("raw.pkl","rb")); bn=d["NSEBANK"]
IVC=[f"30DAY_IMPVOL_{m}.0%MNY_DF" for m in (90,95,100,105,110)]
cols=["PX_LAST","PX_VOLUME","CUR_MKT_CAP","VOLATILITY_30D"]+IVC
panel={}
for b,(h,r) in d["BANK"].items():
    x=pd.concat([h[cols], r[cols] if len(r) else r.reindex(columns=cols)]).sort_index()
    panel[b]=x
pickle.dump(panel,open("panel_raw.pkl","wb"))
print("== Seam check 2020-06-30 / 2020-07-01 ==")
for b,(h,r) in d["BANK"].items():
    if len(r)==0: print(b,"no recent block"); continue
    a=h.iloc[-1]; z=r.iloc[0]
    print(f"{b:8s} PX {a['PX_LAST']:.2f}->{z['PX_LAST']:.2f} ({z['PX_LAST']/a['PX_LAST']-1:+.1%})  MCAP {a['CUR_MKT_CAP']:.0f}->{z['CUR_MKT_CAP']:.0f} ({z['CUR_MKT_CAP']/a['CUR_MKT_CAP']-1:+.1%})")
print("== Coverage: n days, first/last date, IV100 count by period, skew count ==")
rows=[]
for b,x in panel.items():
    sk=(x[IVC[0]]-x[IVC[2]])
    rows.append(dict(bank=b,n=len(x),first=x.index.min().date(),last=x.index.max().date(),px=x["PX_LAST"].notna().sum(),iv100=x[IVC[2]].notna().sum(),
        iv_pre2020=x.loc[:"2020-06-30",IVC[2]].notna().sum(),iv_post2020=x.loc["2020-07-01":,IVC[2]].notna().sum(),
        iv_first=x[IVC[2]].dropna().index.min().date() if x[IVC[2]].notna().any() else None,
        iv_last=x[IVC[2]].dropna().index.max().date() if x[IVC[2]].notna().any() else None))
print(pd.DataFrame(rows).to_string(index=False))
print("== IV100 obs by year ==")
t=pd.DataFrame({b:x[IVC[2]].dropna().groupby(x[IVC[2]].dropna().index.year).size() for b,x in panel.items()}).fillna(0).astype(int)
print(t.T.to_string())
