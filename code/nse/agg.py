import pandas as pd, numpy as np
def to30(g):
    # g: rows for one (date,sym) across expiries; returns 30-day IVs by linear interpolation in total variance (iv100/iv90) 
    g=g.sort_values("T"); out={}
    near=g[g["T"]<=30/365]; far=g[g["T"]>30/365]
    for col in ("iv100","iv90","iv95","iv105","iv110","slope10"):
        n=near.dropna(subset=[col]); f=far.dropna(subset=[col])
        if len(n) and len(f):
            n=n.iloc[-1]; f=f.iloc[0]; T=30/365
            w1=n[col]**2*n["T"]; w2=f[col]**2*f["T"]; w=w1+(w2-w1)*(T-n["T"])/(f["T"]-n["T"])
            out[col]=np.sqrt(max(w,0)/T) if col!="slope10" else n[col]+(f[col]-n[col])*(T-n["T"])/(f["T"]-n["T"])
        else:
            c=g.dropna(subset=[col]); c=c[(c["T"]>=8/365)&(c["T"]<=45/365)]
            out[col]=c.iloc[(c["T"]-30/365).abs().argsort().iloc[0]][col] if (col=="slope10" and len(c)) else np.nan
    out["T_near"]=g["T"].iloc[0]; return pd.Series(out)
def agg(iv):
    return iv.groupby(["date","sym"]).apply(to30).reset_index()
