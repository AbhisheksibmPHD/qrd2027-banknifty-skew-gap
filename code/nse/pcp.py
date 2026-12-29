import pandas as pd, numpy as np, glob, os, pickle
from multiprocessing import Pool
SYMS=["NIFTY","BANKNIFTY","FINNIFTY"]; R=0.06
def one(f):
    dt=pd.Timestamp(os.path.basename(f)[:8])
    d=pd.read_csv(f); d=d[d.sym.isin(SYMS)&d.inst.isin(["OPTIDX","FUTIDX"])].copy()
    if d.empty: return []
    d["exp"]=pd.to_datetime(d["exp"],format="mixed"); d["dte"]=(d.exp-dt).dt.days
    out=[]
    for s,g in d.groupby("sym"):
        fut=g[g.inst=="FUTIDX"].drop_duplicates("exp").set_index("exp"); op=g[g.inst=="OPTIDX"]
        # activity
        o=op[(op.dte>=0)]
        tot_lots=o.contracts.sum(); tot_oi=o.oi.sum()
        near=o[o.dte<=35]; nwk=near[near.oi>0].exp.nunique()
        lots_near_wk=near.contracts.sum()
        # expiry-day share: contracts expiring today
        exp_today=o[o.dte==0].contracts.sum()
        rows=[]
        for e,h in op.groupby("exp"):
            dte=(e-dt).days
            if dte<2 or dte>35: continue
            c=h[h.typ=="CE"].set_index("strike"); p=h[h.typ=="PE"].set_index("strike")
            k=c.index.intersection(p.index)
            if len(k)<3: continue
            c=c.loc[k]; p=p.loc[k]
            if e not in fut.index: continue
            fr=fut.loc[e]; F=fr["close"] if fr["contracts"]>0 else fr["settle"]
            T=dte/365.0; df=np.exp(-R*T)
            m=np.log(k.values/F)
            ok=(np.abs(m)<=0.02)&(c.contracts.values>0)&(p.contracts.values>0)&(c.close.values>0)&(p.close.values>0)
            if ok.sum()<2: continue
            dev=((c.close.values-p.close.values)-df*(F-k.values))[ok]/F*1e4  # bps of forward
            rows.append((dte,np.median(dev),np.median(np.abs(dev)),ok.sum()))
        if rows:
            a=np.array(rows); w=a[:,3]
            sd=np.average(a[:,1],weights=w); ad=np.average(a[:,2],weights=w); npairs=a[:,3].sum()
        else: sd=ad=np.nan; npairs=0
        out.append(dict(date=dt,sym=s,lots=tot_lots,oi=tot_oi,n_exp=nwk,lots_near=lots_near_wk,lots_expday=exp_today,pcp_signed=sd,pcp_abs=ad,pairs=npairs))
    return out
if __name__=="__main__":
    fs=sorted(glob.glob("days/*.csv.gz"))
    with Pool(2) as p: res=p.map(one,fs,chunksize=40)
    df=pd.DataFrame([r for x in res for r in x]); df.to_pickle("pcp_daily.pkl"); print(df.shape); print(df.groupby("sym").date.agg(["min","max","count"]))
