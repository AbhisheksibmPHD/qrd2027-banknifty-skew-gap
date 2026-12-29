import pandas as pd, numpy as np, glob, os
from multiprocessing import Pool
SYMS=["NIFTY","BANKNIFTY"]; R=0.06
def one(f):
    dt=pd.Timestamp(os.path.basename(f)[:8])
    d=pd.read_csv(f); d=d[d.sym.isin(SYMS)&d.inst.isin(["OPTIDX","FUTIDX"])].copy()
    if d.empty: return []
    d["exp"]=pd.to_datetime(d["exp"],format="mixed"); out=[]
    for s,g in d.groupby("sym"):
        fut=g[g.inst=="FUTIDX"].drop_duplicates("exp").set_index("exp"); op=g[g.inst=="OPTIDX"]
        exps=sorted(op.exp.unique()); ym={}
        for e in exps:
            k=(e.year,e.month); ym[k]=max(ym.get(k,e),e)
        for e,h in op.groupby("exp"):
            dte=(e-dt).days
            if dte<1 or dte>60 or e not in fut.index: continue
            c=h[h.typ=="CE"].set_index("strike"); p=h[h.typ=="PE"].set_index("strike"); k=c.index.intersection(p.index)
            if len(k)<3: continue
            c=c.loc[k]; p=p.loc[k]; fr=fut.loc[e]; F=fr["close"] if fr["contracts"]>0 else fr["settle"]
            T=dte/365.0; df=np.exp(-R*T); m=np.log(k.values/F)
            for band in (0.02,0.01):
                ok=(np.abs(m)<=band)&(c.contracts.values>0)&(p.contracts.values>0)&(c.close.values>0)&(p.close.values>0)
                if ok.sum()<2: continue
                dev=((c.close.values-p.close.values)-df*(F-k.values))[ok]/F*1e4
                out.append(dict(date=dt,sym=s,exp=e,dte=dte,band=band,monthly=(ym[(e.year,e.month)]==e),sgn=np.median(dev),ab=np.median(np.abs(dev)),pairs=int(ok.sum()),vol=float((c.contracts.values[ok]+p.contracts.values[ok]).sum())))
    return out
if __name__=="__main__":
    fs=sorted(glob.glob("days/*.csv.gz"))
    with Pool(2) as p: res=p.map(one,fs,chunksize=40)
    df=pd.DataFrame([r for x in res for r in x]); df.to_pickle("pcp_exp.pkl"); print(df.shape); print(df.groupby(["sym","monthly"]).size())
