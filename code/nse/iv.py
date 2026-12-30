import pandas as pd, numpy as np, glob, os, gzip, sys, pickle
R=0.06
def load_year(y):
    fs=sorted(glob.glob(f"days/{y}*.csv.gz"))
    df=pd.concat([pd.read_csv(f,dtype=str).assign(_file=os.path.basename(f)) for f in fs],ignore_index=True)
    for c in ("strike","close","settle","contracts","oi","und"): df[c]=pd.to_numeric(df[c],errors="coerce")
    df["sym"]=df["sym"].replace({"IDFCBANK":"IDFCFIRSTB"})  # IDFC Bank was renamed IDFC First Bank; its NSE symbol changed on 16 January 2019
    # trading date from the file name (YYYYMMDD); expiry strings are either ISO (UDiFF files from 8 July 2024) or dd-Mon-yyyy
    df["date"]=pd.to_datetime(df["_file"].str.extract(r"(\d{8})")[0],format="%Y%m%d")
    df["exp"]=pd.to_datetime(df["exp"],format="mixed",dayfirst=False,errors="coerce")
    return df
def b76(F,K,T,P,cp,r=R):
    # undiscounted price target; vectorised bisection on sigma in [1e-3,5]
    from scipy.special import ndtr
    Pu=P*np.exp(r*T); lo=np.full(len(F),1e-3); hi=np.full(len(F),5.0)
    def price(s):
        sd=s*np.sqrt(T); d1=(np.log(F/K)+0.5*sd*sd)/sd; d2=d1-sd
        c=F*ndtr(d1)-K*ndtr(d2); p=c-F+K
        return np.where(cp==1,c,p)
    for _ in range(60):
        mid=(lo+hi)/2; v=price(mid); up=v<Pu; lo=np.where(up,mid,lo); hi=np.where(up,hi,mid)
    s=(lo+hi)/2; ok=(price(np.full(len(F),1e-3))<Pu)&(price(np.full(len(F),5.0))>Pu)
    return np.where(ok,s,np.nan)
def process(y):
    df=load_year(y); df=df.dropna(subset=["date","exp"])
    df["T"]=(df["exp"]-df["date"]).dt.days/365.0
    df=df[(df["T"]>=6/365)&(df["T"]<=75/365)]
    fut=df[df["inst"].isin(["FUTIDX","FUTSTK"])&(df["contracts"]>0)][["date","sym","exp","close"]].rename(columns={"close":"Ffut"}).drop_duplicates(["date","sym","exp"])
    opt=df[df["inst"].isin(["OPTIDX","OPTSTK"])&(df["contracts"]>0)&(df["close"]>0)].copy()
    opt["cp"]=np.where(opt["typ"].isin(["CE","CA"]),1,-1)
    # forward from put-call parity (same strike both traded)
    c=opt[opt.cp==1][["date","sym","exp","strike","close"]].rename(columns={"close":"C"}); p=opt[opt.cp==-1][["date","sym","exp","strike","close"]].rename(columns={"close":"P"})
    pc=c.merge(p,on=["date","sym","exp","strike"]); pc["diff"]=(pc.C-pc.P).abs()
    pc=pc.sort_values("diff").groupby(["date","sym","exp"],as_index=False).first()
    pc["T"]=(pc.exp-pc.date).dt.days/365.0; pc["Fpar"]=pc.strike+np.exp(R*pc["T"])*(pc.C-pc.P)
    fw=pc[["date","sym","exp","Fpar"]].merge(fut,on=["date","sym","exp"],how="outer")
    fw["F"]=fw["Ffut"].fillna(fw["Fpar"])
    # sanity: parity vs future agreement
    both=fw.dropna(subset=["Ffut","Fpar"]); 
    opt=opt.merge(fw[["date","sym","exp","F"]],on=["date","sym","exp"]).dropna(subset=["F"])
    opt["k"]=np.log(opt.strike/opt.F)
    otm=opt[((opt.cp==-1)&(opt.strike<opt.F))|((opt.cp==1)&(opt.strike>=opt.F))]
    otm=otm[(otm.k>-0.30)&(otm.k<0.12)&(otm.close>=0.5)]
    iv=b76(otm.F.values,otm.strike.values,otm["T"].values,otm.close.values,otm.cp.values)
    otm=otm.assign(iv=iv).dropna(subset=["iv"]); otm=otm[(otm.iv>0.03)&(otm.iv<3.0)]
    rows=[]
    for (d,s,e),g in otm.groupby(["date","sym","exp"]):
        g=g.sort_values("k"); k=g.k.values; v=g.iv.values
        def at(t,tol):
            if k.min()>t or k.max()<t: return np.nan
            lo=k[k<=t].max(); hi=k[k>=t].min()
            if (t-lo)>tol or (hi-t)>tol: return np.nan
            return float(np.interp(t,k,v))
        a=at(0.0,0.04); b=at(np.log(0.9),0.08); b2=at(np.log(1.1),0.05); b95=at(np.log(0.95),0.04); b105=at(np.log(1.05),0.04)
        sl=np.nan; gg=g[(g.k>=-0.15)&(g.k<=0.08)]
        if len(gg)>=4 and (gg.k.max()-gg.k.min())>=0.05 and (gg.k<0).sum()>=2:
            sl=-0.105*np.polyfit(gg.k.values,gg.iv.values,1)[0]
        rows.append((d,s,e,g["T"].iloc[0],a,b,b95,b105,b2,len(g),sl))
    out=pd.DataFrame(rows,columns=["date","sym","exp","T","iv100","iv90","iv95","iv105","iv110","n","slope10"])
    chk=pd.DataFrame({"y":[y],"n_both":[len(both)],"fut_par_med_absdiff_pct":[float(((both.Ffut-both.Fpar).abs()/both.Ffut*100).median()) if len(both) else np.nan]})
    return out,chk
if __name__=="__main__":
    y=sys.argv[1]; o,c=process(y); o.to_pickle(f"iv_{y}.pkl"); print(y,len(o),c.to_dict("records"))
