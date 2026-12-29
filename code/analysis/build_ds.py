import pickle, json, pandas as pd, numpy as np
IVC=[f"30DAY_IMPVOL_{m}.0%MNY_DF" for m in (90,95,100,105,110)]
panel={k:v.astype(float) for k,v in pickle.load(open("panel_raw.pkl","rb")).items()}
extra=pickle.load(open("extra.pkl","rb")); fm=pickle.load(open("float_m.pkl","rb")); raw=pickle.load(open("raw.pkl","rb"))
nse=pd.read_pickle("../nse/nse_30d.pkl")
mem=json.load(open("../../data/bank_nifty_membership.json"))
code2nse={"AXSB":"AXISBANK","BOB":"BANKBARODA","BOI":"BANKINDIA","CBK":"CANBK","HDFCB":"HDFCBANK","ICICIBC":"ICICIBANK","PNB":"PNB","SBIN":"SBIN","UNBK":"UNIONBANK","KMB":"KOTAKBANK","IDBI":"IDBI","IIB":"INDUSINDBK","YES":"YESBANK","FB":"FEDERALBNK","IDFCFB":"IDFCFIRSTB","RBK":"RBLBANK","BANDHAN":"BANDHANBNK","AUBANK":"AUBANK"}
code2bb={"AXSB":("p","AXSB"),"BOB":("p","BOB"),"BOI":("e","Bank of India"),"CBK":("p","CBK"),"HDFCB":("p","HDFCB"),"ICICIBC":("p","ICICIBC"),"PNB":("p","PNB"),"SBIN":("p","SBIN"),"UNBK":("p","UNBK"),"KMB":("p","KMB"),"IIB":("p","IIB"),"FB":("p","FB"),"IDFCFB":("p","IDFCFB"),"RBK":("e","RBL Bank"),"BANDHAN":("p","BANDHAN"),"AUBANK":("p","AUBANK")}
flname={"AXSB":"Axis","BOB":"Bank of Baroda","BOI":"Bank of India","CBK":"Canara","CRPBK":"Corporation","HDFCB":"HDFC Bank","ICICIBC":"ICICI","OBC":"Oriental BoC","PNB":"PNB","SBIN":"SBI","SNDB":"Syndicate","UNBK":"Union","KMB":"Kotak","IDBI":"IDBI","IIB":"IndusInd","YES":"Yes Bank","FB":"Federal","IDFCFB":"IDFC First","RBK":"RBL","BANDHAN":"Bandhan","AUBANK":"AU SFB"}
def clean_bb(x):
    f=pd.DataFrame({c:((x[c]/x[c].rolling(5,center=True,min_periods=3).median()-1).abs()>.5)&x[c].notna() for c in IVC}).any(axis=1)
    flat=(x[IVC].nunique(axis=1)==1)
    return (x[IVC[0]]-x[IVC[2]]).where(~f&~flat)
days=raw["NSEBANK"].index
nse_sl=nse.assign(sl=nse.slope10*100).pivot(index="date",columns="sym",values="sl").reindex(days)
nse_sk=nse.assign(sk=(nse.iv90-nse.iv100)*100).pivot(index="date",columns="sym",values="sk").reindex(days)
bb={}
for c,(t,k) in code2bb.items():
    x=panel[k] if t=="p" else extra[k].astype(float); bb[code2nse[c]]=clean_bb(x).reindex(days)
bb=pd.DataFrame(bb)
bb["BANKNIFTY"]=clean_bb(raw["NSEBANK"]).reindex(days); bb["NIFTY"]=clean_bb(raw["NIFTY"]).reindex(days)
dates=sorted({pd.Timestamp(d) for v in mem.values() for d in v})
def members_on(t):
    prior=[d for d in dates if d<=t]
    return [] if not prior else [k.split()[0] for k,v in mem.items() if prior[-1].date().isoformat() in v]
M=pd.DataFrame(False,index=days,columns=list(flname))
for t in days:
    for c in members_on(t):
        if c in M.columns: M.at[t,c]=True
W=pd.DataFrame(index=days,columns=list(flname),dtype=float)
for c,nm in flname.items():
    f=fm[nm]; w=(f["PX"]*f["FLOAT"]).dropna()
    W[c]=[w.asof(t-pd.Timedelta(days=1)) if t-pd.Timedelta(days=1)>=w.index.min() else np.nan for t in days]
Wm=W.where(M).fillna(0); Wn=Wm.div(Wm.sum(axis=1),axis=0)
Wn.columns=[code2nse.get(c,c) for c in Wn.columns]
mk=raw["MARKET"]
ctrl=pd.DataFrame({"indiavix":mk["India VIX"].reindex(days),"bnret":np.log(raw["NSEBANK"]["PX_LAST"]).diff()})
pickle.dump(dict(nse_sl=nse_sl,nse_sk=nse_sk,bb=bb,W=Wn,ctrl=ctrl,days=days),open("ds.pkl","wb"))
print("members per day min/max",int(M.sum(axis=1).min()),int(M.sum(axis=1).max()))
print("weights sum range",Wn.sum(axis=1).min(),Wn.sum(axis=1).max())
