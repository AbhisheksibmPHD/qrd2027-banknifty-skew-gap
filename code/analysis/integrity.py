# Data-integrity checks run before any result is used
import glob, gzip, os, re, pickle, pandas as pd, numpy as np
P=lambda *a:print(*a,flush=True)
files=sorted(glob.glob("../nse/days/*.csv.gz"))
bad=[]; rows=[]
for f in files:
    d=pd.read_csv(f,dtype=str,usecols=["date","exp","inst","sym"])
    fn=os.path.basename(f)[:8]; u=d["date"].dropna().unique()
    parsed={pd.to_datetime(x,format="%d-%b-%Y",errors="coerce") if re.match(r"^\d{2}-[A-Za-z]{3}-\d{4}$",x) else
            pd.to_datetime(x,format="%Y-%m-%d",errors="coerce") if re.match(r"^\d{4}-\d{2}-\d{2}",x) else
            pd.to_datetime(x,format="%d-%b-%y",errors="coerce") for x in u}
    if len(parsed)!=1 or list(parsed)[0]!=pd.Timestamp(fn): bad.append((fn,list(u)[:3]))
    rows.append((pd.Timestamp(fn),len(d)))
P("1. files whose internal date differs from the file name (explicit formats):",len(bad),bad[:5])
s=pd.Series(dict(rows))
bb=pickle.load(open("raw.pkl","rb"))["NSEBANK"]["PX_LAST"].dropna()
c=pd.DataFrame({"files":s.resample("ME").size(),"bbg_days":bb.resample("ME").size()}).loc["2010":]
off=c[(c.files-c.bbg_days).abs()>1]; P("2. months where bhavcopy days differ from Bloomberg trading days by more than 1:",len(off)); P(off.to_string() if len(off) else "")
iv=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("../nse/iv_*.pkl"))])
P("3. IV rows with date not in the file-date set:",(~iv.date.isin(s.index)).sum(),"| expiry before date:",(iv.exp<iv.date).sum(),"| duplicates (date,sym,exp):",iv.duplicated(["date","sym","exp"]).sum())
n=pd.read_pickle("../nse/nse_30d.pkl")
P("4. 30-day panel: dates outside file dates",(~n.date.isin(s.index)).sum(),"| duplicates (date,sym)",n.duplicated(["date","sym"]).sum())
bn=n[n.sym=="BANKNIFTY"].set_index("date").slope10.notna(); m=bn.resample("ME").mean().loc["2010":]
P("5. share of trading days with a Bank Nifty NSE skew, by year (min month):"); P(m.groupby(m.index.year).min().round(2).to_dict())
D=pickle.load(open("ds.pkl","rb"))
P("6. ds index unique and sorted:",D["days"].is_unique,D["days"].is_monotonic_increasing,"| weights sum (min,max):",round(D["W"].sum(axis=1).loc["2010":].min(),4),round(D["W"].sum(axis=1).loc["2010":].max(),4))
for k,x in pickle.load(open("raw.pkl","rb")).items():
    if isinstance(x,pd.DataFrame): P(f"7. Bloomberg {k}: dates unique {x.index.is_unique}, sorted {x.index.is_monotonic_increasing}, weekend dates {(x.index.dayofweek>=5).sum()}")
pc=pd.read_pickle("../nse/pcp_daily.pkl"); P("8. parity file: dates outside file dates",(~pd.to_datetime(pc.date).isin(s.index)).sum())
