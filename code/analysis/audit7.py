import pickle, json, pandas as pd, numpy as np, datetime as dt
from openpyxl import load_workbook
from load import FD, FE, num
IVC=[f"30DAY_IMPVOL_{m}.0%MNY_DF" for m in (90,95,100,105,110)]
panel={k:v.astype(float) for k,v in pickle.load(open("panel_raw.pkl","rb")).items()}
# extras from File D
wd=load_workbook(FD,data_only=True); e=wd["ExtraBanks"]
code={"RBK":"RBL Bank","BOI":"Bank of India","ALBK":"Allahabad","SNDB":"Syndicate","ANDB":"Andhra","CRPBK":"Corporation","OBC":"Oriental","INBK":"Indian Bank"}
names=[e.cell(2,1+11*i).value for i in range(10)]
extra={}
for i,nm in enumerate(names):
    c0=1+11*i; rows=[]
    for r in range(6,e.max_row+1):
        d=e.cell(r,c0).value
        if not isinstance(d,dt.datetime): 
            if d is None: break
            continue
        rows.append((d,)+tuple(num(e.cell(r,c0+1+j).value) for j in range(9)))
    if rows:
        df=pd.DataFrame(rows,columns=["Date","PX_LAST","PX_VOLUME","CUR_MKT_CAP","VOLATILITY_30D"]+IVC).set_index("Date"); extra[nm]=df
print({k:(len(v),v[IVC[2]].notna().sum()) for k,v in extra.items()})
pickle.dump(extra,open("extra.pkl","wb"))
# float monthly from File E
we=load_workbook(FE,data_only=True); f=we["Float_M"]
fm={}
for i in range(21):
    c0=1+7*i; nm=f.cell(2,c0).value; rows=[]
    for r in range(6,300):
        d=f.cell(r,c0).value
        if not isinstance(d,dt.datetime): break
        rows.append((d,)+tuple(num(f.cell(r,c0+1+j).value) for j in range(5)))
    fm[nm]=pd.DataFrame(rows,columns=["Date","PX","MCAP","SH","FFPCT","FLOAT"]).set_index("Date")
pickle.dump(fm,open("float_m.pkl","wb"))
print({k:len(v) for k,v in fm.items()})
