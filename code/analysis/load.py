import pandas as pd, numpy as np, datetime as dt
from openpyxl import load_workbook
U="../../data/bloomberg/"  # licensed Bloomberg workbooks, not distributed
FA=U+"QRD_D2_A_Index_Market.xlsx"; FC=U+"QRD_D2_C_Bank_History.xlsx"
FW1=U+"QRD_Bank_Skew_CDS_Bloomberg_Data.xlsx"; FD=U+"QRD_D2_D_Weights_ExtraBanks_Futures.xlsx"; FE=U+"QRD_D2_E_Weights_Fix.xlsx"
def num(x): return x if isinstance(x,(int,float)) and not isinstance(x,bool) else np.nan
def block(ws,hdr_row,c0,ncols,first_row):
    hdr=[ws.cell(hdr_row,c0+j).value for j in range(ncols)]
    rows=[]
    for r in ws.iter_rows(min_row=first_row,min_col=c0,max_col=c0+ncols-1,values_only=True):
        d=r[0]
        if not isinstance(d,dt.datetime): 
            if d is None: break
            continue
        rows.append((d,)+tuple(num(v) for v in r[1:]))
    df=pd.DataFrame(rows,columns=["Date"]+hdr[1:]); return df.set_index("Date")
def load_all():
    out={}
    a=load_workbook(FA,data_only=True)
    out["NIFTY"]=block(a["P1_NIFTY"],4,1,42,5); out["NSEBANK"]=block(a["P1_NSEBANK"],4,1,42,5)
    m=a["P1_Market"]
    mk={}
    for i in range(8):
        c0=1+3*i; name=m.cell(3,c0).value
        s=block(m,5,c0,2,6)
        mk[name]=s["PX_LAST"]
    out["MARKET"]=mk
    c=load_workbook(FC,data_only=True); w1=load_workbook(FW1,data_only=True)
    banks=["HDFCB","ICICIBC","SBIN","AXSB","KMB","IIB","BOB","PNB","CBK","UNBK","FB","IDFCFB","AUBANK","BANDHAN"]
    out["BANK"]={}
    for b in banks:
        hist=block(c["E_"+b],4,1,10,5)
        wsn=b if b in w1.sheetnames else "IDFCFIRS"
        rec=block(w1[wsn],4,1,14,5)
        out["BANK"][b]=(hist,rec)
    return out
if __name__=="__main__":
    import pickle; d=load_all(); pickle.dump(d,open("raw.pkl","wb"))
    for k in ("NIFTY","NSEBANK"): print(k,d[k].shape,d[k].index.min(),d[k].index.max())
    print({k:(v.shape,v.index.min(),v.index.max()) for k,v in d["MARKET"].items()})
    for b,(h,r) in d["BANK"].items(): print(b,h.shape,h.index.min(),h.index.max(),r.shape,r.index.min(),r.index.max())
