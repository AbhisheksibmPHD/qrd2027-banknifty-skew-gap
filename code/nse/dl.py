import sys, os, io, zipfile, datetime as dt, urllib.request, urllib.error, csv, gzip, concurrent.futures as cf, time
OUT="days"; os.makedirs(OUT,exist_ok=True)
SYMS={"BANKNIFTY","NIFTY","FINNIFTY","HDFCBANK","ICICIBANK","SBIN","AXISBANK","KOTAKBANK","INDUSINDBK","BANKBARODA","PNB","CANBK","UNIONBANK","FEDERALBNK","IDFCFIRSTB","IDFCBANK","IDFC","AUBANK","BANDHANBNK","YESBANK","IDBI","RBLBANK","BANKINDIA","MAHABANK","CORPBANK","ORIENTBANK","SYNDIBANK","ALBK","ANDHRABANK","INDIANB","HDFC","LICHSGFIN"} - {"HDFC","LICHSGFIN","IDFC"}
UA={"User-Agent":"Mozilla/5.0"}
M=["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"]
def urls(d):
    new=f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    old=f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d.year}/{M[d.month-1]}/fo{d.day:02d}{M[d.month-1]}{d.year}bhav.csv.zip"
    return (new,old) if d>=dt.date(2024,7,1) else (old,new)
def fetch(u):
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=40) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            time.sleep(1.5)
        except Exception: time.sleep(1.5)
    return "ERR"
def norm_old(rows):
    out=[]
    for r in rows:
        if r["SYMBOL"] not in SYMS: continue
        out.append((r["INSTRUMENT"],r["SYMBOL"],r["EXPIRY_DT"],r["STRIKE_PR"],r["OPTION_TYP"],r["CLOSE"],r["SETTLE_PR"],r["CONTRACTS"],r["OPEN_INT"],"",r["TIMESTAMP"]))
    return out
def norm_new(rows):
    mp={"IDO":"OPTIDX","IDF":"FUTIDX","STO":"OPTSTK","STF":"FUTSTK"}
    out=[]
    for r in rows:
        if r["TckrSymb"] not in SYMS or r["FinInstrmTp"] not in mp: continue
        out.append((mp[r["FinInstrmTp"]],r["TckrSymb"],r["XpryDt"],r["StrkPric"],r["OptnTp"] or "XX",r["ClsPric"],r["SttlmPric"],r["TtlTradgVol"],r["OpnIntrst"],r["UndrlygPric"],r["TradDt"]))
    return out
def one(d):
    fn=f"{OUT}/{d:%Y%m%d}.csv.gz"
    if os.path.exists(fn): return d,"have"
    status="none"
    for u in urls(d):
        b=fetch(u)
        if b=="ERR": status="err"; continue
        if b is None: continue
        try:
            z=zipfile.ZipFile(io.BytesIO(b)); txt=z.read(z.namelist()[0]).decode("utf8","ignore")
        except Exception: status="err"; continue
        rows=list(csv.DictReader(io.StringIO(txt)))
        if not rows: continue
        out=norm_new(rows) if "TckrSymb" in rows[0] else norm_old(rows)
        with gzip.open(fn,"wt") as f:
            w=csv.writer(f); w.writerow(["inst","sym","exp","strike","typ","close","settle","contracts","oi","und","date"]); w.writerows(out)
        return d,f"ok{len(out)}"
    if status=="err": return d,"err"
    open(fn+".none","w").close() if False else None
    return d,"none"
if __name__=="__main__":
    a=dt.date.fromisoformat(sys.argv[1]); b=dt.date.fromisoformat(sys.argv[2]); nth=int(sys.argv[3]); tmax=float(sys.argv[4])
    days=[a+dt.timedelta(i) for i in range((b-a).days+1) if (a+dt.timedelta(i)).weekday()<5]
    t0=time.time(); res={}
    with cf.ThreadPoolExecutor(nth) as ex:
        futs=[]
        for d in days: futs.append(ex.submit(one,d))
        for f in cf.as_completed(futs):
            d,s=f.result(); res[s[:4]]=res.get(s[:4],0)+1
            if time.time()-t0>tmax:
                for g in futs: g.cancel()
                break
    print(res,"elapsed",round(time.time()-t0))
