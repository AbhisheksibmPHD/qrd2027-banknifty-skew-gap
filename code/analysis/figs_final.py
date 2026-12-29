import pickle, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
exec(open("an4.py").read().split("res=[]")[0])
G=pickle.load(open("gaps.pkl","rb")); D=pickle.load(open("ds.pkl","rb"))
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","TeX Gyre Termes"],"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"legend.frameon":False})
EV=[(pd.Timestamp("2016-05-27"),"Weekly launch\n27 May 2016"),(pd.Timestamp("2024-11-20"),"Weekly withdrawal\n20 Nov 2024")]
OUT="../../figures/"
# Figure 1
fig,axs=plt.subplots(2,1,figsize=(6.8,5.2),sharex=True)
for ax,(meas,lab) in zip(axs,(("NSE_slope","Panel A. NSE measure"),("BBG_90_100","Panel B. Bloomberg measure"))):
    r=G[meas]; okd=r.gap.notna(); w=pd.DataFrame({"idx":wk(r.idx.where(okd)),"wavg":wk(r.wavg.where(okd)),"gap":wk(r.gap)})
    w=w[w.gap.notna()]; s=w.rolling(13,min_periods=7).mean()
    ax.plot(s.index,s.idx,color="black",lw=1.0,label="Bank Nifty skew")
    ax.plot(s.index,s.wavg,color="0.55",lw=1.0,ls="--",label="Weighted member skew")
    ax.fill_between(s.index,0,s.gap,color="0.82",lw=0,label="Gap (index minus members)")
    ax.axhline(0,color="0.3",lw=0.5)
    for d,t in EV: ax.axvline(d,color="0.25",lw=0.6,ls=":")
    ax.set_ylabel("Volatility points"); ax.set_title(lab,loc="left",fontsize=9)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=3,fontsize=8,bbox_to_anchor=(0.5,0.0))
for ax in axs:
    lo,hi=ax.get_ylim(); ax.set_ylim(lo,hi+1.6)
for d,t in EV: axs[0].text(d,axs[0].get_ylim()[1],t,fontsize=7,ha="center",va="top",bbox=dict(fc="white",ec="none",pad=1))
fig.tight_layout(rect=(0,0.05,1,1)); fig.savefig(OUT+"Figure1_skew_gap.png",dpi=400); plt.close(fig)
# Figure 2: binned scatter, weekly gap against realised member correlation
import json as _js
FS=pickle.load(open("final_series.pkl","rb")); FJ=_js.load(open("final_all.json")); rcw=FS["rc"]
fig,axs=plt.subplots(1,2,figsize=(6.8,2.9))
for ax,(key,lab) in zip(axs,(("NSE","Panel A. NSE measure"),("BBG","Panel B. Bloomberg measure"))):
    j=pd.concat([FS["WKS"][key].gap,rcw],axis=1,keys=["g","c"]).dropna()
    j["bin"]=pd.qcut(j.c,20,labels=False); bm=j.groupby("bin").mean()
    ax.scatter(bm.c,bm.g,s=14,color="black")
    b,_,a,_=FJ["T6"][key+"_uni"]; xx=np.linspace(bm.c.min(),bm.c.max(),50)
    ax.plot(xx,a+b*xx,color="0.5",lw=0.8,ls="--")
    ax.set_xlabel("Realised member correlation, past 63 days"); ax.set_ylabel("Mean weekly gap (volatility points)")
    ax.set_title(lab+f" ({len(j)} weeks)",loc="left",fontsize=9)
fig.tight_layout(); fig.savefig(OUT+"Figure2_gap_correlation.png",dpi=400); plt.close(fig)
# Figure 3: placebo distributions
A24,E24=pd.Timestamp("2024-10-01"),pd.Timestamp("2024-11-20"); E16=pd.Timestamp("2016-05-27")
fig,axs=plt.subplots(2,2,figsize=(6.8,4.6))
store={}
for i,(meas,lab) in enumerate((("NSE_slope","NSE measure"),("BBG_90_100","Bloomberg measure"))):
    y=wk(G[meas].gap)
    b24=reg(y,A24,E24)[0]; p24=np.array([reg(y,t,t+pd.Timedelta(weeks=7))[0] for t in pd.date_range("2012-07-06","2022-09-30",freq="W-FRI")])
    b16=reg(y,E16,E16)[0]; p16=[]
    for t in pd.date_range("2012-07-06","2022-09-30",freq="W-FRI"):
        if pd.Timestamp("2014-05-01")<=t<=pd.Timestamp("2018-06-30") or t>=pd.Timestamp("2022-11-01")-pd.Timedelta(weeks=104): continue
        p16.append(reg(y,t,t)[0])
    p16=np.array(p16); store[meas]=(b24,p24,b16,p16)
    for ax,(b,p,ev) in zip(axs[:,i],((b16,p16,"launch, May 2016"),(b24,p24,"withdrawal, November 2024"))):
        ax.hist(p,bins=30,color="0.75",edgecolor="white",lw=0.3); ax.axvline(b,color="black",lw=1.2)
        sh=np.mean(np.abs(p)>=abs(b))
        ax.set_title(f"{lab}: {ev}",loc="left",fontsize=8.5); ax.set_xlabel("Post-period coefficient (volatility points)"); ax.set_ylabel("Number of placebo dates")
        ax.text(0.02 if b>np.median(p) else 0.98,0.97,"Estimate: "+f"{b:.2f}".replace("-","\u2212")+f"\nPlacebo dates: {len(p)}\nShare as large: {sh:.2f}",transform=ax.transAxes,ha=("left" if b>np.median(p) else "right"),va="top",fontsize=7,bbox=dict(fc="white",ec="none",alpha=0.85,pad=1))
fig.tight_layout(); fig.savefig(OUT+"Figure4_placebo.png",dpi=400); plt.close(fig)
for k,(b24,p24,b16,p16) in store.items(): print(k,"2024",round(b24,3),len(p24),round(np.mean(np.abs(p24)>=abs(b24)),3),"| 2016",round(b16,3),len(p16),round(np.mean(np.abs(p16)>=abs(b16)),3))
# Figure 4: parity quarterly medians (monthly contracts, +-2% band)
x=pd.read_pickle("../nse/pcp_exp.pkl"); print("bands",x.band.unique()[:5],"monthly share",x.monthly.mean())
x=x[(x.band.astype(str).str.contains("2"))&(x.monthly)] if x.band.dtype!=float else x[(x.band==0.02)&(x.monthly)]
q=x.groupby([pd.PeriodIndex(x.date,freq="Q"),"sym"]).sgn.median().unstack()
q=q.loc["2018Q1":]
fig,ax=plt.subplots(figsize=(6.8,2.8))
ax.plot(q.index.to_timestamp(),q["NIFTY"],color="black",lw=1.0,marker="o",ms=2.5,label="Nifty 50")
ax.plot(q.index.to_timestamp(),q["BANKNIFTY"],color="0.55",lw=1.0,ls="--",marker="s",ms=2.5,label="Bank Nifty")
ax.axhline(0,color="0.3",lw=0.5); ax.axvline(pd.Timestamp("2024-11-20"),color="0.25",lw=0.6,ls=":")
ax.text(pd.Timestamp("2024-11-20"),ax.get_ylim()[1]*0.95,"20 Nov 2024",fontsize=7,ha="right",va="top")
ax.set_ylabel("Median deviation (basis points)"); ax.legend(loc="upper left",fontsize=8)
fig.tight_layout(); fig.savefig(OUT+"FigureA1_parity.png",dpi=400); plt.close(fig)
print(q.tail(8).round(2).to_string())
