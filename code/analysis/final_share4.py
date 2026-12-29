# Swings in the share: range of two-year windows, early against all later years, link with correlation, trend with correlation held constant
import pickle,json,numpy as np,pandas as pd,statsmodels.api as sm
from scipy.stats import spearmanr
SR=pickle.load(open("share_series.pkl","rb")); O={}
for k,D in SR.items():
    o={}; w=D[["sp","act"]].asfreq("W-FRI").rolling(104,min_periods=70).mean(); s=(w.sp/w.act).dropna(); o["window"]=[s.min(),str(s.idxmin().date()),s.max(),str(s.idxmax().date())]
    rng=np.random.default_rng(11); L=26
    def bs(x,n=5000): m=len(x); st=rng.integers(0,m,size=(n,m//L+1)); ix=((st[:,:,None]+np.arange(L))%m).reshape(n,-1)[:,:m]; q=x[ix].mean(axis=1); return q[:,0]/q[:,1]
    a=D.loc["2010":"2014"][["sp","act"]].values; b=D.loc["2015":][["sp","act"]].values; o["later"]=[a[:,0].mean()/a[:,1].mean(),b[:,0].mean()/b[:,1].mean(),*np.percentile(bs(b)-bs(a),[2.5,97.5])]
    y=D.groupby(D.index.year)[["sp","act","k3","idx"]].mean(); y["sh"]=y.sp/y.act; o["annual"]={int(i):round(float(v),3) for i,v in y.sh.items()}; o["spearman_k3"]=list(map(float,spearmanr(y.sh,y.k3))); o["spearman_year"]=list(map(float,spearmanr(y.sh,y.index)))
    t=(D.index-pd.Timestamp("2010-01-01")).days/365.25
    f=sm.OLS(D.sp.values,sm.add_constant(np.c_[t,D.k3.values])).fit(cov_type="HAC",cov_kwds={"maxlags":26}); o["trend_k3"]=[f.params[1],f.bse[1],f.pvalues[1],f.params[2],f.bse[2],f.pvalues[2],D.k3.std()]
    f=sm.OLS(D.sp.values,sm.add_constant(t.values if hasattr(t,"values") else t)).fit(cov_type="HAC",cov_kwds={"maxlags":26}); o["trend"]=[f.params[1],f.bse[1],f.pvalues[1]]
    f=sm.OLS(D.act.values,sm.add_constant(D.k3.values)).fit(cov_type="HAC",cov_kwds={"maxlags":26}); o["act_k3"]=[f.params[1],f.bse[1],f.pvalues[1]]
    O[k]=o; print(k,json.dumps(o,default=float))
x=[O[k]["annual"] for k in O]; print("sources, annual share",spearmanr(list(x[0].values()),list(x[1].values())))
O["sources"]=list(map(float,spearmanr(list(x[0].values()),list(x[1].values())))); json.dump(O,open("final_share4.json","w"),indent=1,default=float)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman"],"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(2,1,figsize=(6.6,4.6),sharex=True,gridspec_kw={"height_ratios":[1.7,1]})
for k,lab,c,ls in (("NSE","NSE measure","black","-"),("BBG","Bloomberg measure","0.5","--")):
    D=SR[k]; w=D[["sp","act"]].asfreq("W-FRI").rolling(104,min_periods=70).mean(); ax[0].plot(100*w.sp/w.act,color=c,ls=ls,lw=1.3,label=lab)
ax[0].set_ylim(0,72); ax[0].set_ylabel("Share of member skew (%)"); ax[0].set_title("Panel A. Bank-specific share",loc="left",fontsize=9); ax[0].legend(fontsize=8,frameon=False,loc="upper left")
K=SR["BBG"].k3.asfreq("W-FRI").rolling(104,min_periods=70).mean(); ax[1].plot(K,color="black",lw=1.3); ax[1].set_ylim(0.2,0.7); ax[1].set_ylabel("Cubed correlation"); ax[1].set_title("Panel B. Weighted average of the cubed correlation between bank and index returns",loc="left",fontsize=9); ax[1].set_xlim(pd.Timestamp("2011-01-01"),pd.Timestamp("2027-01-01"))
fig.tight_layout(); fig.savefig("figures/Figure2_share.png",dpi=400)
