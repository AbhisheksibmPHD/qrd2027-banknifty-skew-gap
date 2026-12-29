# Figure 3: bank-specific part of skew by ownership, 26-week moving average (greyscale)
import io,contextlib
s1=open("final_support.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s1[:s1.index("O={}; days=")])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman"],"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
fig,axs=plt.subplots(1,2,figsize=(6.8,2.9),sharey=True)
for ax,(S,lab) in zip(axs,((NSL,"Panel A. NSE measure"),(BBS,"Panel B. Bloomberg measure"))):
    c=[x for x in S.columns if x in C.columns]; sp=wkm((S[c]-(C[c]**3).mul(S["BANKNIFTY"],axis=0)).where(Wt[c]>0).loc["2010":])
    f=lambda q:sp[q].mean(axis=1).asfreq("W-FRI").rolling(26,min_periods=18).mean()
    ax.plot(f([x for x in c if x not in psu]),color="black",lw=1.1,label="Private banks"); ax.plot(f([x for x in c if x in psu]),color="0.55",lw=1.1,ls="--",label="State-owned banks"); ax.axhline(0,color="0.3",lw=0.5); ax.set_title(lab,loc="left",fontsize=9)
axs[0].set_ylabel("Bank-specific part (volatility points)"); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=2,fontsize=8,bbox_to_anchor=(0.5,0)); fig.tight_layout(rect=(0,.07,1,1)); fig.savefig("figures/Figure3_ownership.png",dpi=400)
