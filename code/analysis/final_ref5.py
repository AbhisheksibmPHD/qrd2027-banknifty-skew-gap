# Sensitivity of the option-implied split to the form of the correlation adjustment.
# Form 1 (final_ref1.py): Buss-Vilkov shift towards one, or shrinkage towards zero, of the pairwise correlations.
# Form 2: proportional. For any index, sum_i w_i s_i R_i = s_I. Realised bank-index correlations are scaled by one factor per day so that this holds with implied volatilities.
import io,contextlib,json,warnings; warnings.simplefilter("ignore"); ns={}
src=open("final_ref1.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.index("SR=pickle.load(open(\"share_series.pkl\"")],ns)
g=globals(); [g.__setitem__(k,ns[k]) for k in ("np","pd","sm","pickle","Wt","R","RI","ATM","banks","days","real","NSL","BBS","build2","summ","cap","hacm","SER")]
O={}
def prop(capw=None):
    out=pd.DataFrame(np.nan,index=days,columns=banks); f=[]; cl=0
    for d in days:
        if d not in ATM.index or d not in real.index: continue
        w=Wt.loc[d,banks].values.astype(float); s=ATM[banks].loc[d].values.astype(float); r=real[banks].loc[d].values.astype(float); sI=ATM["BANKNIFTY"].get(d,np.nan); full=np.nansum(Wt.loc[d].values.astype(float))
        o=np.isfinite(w)&(w>0)&np.isfinite(s)&(s>0)&np.isfinite(r)
        if not np.isfinite(sI) or o.sum()<3 or w[o].sum()/full<.8: continue
        a=cap(w[o],capw)*s[o]; c=sI/(a@r[o]); q=c*r[o]; cl+=int((q>1).sum()); out.loc[d,np.array(banks)[o]]=np.minimum(q,1.); f.append((d,c))
    f=pd.Series(dict(f)); return out,f,cl
psu=["BANKBARODA","BANKINDIA","CANBK","PNB","SBIN","UNIONBANK"]; wkm=lambda x:x.resample("W-FRI").mean()
def own(S,CC):
    cols=[c for c in S.columns if c in CC.columns]; h=(Wt[cols]>0)&S[cols].notna()&CC[cols].reindex(S.index).notna()&S["BANKNIFTY"].notna().values[:,None]; co=(CC[cols].reindex(S.index)**3).mul(S["BANKNIFTY"],axis=0); r={}
    for lab,Z in (("skew",S[cols]),("common",co),("specific",S[cols]-co)):
        z=wkm(Z.where(h).loc["2010":]); q=z[[c for c in cols if c in psu]].mean(axis=1)-z[[c for c in cols if c not in psu]].mean(axis=1); r[lab]=[float(v) for v in hacm(q,26)[:3]]
    r["ratio"]=r["specific"][0]/r["skew"][0]; return r
C={"realised":real}
for nm,cp in (("uncapped",None),("cap20",.2)):
    C["bv_"+nm]=pickle.load(open(f"implied_R_{nm}.pkl","rb")); C["prop_"+nm],f,cl=prop(cp); O["scale_"+nm]=dict(mean=float(f.mean()),clipped=cl,days=len(f),above1=float((f>1).mean()),periods=[float(f.loc[a:b].mean()) for a,b in (("2010","2014"),("2015","2019"),("2020","2023"),("2024","2026"))]); print(nm,O["scale_"+nm])
pickle.dump(C,open("implied_all.pkl","wb"))
for q,CC in C.items():
    P=[np.nanmean(CC[[c for c in banks if c in psu]].loc["2010":].values),np.nanmean(CC[[c for c in banks if c not in psu]].loc["2010":].values)]
    for k,S in (("NSE",NSL),("BBG",BBS)):
        o=summ(build2(S,k,CC)); o["own"]=own(S,CC); O[f"{q}_{k}"]=o
        print(f"{q:14s} {k} full {100*o['full']['share']:.0f}% r {o['full']['r']:.3f} | {100*o['2010']['share']:.0f}->{100*o['2024']['share']:.0f} ({100*o['change']['diff']:.0f}; {100*o['change']['ci'][0]:.1f} to {100*o['change']['ci'][1]:.1f}) rise {o['rise'][0]:.2f} ({o['rise'][1]:.2f}) p {o['rise'][2]:.4f} | beta {o['law'][0]:.2f} ({o['law'][1]:.2f}) p {o['law'][2]:.4f} | own {o['own']['skew'][0]:.2f} common {o['own']['common'][0]:.2f} ({o['own']['common'][1]:.2f}) spec {o['own']['specific'][0]:.2f} ({o['own']['specific'][1]:.2f}) ratio {o['own']['ratio']:.2f} | meanR state {P[0]:.3f} private {P[1]:.3f}")
json.dump(O,open("final_ref5.json","w"),indent=1,default=float)
