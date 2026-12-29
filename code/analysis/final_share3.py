# Leave one bank out: change in the bank-specific share, 2010-2014 against 2024-2026
s=open("final_share2.py").read(); 
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(s[:s.index("O={}\nnm=")])
O={}
for k,S in (("NSE",NSL),("BBG",BBS)):
    o={}
    for c in [x for x in CO if x in S.columns]:
        W1=W0.copy(); W1[c]=0; D=ser(S,W1); r=summ(D,n=2000); t=pd.Series((D.index-D.index[0]).days/365.25,index=D.index); f=sm.OLS(D.sp.values,sm.add_constant(t.values)).fit(cov_type="HAC",cov_kwds={"maxlags":26}); o[c]=[r["early"],r["late"],r["diff"],*r["ci"],f.params[1],f.bse[1]]
    O[k]=o; q=sorted(o.items(),key=lambda z:z[1][2]); print(k,"smallest",[(a,np.round(b,3).tolist()) for a,b in q[:3]],"largest",[(a,np.round(b,3).tolist()) for a,b in q[-1:]])
json.dump(O,open("final_share3.json","w"),indent=1,default=float)
