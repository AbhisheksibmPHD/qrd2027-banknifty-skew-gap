# (1) shares of member skew by period with block-bootstrap intervals; (2) split of the rise into index skew, correlation and own skewness; (3) weekly series for the figure
import io,contextlib,json,warnings; warnings.simplefilter("ignore")
s1=open("final_support.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(s1[:s1.index("O={}; days=")])
O={}; SR={}; PE=(("2010","2014"),("2015","2019"),("2020","2023"),("2024","2026"))
for k,S in (("NSE",NSL),("BBG",BBS)):
    D=build(S,k); D["sp"]=D.act-D.sys; SR[k]=D; o={}; rng=np.random.default_rng(11)
    def bs(a,b,n=5000,L=26):
        x=D.loc[a:b][["sp","act"]].values; m=len(x); st=rng.integers(0,m,size=(n,m//L+1)); ix=((st[:,:,None]+np.arange(L))%m).reshape(n,-1)[:,:m]; q=x[ix].mean(axis=1); return q[:,0]/q[:,1]
    B={}
    for a,b in PE: q=D.loc[a:b]; B[a]=bs(a,b); o[a]={"weeks":len(q),"act":q.act.mean(),"sys":q.sys.mean(),"sp":q.sp.mean(),"share":q.sp.mean()/q.act.mean(),"ci":np.percentile(B[a],[2.5,97.5]).tolist(),"idx":q.idx.mean(),"k3":q.k3.mean(),"ke":q.ke.mean(),"Se":q.sp.sum()/q.ke.sum()}
    d=B["2024"]-B["2010"]; o["change"]={"diff":o["2024"]["share"]-o["2010"]["share"],"ci":np.percentile(d,[2.5,97.5]).tolist()}
    a,b=o["2010"],o["2024"]; o["split"]={"rise":b["sp"]-a["sp"],"weight_part":(b["ke"]-a["ke"])*(a["Se"]+b["Se"])/2,"skew_part":(b["Se"]-a["Se"])*(a["ke"]+b["ke"])/2}
    q=pd.Series((D.index>="2024").astype(float),index=D.index); z=D[(D.index<"2015")|(D.index>="2024")]; f=sm.OLS(z.sp.values,sm.add_constant((z.index>="2024").astype(float))).fit(cov_type="HAC",cov_kwds={"maxlags":26}); o["rise_test"]=[f.params[1],f.bse[1],f.pvalues[1]]
    o["full"]={"share":D.sp.mean()/D.act.mean(),"weeks":len(D),"ci":None}; x=bs("2010","2026"); o["full"]["ci"]=np.percentile(x,[2.5,97.5]).tolist(); O[k]=o
    print(k,json.dumps(o,default=float,indent=0).replace("\n"," "))
json.dump(O,open("final_share.json","w"),indent=1,default=float); pickle.dump(SR,open("share_series.pkl","wb"))
