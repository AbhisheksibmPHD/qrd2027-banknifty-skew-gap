# Equation (4) with measurement error in the index skew. Each source is instrumented by the other. Newey-West (26 lags) sandwich errors.
import pickle,json,numpy as np,pandas as pd
from scipy import stats
SR=pickle.load(open("share_series.pkl","rb")); a,b=SR["NSE"],SR["BBG"]; J=a.join(b,lsuffix="_n",rsuffix="_b",how="inner"); print("common weeks",len(J))
def nw(Zu,L=26):
    n=len(Zu); S=Zu.T@Zu
    for l in range(1,L+1): g=Zu[l:].T@Zu[:-l]; S+=(1-l/(L+1))*(g+g.T)
    return S
def iv(y,X,Z,L=26):
    A=np.linalg.inv(Z.T@X); be=A@Z.T@y; u=y-X@be; V=A@nw(Z*u[:,None],L)@A.T; return be,np.sqrt(np.diag(V)),V
def first(x,Z,k,L=26):
    A=np.linalg.inv(Z.T@Z); g=A@Z.T@x; u=x-Z@g; V=A@nw(Z*u[:,None],L)@A.T; return g[k],g[k]/np.sqrt(V[k,k]),(g[k]/np.sqrt(V[k,k]))**2
O={"weeks":len(J)}; n=len(J); one=np.ones(n)
for k,o in (("n","b"),("b","n")):
    y=J["act_"+k].values; K=J["sys_"+k].values; H=J["ke_"+k].values; Kz=J["sys_"+o].values; Hz=J["ke_"+o].values; I=J["idx_"+k].values; Iz=J["idx_"+o].values
    r={}
    for nm,X,Z in (("ols_nocons",np.c_[K,H],np.c_[K,H]),("iv_nocons",np.c_[K,H],np.c_[Kz,H]),("ols_cons",np.c_[K,H,one],np.c_[K,H,one]),("iv_cons",np.c_[K,H,one],np.c_[Kz,H,one]),("ols_K_only_cons",np.c_[K,one],np.c_[K,one]),("iv_K_only_cons",np.c_[K,one],np.c_[Kz,one]),("ols_I",np.c_[I,one],np.c_[I,one]),("iv_I",np.c_[I,one],np.c_[Iz,one])):
        be,se,_=iv(y,X,Z); f=first(X[:,0],Z,0); r[nm]=dict(b=be.tolist(),se=se.tolist(),p1=float(2*stats.norm.sf(abs((be[0]-1)/se[0]))),F=float(f[2])); print({"n":"NSE","b":"BBG"}[k],nm,np.round(be,3),np.round(se,3),"p(b=1) %.3f"%r[nm]["p1"],"first-stage F %.1f"%f[2])
    O[{"n":"NSE","b":"BBG"}[k]]=r
print("corr sys across sources",J.sys_n.corr(J.sys_b),"act",J.act_n.corr(J.act_b),"sp",J.sp_n.corr(J.sp_b),"changes sp",J.sp_n.diff().corr(J.sp_b.diff()))
O["corr"]=dict(sys=J.sys_n.corr(J.sys_b),act=J.act_n.corr(J.act_b),sp=J.sp_n.corr(J.sp_b),dsp=J.sp_n.diff().corr(J.sp_b.diff()))
json.dump(O,open("final_ref2.json","w"),indent=1,default=float)
