# Table A1, implied correlation row: 2024 event test with placebo dates
import pickle, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
exec(open("an4.py").read().split("res=[]")[0])
RLX=pickle.load(open("realised.pkl","rb")); yic=wk(RLX["ic"])
A24,E24=pd.Timestamp("2024-10-01"),pd.Timestamp("2024-11-20")
b,se,p,n=reg(yic,A24,E24); pl=np.array([reg(yic,t,t+pd.Timedelta(weeks=7))[0] for t in pd.date_range("2012-07-06","2022-09-30",freq="W-FRI")])
print(f"implied correlation 2024: N {n} coef {b:.3f} se {se:.3f} p {p:.3f} placebo n {len(pl)} share {np.mean(np.abs(pl)>=abs(b)):.3f}")
