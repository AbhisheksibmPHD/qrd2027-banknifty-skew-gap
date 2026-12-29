# Combine the per-year implied-volatility files (iv_YYYY.pkl, from iv.py) into 30-day constant-maturity measures.
import glob, pandas as pd
from agg import agg
SYMS_DROP={"ALBK","ANDHRABANK","ORIENTBANK","SYNDIBANK","CORPBANK","MAHABANK"}  # outside the baseline panel (see manuscript Section 4.3; an19.py adds two of them back)
parts=[]
for f in sorted(glob.glob("iv_*.pkl")):
    iv=pd.read_pickle(f); parts.append(agg(iv[~iv.sym.isin(SYMS_DROP)]))
pd.concat(parts,ignore_index=True).to_pickle("nse_30d.pkl")
