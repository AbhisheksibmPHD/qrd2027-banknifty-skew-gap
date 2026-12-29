# Weekly bank-specific parts with option-implied correlations (Buss-Vilkov form), saved for the joint model
import io,contextlib; ns={}; src=open("final_ref1.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.index("SR=pickle.load(open(\"share_series.pkl\"")],ns)
Q=ns["pickle"].load(open("implied_R_uncapped.pkl","rb")); ns["pd"].DataFrame({k:ns["build2"](S,k,Q).sp for k,S in (("NSE",ns["NSL"]),("BBG",ns["BBS"]))}).to_pickle("implied_sp.pkl")
# Average change in each bank's correlation with the index when the Buss-Vilkov form replaces the realised value
import json; C=ns["pickle"].load(open("implied_all.pkl","rb")); r=C["realised"].reindex(Q.index); m=Q.notna()&r.notna(); json.dump({"bank_change_in_R":(Q-r).where(m).mean().to_dict()},open("final_ref6.json","w"),indent=1)
