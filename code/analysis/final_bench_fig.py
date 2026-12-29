# Figure 4: smoothed level of the bank-specific part with pointwise 95% band, from the local-level model with AR(1) term of final_bench.py
import pickle, json, warnings, numpy as np, pandas as pd
warnings.simplefilter("ignore")
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
SR = pickle.load(open("share_series.pkl", "rb")); out = {}
fig, ax = plt.subplots(2, 1, figsize=(6.6, 4.8), sharex=True)
for a, (k, lab) in zip(ax, (("NSE", "Panel A. NSE measure"), ("BBG", "Panel B. Bloomberg measure"))):
    D = SR[k]; g = pd.date_range(D.index.min(), D.index.max(), freq="W-FRI"); y = D.sp.reindex(g)
    r = UC(y, level="rwalk", autoregressive=1, irregular=False).fit(disp=False, maxiter=1000)
    mod = r.model; mod.update(r.params); sim = mod.simulation_smoother(); S = []
    for j in range(500): sim.simulate(random_state=100 + j); S.append(sim.simulated_state[0].copy())
    S = np.array(S); lo, hi = np.percentile(S, [2.5, 97.5], axis=0); lev = pd.Series(r.smoothed_state[0], index=g)
    a.plot(y.index, y.values, color="0.72", lw=0.5, label="Weekly bank-specific part")
    a.fill_between(g, lo, hi, color="0.55", alpha=0.45, lw=0, label="95% band for the level")
    a.plot(lev, color="black", lw=1.5, label="Smoothed level")
    a.axhline(0, color="black", lw=0.4, ls=":"); a.set_title(lab, loc="left", fontsize=9); a.set_ylabel("Volatility points")
    a.set_xlim(pd.Timestamp("2010-01-01"), pd.Timestamp("2027-01-01"))
    out[k] = {"weeks": len(g), "band_mean_width": float((hi - lo).mean()), "lev_first": float(lev.iloc[0]), "lev_last": float(lev.iloc[-1])}
    print(k, out[k], "weekly min/max", float(np.nanmin(y.values)), float(np.nanmax(y.values)))
ax[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("figures/Figure4_level.png", dpi=400); plt.close(fig)
json.dump(out, open("final_bench_fig.json", "w"), indent=1)
