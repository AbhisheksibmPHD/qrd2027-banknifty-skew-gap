# Residual-resampling bootstrap of the LR test (constant level vs random-walk level) at AR orders 1..5, one source per run.
import sys, pickle, json, warnings, numpy as np, pandas as pd
warnings.simplefilter("ignore")
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
k = sys.argv[1]; D = pickle.load(open("share_series.pkl", "rb"))[k]
g = pd.date_range(D.index.min(), D.index.max(), freq="W-FRI"); y = D.sp.reindex(g); N = len(g); mask = y.isna().values
from ucfit import pair, _fit
BAD = [0]
O = {}
for p in range(1, 6):
    a, b, LR, bad0 = pair(y, p, thresh=-1)
    z = np.asarray(a.standardized_forecasts_error[0], float)[10:]; z = z[np.isfinite(z)]; z = (z - z.mean()) / z.std()
    s2 = a.params["sigma2.ar"]; ph = np.array([a.params[f"ar.L{i}"] for i in range(1, p + 1)]); mu = float(a.smoothed_state[0, -1])
    rng = np.random.default_rng(11); lrs = []; BAD[0] = 0
    for _ in range(299):
        e = rng.choice(z, size=N + 300, replace=True) * np.sqrt(s2); u = np.zeros(N + 300)
        for t in range(p, N + 300): u[t] = (ph * u[t - p:t][::-1]).sum() + e[t]
        ys = pd.Series(mu + u[300:], index=g); ys[mask] = np.nan
        try:
            _a, _b, lr_, bd = pair(ys, p); lrs.append(lr_); BAD[0] += bd
        except Exception: pass
    lrs = np.array(lrs)
    O[p] = {"LR": LR, "p": float((1 + (lrs >= LR).sum()) / (1 + len(lrs))), "q95": float(np.percentile(lrs, 95)), "q99": float(np.percentile(lrs, 99)), "max": float(lrs.max()), "n": int(len(lrs)), "LR_fit_not_converged": bad0, "not_converged_fits": int(BAD[0]), "ar": [float(x) for x in ph]}
    print(k, p, json.dumps(O[p]), flush=True)
json.dump(O, open(f"final_bench_diag3_{k}.json", "w"), indent=1)
