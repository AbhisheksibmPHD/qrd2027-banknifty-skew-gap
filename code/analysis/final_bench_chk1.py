# Looks for bootstrap draws whose fit did not converge (NSE, AR(1), seed 11) and refits the first one with other optimisers. With the data of 30 December 2026 every draw converges.
import pickle, json, warnings, numpy as np, pandas as pd
warnings.simplefilter("ignore")
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
from ucfit import pair, _mod
SR = pickle.load(open("share_series.pkl", "rb")); D = SR["NSE"]
g = pd.date_range(D.index.min(), D.index.max(), freq="W-FRI"); y = D.sp.reindex(g); N = len(g); mask = y.isna().values
r0 = UC(y, level="fixed intercept", autoregressive=1).fit(disp=False, maxiter=1000)
phi = r0.params["ar.L1"]; s2 = r0.params["sigma2.ar"]; mu = float(r0.smoothed_state[0, -1]); rng = np.random.default_rng(11)
out = None
for i in range(499):
    e = rng.normal(0, np.sqrt(s2), N + 200); u = np.zeros(N + 200)
    for t in range(1, N + 200): u[t] = phi * u[t - 1] + e[t]
    ys = pd.Series(mu + u[200:], index=g); ys[mask] = np.nan
    a, b, lr, bd = pair(ys, 1)
    if bd: out = (i, ys, a, b, lr); break
if out is None:
    print("every bootstrap draw converged"); json.dump({"draw": None}, open("final_bench_chk1.json", "w")); raise SystemExit
i, ys, a, b, lr = out
print("draw", i, "LR", lr, "const converged", a.mle_retvals.get("converged"), "ll converged", b.mle_retvals.get("converged"), "llf", a.llf, b.llf)
best = {}
for kind, ref in (("const", a), ("ll", b)):
    m = _mod(ys, kind, 1); res = [(ref.llf, "ucfit")]
    for meth in ("lbfgs", "bfgs", "nm", "powell", "cg"):
        for sp in (None, ref.params):
            try:
                r = m.fit(start_params=sp, method=meth, disp=False, maxiter=20000)
                res.append((float(r.llf), meth + ("" if sp is None else "+start"), bool(r.mle_retvals.get("converged", True))))
            except Exception as ex: res.append((float("nan"), meth, str(ex)[:30]))
    best[kind] = max(x[0] for x in res if x[0] == x[0]); print(kind, [ (round(x[0],4),)+tuple(x[1:]) for x in res])
lr2 = 2 * (best["ll"] - best["const"]); print("best-of-all LR for this draw:", lr2)
json.dump({"draw": i, "LR_ucfit": lr, "LR_best": lr2}, open("final_bench_chk1.json", "w"))
