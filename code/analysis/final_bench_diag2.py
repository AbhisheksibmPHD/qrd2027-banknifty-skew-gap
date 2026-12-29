# Does a constant level survive richer short-run dynamics? AR order p = 1..5 for the constant-level model and the random-walk-level model,
# Ljung-Box on standardized residuals, and a residual bootstrap of the LR statistic under the constant-level AR(p) null with p chosen by BIC.
import pickle, json, warnings, numpy as np, pandas as pd
warnings.simplefilter("ignore")
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
SR = pickle.load(open("share_series.pkl", "rb")); O = {}
def fit(y, kind, ar):
    m = UC(y, level="fixed intercept", autoregressive=ar) if kind == "const" else UC(y, level="rwalk", autoregressive=ar, irregular=False)
    return m.fit(disp=False, maxiter=2000)
def lb(r):
    z = np.asarray(r.standardized_forecasts_error[0], float)[10:]; z = z[np.isfinite(z)]
    return float(acorr_ljungbox(z, lags=[26])["lb_pvalue"].iloc[0]), z
for k, D in SR.items():
    g = pd.date_range(D.index.min(), D.index.max(), freq="W-FRI"); y = D.sp.reindex(g); N = len(g); mask = y.isna().values; o = {"orders": {}}
    R = {}
    for p in range(1, 6):
        a = fit(y, "const", p); b = fit(y, "ll", p); R[p] = (a, b)
        o["orders"][p] = {"const_aic": float(2 * len(a.params) - 2 * a.llf), "const_bic": float(len(a.params) * np.log(N) - 2 * a.llf), "ll_aic": float(2 * len(b.params) - 2 * b.llf), "ll_bic": float(len(b.params) * np.log(N) - 2 * b.llf),
                          "LR": float(2 * (b.llf - a.llf)), "lb26_const": lb(a)[0], "lb26_ll": lb(b)[0], "converged": [bool(a.mle_retvals.get("converged", True)), bool(b.mle_retvals.get("converged", True))]}
        print(k, p, json.dumps(o["orders"][p]), flush=True)
    pb = min(o["orders"], key=lambda p: o["orders"][p]["const_bic"]); o["p_bic"] = int(pb)
    # bootstrap under the constant-level AR(p) null, p chosen by BIC for the constant model
    a, b = R[pb]; z0 = lb(a)[1]; z0 = (z0 - z0.mean()) / z0.std(); s2 = a.params["sigma2.ar"]; ph = np.array([a.params[f"ar.L{i}"] for i in range(1, pb + 1)]); mu = float(a.smoothed_state[0, -1])
    LR = float(2 * (b.llf - a.llf)); rng = np.random.default_rng(11); lrs = []
    for _ in range(299):
        e = rng.choice(z0, size=N + 300, replace=True) * np.sqrt(s2); u = np.zeros(N + 300)
        for t in range(pb, N + 300): u[t] = (ph * u[t - pb:t][::-1]).sum() + e[t]
        ys = pd.Series(mu + u[300:], index=g); ys[mask] = np.nan
        try: lrs.append(2 * (fit(ys, "ll", pb).llf - fit(ys, "const", pb).llf))
        except Exception: pass
    lrs = np.array(lrs); o["boot"] = {"p_order": int(pb), "LR_obs": LR, "p": float((1 + (lrs >= LR).sum()) / (1 + len(lrs))), "q95": float(np.percentile(lrs, 95)), "q99": float(np.percentile(lrs, 99)), "max": float(lrs.max()), "n": int(len(lrs))}
    print(k, "BOOT", json.dumps(o["boot"]), flush=True); O[k] = o
json.dump(O, open("final_bench_diag2.json", "w"), indent=1, default=float)
