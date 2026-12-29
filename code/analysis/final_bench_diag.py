# Diagnostics for the state-space models of the bank-specific part (final_bench.py):
# residual autocorrelation, tails, AR(2) alternative, and a bootstrap of the likelihood-ratio test that resamples residuals instead of drawing normal errors.
import pickle, json, warnings, numpy as np, pandas as pd
warnings.simplefilter("ignore")
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
SR = pickle.load(open("share_series.pkl", "rb")); O = {}
def fit(y, kind, ar=1):
    if kind == "const": m = UC(y, level="fixed intercept", autoregressive=ar)
    else: m = UC(y, level="rwalk", autoregressive=ar, irregular=False)
    return m.fit(disp=False, maxiter=1000)
for k, D in SR.items():
    g = pd.date_range(D.index.min(), D.index.max(), freq="W-FRI"); y = D.sp.reindex(g); N = len(g); mask = y.isna().values
    r0 = fit(y, "const"); r2 = fit(y, "ll"); o = {}
    for nm, r in (("const", r0), ("ll", r2)):
        z = np.asarray(r.standardized_forecasts_error[0], float)[10:]; z = z[np.isfinite(z)]
        o[nm] = {"n": int(len(z)), "lb13": float(acorr_ljungbox(z, lags=[13])["lb_pvalue"].iloc[0]), "lb26": float(acorr_ljungbox(z, lags=[26])["lb_pvalue"].iloc[0]),
                 "lb26_sq": float(acorr_ljungbox(z ** 2, lags=[26])["lb_pvalue"].iloc[0]), "skew": float(stats.skew(z)), "exkurt": float(stats.kurtosis(z)), "jb_p": float(stats.jarque_bera(z).pvalue)}
    a2 = fit(y, "const", 2); l2 = fit(y, "ll", 2)
    o["ar2"] = {"const_aic": float(2 * len(a2.params) - 2 * a2.llf), "const_aic_ar1": float(2 * len(r0.params) - 2 * r0.llf), "const_LR_vs_ar1": float(2 * (a2.llf - r0.llf)),
                "ll_aic": float(2 * len(l2.params) - 2 * l2.llf), "ll_aic_ar1": float(2 * len(r2.params) - 2 * r2.llf), "ll_LR_vs_ar1": float(2 * (l2.llf - r2.llf)),
                "ar2_coef_const": float(a2.params["ar.L2"]), "ar2_coef_ll": float(l2.params["ar.L2"]), "LR_ll_vs_const_ar2": float(2 * (l2.llf - a2.llf))}
    # residual bootstrap of the LR (null: constant level with AR(1)); innovations resampled from the standardized one-step errors
    z0 = np.asarray(r0.standardized_forecasts_error[0], float)[10:]; z0 = z0[np.isfinite(z0)]; z0 = (z0 - z0.mean()) / z0.std()
    phi = r0.params["ar.L1"]; s2 = r0.params["sigma2.ar"]; mu = float(r0.smoothed_state[0, -1]); rng = np.random.default_rng(11); lrs = []
    for _ in range(499):
        e = rng.choice(z0, size=N + 200, replace=True) * np.sqrt(s2); u = np.zeros(N + 200)
        for t in range(1, N + 200): u[t] = phi * u[t - 1] + e[t]
        ys = pd.Series(mu + u[200:], index=g); ys[mask] = np.nan
        a = fit(ys, "const"); b = fit(ys, "ll"); lrs.append(2 * (b.llf - a.llf))
    lrs = np.array(lrs); LR = float(2 * (r2.llf - r0.llf))
    o["resid_boot"] = {"LR_obs": LR, "p": float((1 + (lrs >= LR).sum()) / (1 + len(lrs))), "q95": float(np.percentile(lrs, 95)), "q99": float(np.percentile(lrs, 99)), "max": float(lrs.max()), "n": 499}
    print(k, json.dumps(o, default=float)); O[k] = o
json.dump(O, open("final_bench_diag.json", "w"), indent=1, default=float)
