# Benchmark models for member skew and a state-space model of the bank-specific part.
# Input: share_series.pkl (weekly idx, act, k3, ke, sys, sp = act - sys) written by final_share.py.
# Part A: five models of weekly member skew, in-sample and expanding-window out-of-sample (from 2015).
# Part B: dynamics of the bank-specific part: constant mean, linear trend and local level, each with AR(1) errors.
# Part C: out-of-sample forecasts of the bank-specific part at 1 and 13 weeks.
import pickle, json, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.simplefilter("ignore")
SR = pickle.load(open("share_series.pkl", "rb")); O = {}
L = 26

def dm(d):
    f = sm.OLS(np.asarray(d, float), np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    return [float(f.params[0]), float(f.bse[0]), float(f.pvalues[0])]

MODELS = ["M0", "M1", "M2", "M3", "M4"]
def preds(Tr, Te):
    out = {"M0": Te.idx.values.copy()}
    X = np.c_[np.ones(len(Tr)), Tr.idx.values]; b = np.linalg.lstsq(X, Tr.act.values, rcond=None)[0]; out["M1"] = b[0] + b[1] * Te.idx.values
    out["M2"] = Te.sys.values.copy()
    sbar = Tr.sp.sum() / Tr.ke.sum(); out["M3"] = Te.sys.values + sbar * Te.ke.values
    X = np.c_[Tr.sys.values, Tr.ke.values]; b = np.linalg.lstsq(X, Tr.act.values, rcond=None)[0]; out["M4"] = b[0] * Te.sys.values + b[1] * Te.ke.values
    return out

def score(act, P, idx):
    r = {}
    for m in MODELS:
        e = act - P[m]; r[m] = {"rmse": float(np.sqrt((e ** 2).mean())), "mae": float(np.abs(e).mean()), "bias": float(e.mean())}
    return r

for k, D in SR.items():
    o = {"weeks": len(D)}
    # ---- Part A in-sample
    P = preds(D, D); o["in"] = score(D.act.values, P, D.index)
    sst = ((D.act - D.act.mean()) ** 2).sum()
    for m in MODELS: o["in"][m]["r2"] = float(1 - ((D.act.values - P[m]) ** 2).sum() / sst)
    # ---- Part A out-of-sample, expanding window, parameters re-estimated each week from data before the week
    n0 = int(D.index.searchsorted(pd.Timestamp("2015-01-01"))); Q = {m: [] for m in MODELS}
    for i in range(n0, len(D)):
        p = preds(D.iloc[:i], D.iloc[i:i + 1])
        for m in MODELS: Q[m].append(float(p[m][0]))
    Q = {m: np.array(v) for m, v in Q.items()}; T = D.iloc[n0:]; o["oos_weeks"] = len(T); o["oos_start"] = str(T.index[0].date())
    o["oos"] = score(T.act.values, Q, T.index)
    e2 = {m: (T.act.values - Q[m]) ** 2 for m in MODELS}
    o["dm"] = {}
    for a, b in (("M0", "M1"), ("M2", "M0"), ("M2", "M1"), ("M3", "M1"), ("M3", "M2"), ("M4", "M1"), ("M4", "M3")): o["dm"][a + "_vs_" + b] = dm(e2[a] - e2[b])
    o["oos_sub"] = {}
    for a, b in (("2015", "2019"), ("2020", "2023"), ("2024", "2026")):
        msk = (T.index >= a) & (T.index <= b + "-12-31"); o["oos_sub"][a] = {m: float(np.sqrt(e2[m][msk].mean())) for m in MODELS}; o["oos_sub"][a]["weeks"] = int(msk.sum())
    # changes: consecutive weeks only
    gap7 = (T.index[1:] - T.index[:-1]).days == 7; da = np.diff(T.act.values)[gap7]; o["oos_change"] = {m: float(np.sqrt(((da - np.diff(Q[m])[gap7]) ** 2).mean())) for m in MODELS}; o["oos_change"]["n"] = int(gap7.sum())
    o["oos_change"]["sd_change_act"] = float(np.sqrt((da ** 2).mean()))
    # parameters on the full sample
    X = np.c_[np.ones(len(D)), D.idx.values]; b1 = np.linalg.lstsq(X, D.act.values, rcond=None)[0]; o["M1_params"] = b1.tolist()
    o["M3_sbar"] = float(D.sp.sum() / D.ke.sum())
    X = np.c_[D.sys.values, D.ke.values]; o["M4_params"] = np.linalg.lstsq(X, D.act.values, rcond=None)[0].tolist()
    print(k, "in-sample", json.dumps(o["in"], default=float)); print(k, "OOS", o["oos_start"], o["oos_weeks"], json.dumps(o["oos"], default=float)); print(k, "DM", {a: np.round(b, 3).tolist() for a, b in o["dm"].items()}); print(k, "sub", json.dumps(o["oos_sub"])); print(k, "change", json.dumps(o["oos_change"]))
    O["A_" + k] = o

# ---------------- Part B and C
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
from ucfit import pair
def fit(y, kind, tv=None):
    if kind == "const": m = UC(y, level="fixed intercept", autoregressive=1)
    elif kind == "trend": m = UC(y, level="fixed intercept", autoregressive=1, exog=tv)
    else: m = UC(y, level="rwalk", autoregressive=1, irregular=False)
    return m.fit(disp=False, maxiter=1000)
BADB = [0]
def fit_safe(y, kind):
    m = UC(y, level="fixed intercept", autoregressive=1) if kind == "const" else UC(y, level="rwalk", autoregressive=1, irregular=False)
    r = m.fit(disp=False, maxiter=1000)
    if not r.mle_retvals.get("converged", True):
        for meth in ("lbfgs", "powell", "nm"):
            r2 = m.fit(disp=False, maxiter=5000, method=meth, start_params=r.params)
            if r2.llf >= r.llf: r = r2
            if r2.mle_retvals.get("converged", True): break
    if not r.mle_retvals.get("converged", True): BADB[0] += 1
    return r
def info(r): k = len(r.params); return {"llf": float(r.llf), "k": k, "aic": float(2 * k - 2 * r.llf), "bic": float(k * np.log(r.nobs_effective if hasattr(r, "nobs_effective") else r.nobs) - 2 * r.llf)}

for k, D in SR.items():
    g = pd.date_range(D.index.min(), D.index.max(), freq="W-FRI"); y = D.sp.reindex(g); N = len(g); mask = y.isna().values
    tv = pd.Series(np.arange(N) / 52.0, index=g, name="t"); o = {"grid": N, "missing": int(mask.sum())}
    r0 = fit(y, "const"); r1 = fit(y, "trend", tv); r2 = fit(y, "ll")
    for nm, r in (("const", r0), ("trend", r1), ("ll", r2)): o[nm] = info(r) | {"params": {a: float(b) for a, b in zip(r.param_names, r.params)}, "bse": {a: float(b) for a, b in zip(r.param_names, r.bse)}, "converged": bool(r.mle_retvals.get("converged", True))}
    o["LR_obs"] = float(2 * (r2.llf - r0.llf)); o["LR_trend_obs"] = float(2 * (r1.llf - r0.llf))
    # parametric bootstrap of the LR (null: constant mean with AR(1))
    phi = r0.params["ar.L1"]; s2 = r0.params["sigma2.ar"]; mu = float(r0.smoothed_state[0, -1]); rng = np.random.default_rng(11); lrs = []; BADB[0] = 0
    for _ in range(499):
        e = rng.normal(0, np.sqrt(s2), N + 200); u = np.zeros(N + 200)
        for t in range(1, N + 200): u[t] = phi * u[t - 1] + e[t]
        ys = pd.Series(mu + u[200:], index=g); ys[mask] = np.nan
        _a, _b, lr_, bd_ = pair(ys, 1); lrs.append(lr_); BADB[0] += bd_
    lrs = np.array(lrs); o["LR_boot_p"] = float((1 + (lrs >= o["LR_obs"]).sum()) / (1 + len(lrs))); o["LR_boot_q95"] = float(np.percentile(lrs, 95)); o["LR_boot_n"] = int(len(lrs)); o["LR_boot_max"] = float(lrs.max()); o["LR_boot_notconv"] = int(BADB[0])
    # smoothed level
    lev = pd.Series(r2.smoothed_state[0], index=g); o["lev_2010_14"] = float(lev.loc["2010":"2014"].mean()); o["lev_2024_26"] = float(lev.loc["2024":"2026"].mean()); o["lev_min"] = float(lev.min()); o["lev_max"] = float(lev.max())
    o["lev_min_date"] = str(lev.idxmin().date()); o["lev_max_date"] = str(lev.idxmax().date())
    o["raw_2010_14"] = float(D.sp.loc["2010":"2014"].mean()); o["raw_2024_26"] = float(D.sp.loc["2024":"2026"].mean())
    mod2 = r2.model; mod2.update(r2.params); sim = mod2.simulation_smoother(); dd = []; first = (g >= "2010-01-01") & (g <= "2014-12-31"); last = (g >= "2024-01-01")
    for j in range(1000): sim.simulate(random_state=100 + j); p = sim.simulated_state[0]; dd.append(p[last].mean() - p[first].mean())
    dd = np.array(dd); o["lev_change"] = float(lev[last].mean() - lev[first].mean()); o["lev_change_ci"] = np.percentile(dd, [2.5, 97.5]).tolist(); o["lev_change_se_sim"] = float(dd.std())
    o["sigma_eta_week"] = float(np.sqrt(r2.params["sigma2.level"])); o["sigma_eta_year"] = float(np.sqrt(r2.params["sigma2.level"] * 52))
    o["trend_per_year"] = float(r1.params["beta.t"]) if "beta.t" in r1.param_names else None
    pd.Series(lev).to_pickle(f"bench_level_{k}.pkl")
    print(k, "B:", json.dumps({a: o[a] for a in ("grid", "missing", "const", "trend", "ll", "LR_obs", "LR_trend_obs", "LR_boot_p", "LR_boot_q95", "lev_2010_14", "lev_2024_26", "raw_2010_14", "raw_2024_26", "lev_change", "lev_change_ci", "sigma_eta_week", "sigma_eta_year", "trend_per_year", "lev_min", "lev_min_date", "lev_max", "lev_max_date")}, default=float))
    # ---- Part C: forecasts of the bank-specific part
    s0 = int(g.searchsorted(pd.Timestamp("2015-01-01"))) - 1; yv = y.values; H = 13; F = {m: {1: [], H: []} for m in ("F0", "F1", "F2", "F3", "F4")}; TG = {1: [], H: []}; ORI = []
    refit_every = 52; params = {}
    for s in range(s0, N - H):
        if (s - s0) % refit_every == 0:
            ysub = y.iloc[:s + 1]; params["F3"] = fit(ysub, "const").params; params["F4"] = fit(ysub, "ll").params
        tg1 = yv[s + 1]; tgH = np.nanmean(yv[s + 1:s + 1 + H]) if np.isfinite(yv[s + 1:s + 1 + H]).sum() >= int(np.ceil(.6 * H)) else np.nan
        if not np.isfinite(tg1) and not np.isfinite(tgH): continue
        f0 = np.nanmean(yv[:s + 1]); f1 = np.nanmean(yv[max(0, s - 103):s + 1]); f2 = np.nanmean(yv[max(0, s - 12):s + 1]); ys_ = y.iloc[:s + 1]; fc = {}
        for nm, kind in (("F3", "const"), ("F4", "ll")):
            m = UC(ys_, level="fixed intercept", autoregressive=1) if kind == "const" else UC(ys_, level="rwalk", autoregressive=1, irregular=False)
            rr = m.smooth(params[nm]); fc[nm] = np.asarray(rr.forecast(H))
        for h, tg in ((1, tg1), (H, tgH)):
            TG[h].append(tg)
            F["F0"][h].append(f0); F["F1"][h].append(f1); F["F2"][h].append(f2)
            for nm in ("F3", "F4"): F[nm][h].append(float(fc[nm][0]) if h == 1 else float(fc[nm][:H].mean()))
        ORI.append(g[s])
    res = {}
    for h in (1, H):
        tg = np.array(TG[h]); ok = np.isfinite(tg); rr = {"n": int(ok.sum())}
        e2 = {m: (tg[ok] - np.array(F[m][h])[ok]) ** 2 for m in F}
        rr["rmse"] = {m: float(np.sqrt(e2[m].mean())) for m in e2}
        rr["dm_vs_F0"] = {m: dm(e2[m] - e2["F0"]) for m in ("F1", "F2", "F3", "F4")}; rr["dm_vs_F1"] = {m: dm(e2[m] - e2["F1"]) for m in ("F2", "F3", "F4")}; rr["dm_F4_vs_F3"] = dm(e2["F4"] - e2["F3"])
        res["h%d" % h] = rr
    o["C"] = res; o["C_origin_start"] = str(ORI[0].date()); o["C_origin_end"] = str(ORI[-1].date())
    print(k, "C:", json.dumps(res, default=float))
    O["B_" + k] = o
json.dump(O, open("final_bench.json", "w"), indent=1, default=float)
