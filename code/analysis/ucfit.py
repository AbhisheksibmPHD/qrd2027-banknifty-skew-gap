# Fits of the constant-level and random-walk-level models with AR(p) errors, with extra starting values when a fit looks poor.
import numpy as np, warnings
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
warnings.simplefilter("ignore")
def _mod(y, kind, ar):
    return UC(y, level="fixed intercept", autoregressive=ar) if kind == "const" else UC(y, level="rwalk", autoregressive=ar, irregular=False)
def _fit(y, kind, ar, sp=None):
    m = _mod(y, kind, ar)
    try: r = m.fit(start_params=sp, disp=False, maxiter=3000)
    except Exception: return None
    if not r.mle_retvals.get("converged", True):
        try:
            r2 = m.fit(start_params=r.params, method="nm", disp=False, maxiter=6000)
            if r2.llf >= r.llf: r = r2
        except Exception: pass
    return r
def pair(y, ar, thresh=2.5):
    """Return (const fit, random-walk-level fit, LR, number of fits that did not converge). LR is >= 0 by construction."""
    a = _fit(y, "const", ar); b = _fit(y, "ll", ar)
    lr = 2 * (b.llf - a.llf) if (a is not None and b is not None) else np.nan
    if not (lr == lr) or lr < 0 or lr > thresh or not a.mle_retvals.get("converged", True) or not b.mle_retvals.get("converged", True):
        ca = [a] if a is not None else []; cb = [b] if b is not None else []
        pa = (a if a is not None else b).params
        s2 = float(a.params["sigma2.ar"]) if a is not None else 1.0; ar_ = [float(a.params[f"ar.L{i}"]) for i in range(1, ar + 1)] if a is not None else [0.3] * ar
        # constant level: start from the random-walk fit with zero level variance, and from a plain AR start
        if b is not None:
            sp = [float(b.params["sigma2.ar"])] + [float(b.params[f"ar.L{i}"]) for i in range(1, ar + 1)]; r = _fit(y, "const", ar, sp); ca += [r] if r is not None else []
        sp = [s2] + [0.1] * ar; r = _fit(y, "const", ar, sp); ca += [r] if r is not None else []
        for f in (1e-4, 1e-3, 1e-2, 1e-1):
            sp = [f * s2, s2] + ar_; r = _fit(y, "ll", ar, sp); cb += [r] if r is not None else []
        a = max(ca, key=lambda r: r.llf); b = max(cb, key=lambda r: r.llf); lr = max(0.0, 2 * (b.llf - a.llf))
    bad = int(not a.mle_retvals.get("converged", True)) + int(not b.mle_retvals.get("converged", True))
    return a, b, float(max(0.0, lr)), bad
