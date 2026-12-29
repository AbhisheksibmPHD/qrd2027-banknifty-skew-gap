# Joint state-space model of the bank-specific part measured in two sources.
# y_k,t = mu_k,t + u_k,t ; u_k,t AR(p) with innovations correlated across sources ; (mu_1, mu_2) random walks with innovation covariance L L'.
# kind: "const" L = 0 ; "free" l11,l21,l22 ; "common" l22 = 0 (one random walk drives both levels) ; "equal" l22 = 0 and l21 = l11 (levels move one for one).
import numpy as np, warnings
from scipy.optimize import minimize
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.tools import constrain_stationary_univariate as cs, unconstrain_stationary_univariate as us
warnings.simplefilter("ignore")
class Biv(MLEModel):
    def __init__(self, y, kind="free", p=1):
        self.kind, self.p = kind, p; m = 2 + 2 * p
        super().__init__(np.asarray(y, float), k_states=m, k_posdef=4)
        Z = np.zeros((2, m)); Z[0, 0] = Z[1, 1] = 1; Z[0, 2] = 1; Z[1, 2 + p] = 1; self["design"] = Z
        T = np.zeros((m, m)); T[0, 0] = T[1, 1] = 1
        for q in range(2):
            o = 2 + q * p
            for i in range(1, p): T[o + i, o + i - 1] = 1
        self["transition"] = T; R = np.zeros((m, 4)); R[0, 0] = R[1, 1] = 1; R[2, 2] = 1; R[2 + p, 3] = 1; self["selection"] = R
        self.nl = {"const": 0, "free": 3, "common": 2, "equal": 1}[kind]
    @property
    def param_names(self): return ["l%d" % i for i in range(self.nl)] + ["phi1.%d" % i for i in range(self.p)] + ["phi2.%d" % i for i in range(self.p)] + ["s1", "s2", "rho"]
    @property
    def start_params(self):
        sd = np.nanstd(self.endog, axis=0); l = {"const": [], "free": [.07, .07, .07], "common": [.07, .12], "equal": [.1]}[self.kind]
        return np.array(l + ([.5] + [0.05] * (self.p - 1)) * 2 + [sd[0] * .8, sd[1] * .8, .2])
    def transform_params(self, u):
        c = np.array(u, float); n = self.nl; p = self.p; c[n:n + p] = cs(c[n:n + p]); c[n + p:n + 2 * p] = cs(c[n + p:n + 2 * p]); c[-3:-1] = np.exp(c[-3:-1]); c[-1] = np.tanh(c[-1]); return c
    def untransform_params(self, c):
        u = np.array(c, float); n = self.nl; p = self.p; u[n:n + p] = us(u[n:n + p]); u[n + p:n + 2 * p] = us(u[n + p:n + 2 * p]); u[-3:-1] = np.log(u[-3:-1]); u[-1] = np.arctanh(u[-1]); return u
    def update(self, params, **kw):
        c = super().update(params, **kw); n = self.nl; p = self.p; dt = c.dtype
        Lm = np.zeros((2, 2), dt)
        if self.kind == "free": Lm[0, 0], Lm[1, 0], Lm[1, 1] = c[0], c[1], c[2]
        elif self.kind == "common": Lm[0, 0], Lm[1, 0] = c[0], c[1]
        elif self.kind == "equal": Lm[0, 0] = Lm[1, 0] = c[0]
        Q = np.zeros((4, 4), dt); Q[:2, :2] = Lm @ Lm.T; s1, s2, r = c[-3:]; Q[2, 2] = s1 ** 2; Q[3, 3] = s2 ** 2; Q[2, 3] = Q[3, 2] = r * s1 * s2
        for q in range(2): self["transition", 2 + q * p, 2 + q * p:2 + (q + 1) * p] = c[n + q * p:n + (q + 1) * p]
        self["state_cov"] = Q
        m = self.k_states; I = Initialization(m); I.set((0, 2), "diffuse"); I.set((2, m), "stationary"); self.ssm.initialization = I
def fit(y, kind, p=1, starts=(), full=False):
    m = Biv(y, kind, p); S = [m.start_params] + [np.asarray(s, float) for s in starts]; best = None
    for s in S:
        try: r = m.fit(start_params=s, disp=False, maxiter=2000, method="lbfgs", cov_type="none" if not full else None)
        except Exception: continue
        if best is None or r.llf > best.llf: best = r
    return best
