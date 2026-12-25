"""Two additions to the competitors and to our own method (26 Dec 2026).
statistical phase: per-station Bayesian optimisation as in bo_stations.bo, but started from runs that already exist. Our two-phase method = log-priced design for the first n1 runs, then this phase on all of them.
model "sk": the Gaussian processes of bo_stations. model "bt": the PUBLISHED package BoTorch: one SingleTaskGP per station (package defaults, refitted at every run), ModelListGP, composite objective -sum_g exp(y_g), qLogExpectedImprovement with 128 Sobol draws:
Astudillo & Frazier's composite Bayesian optimisation as the package implements it. The candidate moves (1500 random changes of the five best designs, then local ascent) are those of bo_stations for both."""
import os, sys, time, warnings; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from check_log_design import valid, mutate, ours2
from bo_stations import GP, feats
warnings.filterwarnings("ignore")


def record(n):
    """every run at tour start 0 is kept in n.D, n.Y"""
    n.D, n.Y, n.H, base = [], [], set(), type(n).run
    def run(d, rep=0, **kw):
        r = base(n, d, rep, **kw); h = nw.hashd(n, d)
        if rep == 0 and h not in n.H: n.H.add(h); n.D.append((np.array(d[0]).copy(), np.array(d[1]).copy(), np.array(d[2]).copy())); n.Y.append(r[0][:, 0].copy())
        return r
    n.run = run; return n


class BT:
    def __init__(s, G): import torch; torch.set_num_threads(1); s.G = G
    def fit(s, F, L):
        import torch; from botorch.models import SingleTaskGP, ModelListGP; from botorch.models.transforms import Standardize; from gpytorch.mlls import SumMarginalLogLikelihood; from botorch.fit import fit_gpytorch_mll; from botorch.acquisition.logei import qLogExpectedImprovement; from botorch.acquisition.objective import GenericMCObjective; from botorch.sampling import SobolQMCNormalSampler
        t = lambda a: torch.tensor(a, dtype=torch.double); s.lo, s.hi = F.min(0), F.max(0); s.d = F.shape[2]; X = s.x(F)
        m = ModelListGP(*[SingleTaskGP(X, t(L[:, g:g + 1]), outcome_transform=Standardize(1), covar_module=s.kern(g)) for g in range(s.G)]); fit_gpytorch_mll(SumMarginalLogLikelihood(m.likelihood, m))
        s.a = qLogExpectedImprovement(m, best_f=t(-np.exp(L).sum(1).min()), sampler=SobolQMCNormalSampler(torch.Size([128]), seed=0), objective=GenericMCObjective(lambda y, X=None: -y.exp().sum(-1)))
    def kern(s, g):
        from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior as k; return k(ard_num_dims=s.d, active_dims=tuple(range(g * s.d, (g + 1) * s.d)))
    def x(s, F): import torch; w = np.where(s.hi > s.lo, s.hi - s.lo, 1.); return torch.tensor(((F - s.lo) / w).reshape(len(F), -1), dtype=torch.double)
    def ei(s, F): import torch; torch.set_grad_enabled(False); r = np.concatenate([s.a(q.unsqueeze(1)).numpy() for q in s.x(F).split(500)]); torch.set_grad_enabled(True); return r


def warm(n, buds, model="sk", seed=0):
    """continue from n.D, n.Y (see record) up to max(buds) runs"""
    rng = np.random.default_rng(3000 + seed); G = n.G; D, Y = n.D, n.Y; res = {}; t0 = time.time(); Z = rng.standard_normal((128, G)); top = np.log(Y[0]) + 1.5; M = [GP() for _ in range(G)] if model == "sk" else BT(G)
    def near(d, a, b):
        while True:
            q = mutate(rng, d, int(rng.integers(a, b + 1)))
            if valid(n, q): return q
    while len(D) < max(buds):
        F = feats(D, G); L = np.minimum(np.log(np.array(Y)), top); best = min(y.sum() for y in Y)
        if model == "sk":
            [M[g].fit(F[:, g], L[:, g]) for g in range(G)]
            def ei(Q): f = feats(Q, G); p = [M[g](f[:, g]) for g in range(G)]; return np.maximum(best - sum(np.exp(p[g][0][:, None] + p[g][1][:, None] * Z[None, :, g]) for g in range(G)), 0).mean(1)
        else: M.fit(F, L); ei = lambda Q: M.ei(feats(Q, G))
        o = np.argsort([y.sum() for y in Y])[:5]; Q = [near(D[o[int(rng.integers(len(o)))]], 1, 8) for _ in range(1500)]; e = ei(Q); P = [(e[i], Q[i]) for i in np.argsort(-e)[:5]]
        for _ in range(3):
            R = [near(q, 1, 2) for _, q in P for _ in range(120)]; e = ei(R); P = [max([P[k]] + [(e[k * 120 + i], R[k * 120 + i]) for i in range(120)], key=lambda t: t[0]) for k in range(len(P))]
        P.sort(key=lambda t: -t[0]); q = next((q for _, q in P if nw.hashd(n, q) not in n.H), None)
        while q is None or nw.hashd(n, q) in n.H: q = near(D[o[0]], 1, 3)
        n.run(q, 0)
        if len(D) in buds: i = int(np.argmin([y.sum() for y in Y])); res[len(D)] = (D[i], Y[i].sum(), time.time() - t0)
    return res


ONE = dict(near=1, ns=24, rst=2)
def two_phase(make, d0, buds, n1=40, model="sk", seed=0):
    """ours for n1 runs, then the statistical phase; make() returns a fresh Net"""
    n = record(make()); t = time.time(); o, _ = ours2(n, d0, n1, **ONE); t = time.time() - t; r = {}
    if len(n.D) < max(buds): r = {b: (d, J, s + t) for b, (d, J, s) in warm(n, buds, model, seed).items()}
    return r


def bt(make, d0, buds, seed=0):
    """BoTorch from the start design and five random designs, as bo_stations.bo"""
    n = record(make()); n.run(d0, 0); rng = np.random.default_rng(1000 + seed)
    while len(n.D) < 6:
        q = mutate(rng, d0, int(rng.integers(3, 11)))
        if valid(n, q): n.run(q, 0)
    return warm(n, buds, "bt", seed)
