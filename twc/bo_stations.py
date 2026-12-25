"""Bayesian optimisation as competitor of the log-priced design (new code, 25 Dec 2026). Same simulator, start design, moves, tour start 0 and run count as ours2.
grey : one Gaussian process per station on ln J_g (composite / grey-box Bayesian optimisation, Astudillo & Frazier); inputs of station g: its access and backhaul slice counts, for every other station the number of slices with
       (access, access), (access, backhaul), (backhaul, access), (backhaul, backhaul), u_g, K_g. Slices are interchangeable, so nothing is lost but the overlaps of three or more stations. Expected improvement of sum_g exp(GP_g), 128 draws.
black: one Gaussian process on ln sum_g J_g over the inputs of all stations together; closed-form expected improvement of the logarithm.
Kernel Matern 5/2 with one length per input, noise, hyperparameters by maximum likelihood (2 restarts) whenever the data have grown by a fifth. First 6 runs: start + 5 random designs 3-10 changes away. Acquisition: 1500 candidates 1-8
changes away from the five best designs, then local ascent of the best 5 over 120 single or double changes each, three rounds. Stations with unserved sensors return their simulated (large) age, clipped at ln J of the start + 1.5."""
import os, sys, time, warnings; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as CK_
from check_log_design import valid, mutate
warnings.filterwarnings("ignore")


def feats(D, G):
    """(designs, stations, inputs)"""
    U = np.array([d[0] for d in D]); a, b = (U == 1).astype(float), (U == 2).astype(float); u = np.array([d[1] for d in D]); K = np.array([d[2] for d in D], float); S = U.shape[2]
    aa, ab, bb = np.einsum("dgs,djs->dgj", a, a) / S, np.einsum("dgs,djs->dgj", a, b) / S, np.einsum("dgs,djs->dgj", b, b) / S; F = []
    for g in range(G):
        o = [j for j in range(G) if j != g]; F.append(np.c_[a[:, g].sum(1) / S, b[:, g].sum(1) / S, aa[:, g][:, o], ab[:, g][:, o], ab[:, :, g][:, o], bb[:, g][:, o], np.log(u[:, g] * G), np.log(K[:, g])])
    return np.stack(F, 1)


class GP:
    def __init__(s): s.n = 0
    def fit(s, X, y):
        s.m, s.s = y.mean(), y.std() + 1e-6; z = (y - s.m) / s.s
        if len(y) >= 1.2 * s.n:
            k = CK_(1., (.05, 50)) * Matern(np.ones(X.shape[1]), (.05, 30), nu=2.5) + WhiteKernel(1e-2, (1e-5, .5)); s.g = GPR(k, n_restarts_optimizer=1, random_state=0).fit(X, z); s.k = s.g.kernel_; s.n = len(y)
        else: s.g = GPR(s.k, optimizer=None).fit(X, z)
    def __call__(s, X): m, d = s.g.predict(X, return_std=True); return m * s.s + s.m, np.sqrt(np.maximum(d ** 2 - s.k.k2.noise_level, 1e-10)) * s.s


def bo(n, d0, buds, kind="grey", seed=0):
    rng = np.random.default_rng(1000 + seed); G = n.G; D = []; Y = []; seen = set(); res = {}; t0 = time.time(); cap = max(buds); Z = rng.standard_normal((128, G))
    def run(d):
        o = n.run(d, 0)[0][:, 0]; D.append(d); Y.append(o); seen.add(nw.hashd(n, d))
        if len(D) in buds: i = int(np.argmin([y.sum() for y in Y])); res[len(D)] = (D[i], Y[i].sum(), time.time() - t0)
    def near(d, a, b):
        while True:
            q = mutate(rng, d, int(rng.integers(a, b + 1)))
            if valid(n, q): return q
    run(d0)
    while len(D) < 6: run(near(d0, 3, 10))
    top = np.log(Y[0]) + 1.5; M = [GP() for _ in range(G if kind == "grey" else 1)]
    while len(D) < cap:
        F = feats(D, G); L = np.minimum(np.log(np.array(Y)), top); best = min(y.sum() for y in Y)
        if kind == "grey": [M[g].fit(F[:, g], L[:, g]) for g in range(G)]
        else: M[0].fit(F.reshape(len(D), -1), np.log(np.exp(L).sum(1)))
        def ei(Q):
            f = feats(Q, G)
            if kind == "grey": p = [M[g](f[:, g]) for g in range(G)]; return np.maximum(best - sum(np.exp(p[g][0][:, None] + p[g][1][:, None] * Z[None, :, g]) for g in range(G)), 0).mean(1)
            m, s = M[0](f.reshape(len(Q), -1)); z = (np.log(best) - m) / s; return s * (z * norm.cdf(z) + norm.pdf(z))
        o = np.argsort([y.sum() for y in Y])[:5]; Q = [near(D[o[int(rng.integers(len(o)))]], 1, 8) for _ in range(1500)]; e = ei(Q); P = [(e[i], Q[i]) for i in np.argsort(-e)[:5]]
        for _ in range(3):
            R = [near(q, 1, 2) for _, q in P for _ in range(120)]; e = ei(R); P = [max([P[k]] + [(e[k * 120 + i], R[k * 120 + i]) for i in range(120)], key=lambda t: t[0]) for k in range(len(P))]
        P.sort(key=lambda t: -t[0]); q = next((q for _, q in P if nw.hashd(n, q) not in seen), None)
        while q is None or nw.hashd(n, q) in seen: q = near(D[o[0]], 1, 3)
        run(q)
    return res
