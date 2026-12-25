"""Python side of dyn/network.c: several ground stations that reuse one band. Net(layout...) holds the geometry; run(design, rep) -> per-station results.
A design is (use, u, K): use G x S array (0 unused, 1 access, 2 backhaul), u energy shares (sum 1), K UAVs per station."""
import ctypes, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); sys.path[:0] = [HERE, TWC, os.path.dirname(TWC)]
from theory_v3 import field, tour_order, tour_len
import theory_v35 as v35, heldout19_channels as t19
L = ctypes.CDLL(os.path.join(HERE, "libnetwork.so")); D = np.ctypeslib.ndpointer(np.float64, flags="C"); I = np.ctypeslib.ndpointer(np.int32, flags="C"); ci = ctypes.c_int
L.network.argtypes = [ci, ci, ci, ci, D, D, D, I, I, I, D, D, D, I, D, ci, D, D, D]
OUT = "J Jc tour hover commute P PL active Ca Rb landings K unserved".split(); REP = 8


def stations(X, G):
    """station positions: k-means centres of the sensors (20 starts, fixed seed), as in check_multicell_headroom.cells"""
    rng = np.random.default_rng(0); best = None
    for _ in range(20):
        c = X[rng.choice(len(X), G, replace=False)]
        for _ in range(100): a = np.argmin(((X[:, None] - c[None]) ** 2).sum(2), 1); c = np.array([X[a == g].mean(0) if (a == g).any() else c[g] for g in range(G)])
        s = ((X - c[a]) ** 2).sum()
        if best is None or s < best[0]: best = (s, a, c)
    return best[1], best[2]


class Net:
    def __init__(s, lay, M, E, seed, G, W, ga, gb, S=12, dt=2.0, hu=100.0, gx=0.01):
        s.key = (lay, M, E, seed, G, W, ga, gb, S); s.p, F = field(lay, M, E, t19.side(lay), seed); s.X = np.ascontiguousarray(F.pos, float); s.w = np.asarray(F.wi_base, float).copy(); s.G, s.S, s.W, s.ga, s.gb, s.dt, s.hu, s.gx = G, S, W, ga, gb, dt, hu, gx
        s.a, s.c = stations(s.X, G); s.U = (1 - s.p.rho) * s.p.Emax; s.m = np.array([(s.a == g).sum() for g in range(G)]); s.memo = {}; s.runs = 0

    def tours(s, g, K, rep):
        if (g, K) not in s.memo:
            o = np.where(s.a == g)[0]; s.memo[g, K] = [o[np.asarray(q)][np.asarray(tour_order(s.X[o[np.asarray(q)]], s.c[g]))] if len(q) else o[:0] for q in v35.partition(s.X[o], s.c[g], K, "kmeans")]
        return [np.roll(q, -(rep * len(q)) // REP) for q in s.memo[g, K]]

    def kappa(s, g, K):
        """sum over territories of weight x tour length / (2 v): the age at collection of an uninterrupted tour (no hover, no commute)"""
        if ("k", g, K) not in s.memo: s.memo["k", g, K] = sum(s.w[q].sum() * max(tour_len(s.X[q], s.c[g]), 1.0) for q in s.tours(g, K, 0) if len(q)) / (2 * s.p.v)
        return s.memo["k", g, K]

    def run(s, d, rep=0, ns=0, mb=1.0, ma=1.0, hu=None):
        use, u, K = d; use = np.ascontiguousarray(use, np.int32); st = []; start = [0]; t = []
        for g in range(s.G):
            for q in s.tours(g, int(K[g]), rep): st.append(g); t += list(q); start.append(len(t))
        p = s.p; par = np.array([p.v, p.Pf, p.Ph, p.lam_bits, p.B_bits, p.T_horizon, p.T_burnin, s.W, s.ga, s.gb, 8100.0, s.dt, (s.hu if hu is None else hu) ** 2, s.gx, mb, ma]); n = len(st); snap = np.zeros(max(ns, 1) * n * 4); out = np.zeros(s.G * 13); uo = np.zeros(n * 10); s.uo = uo; s.runs += 1
        e = L.network(len(s.w), n, s.G, s.S, s.X[:, 0].copy(), s.X[:, 1].copy(), s.w, np.array(st, np.int32), np.array(start, np.int32), np.array(t, np.int32), s.c[:, 0].copy(), s.c[:, 1].copy(), np.array([s.U * u[g] / K[g] for g in range(s.G)]), use, par, ns, snap, out, uo)
        assert e == 0, e; return out.reshape(s.G, 13), (np.array(st), snap.reshape(-1, n, 4), uo.reshape(n, 10))


P = ctypes.CDLL(os.path.join(HERE, "libplanner.so")); UL = np.ctypeslib.ndpointer(np.uint64, flags="C"); cd = ctypes.c_double; KX = 9; DU = 0.02
_a = [ci, ci, ci, ci, I, D, D, D, D, D, D, ci, D, D]
P.predict.argtypes = _a + [I, D, I, I, D, I, D]; P.predict.restype = cd; P.plan.argtypes = _a + [I, D, I, ci, cd, UL, ci, D]; P.plan.restype = cd; P.hashd.argtypes = [ci, ci, I, D, I]; P.hashd.restype = ctypes.c_ulong


def log_of(n, res):
    """arguments of the planner from one run (result of Net.run with ns > 0)"""
    out, (st, snap, uo) = res; p = n.p; T = uo[:, :3].sum(1); T[T == 0] = 1; h = uo[:, 1] / T; c = np.maximum(uo[:, 2] - uo[:, 8], 0) / T; f = np.maximum(1 - h - c, 1e-3); R = np.maximum(uo[:, 3] - uo[:, 4], 0)
    lg = np.c_[f, h, c, uo[:, 4], R, np.minimum(uo[:, 6], R), uo[:, 5], T / np.maximum(uo[:, 9], 1)]; Wk = np.array([n.w[q].sum() for g in range(n.G) for q in n.tours(g, int(out[g, 11]), 0)])
    if not hasattr(n, "kap"): n.kap = np.array([[0.0] + [n.kappa(g, K) if K <= n.m[g] else 0.0 for K in range(1, KX)] for g in range(n.G)]); n.rm = np.array([np.hypot(*(n.X[n.a == g] - n.c[g]).T).max() for g in range(n.G)])
    par = np.array([n.ga, n.gb, n.W, 8100.0, n.hu ** 2, n.gx, p.Pf, p.Ph, p.v, p.B_bits, n.U, *(out[:, 12] == 0)]); c_ = lambda a, t=float: np.ascontiguousarray(a, t).reshape(-1).copy()
    return [n.G, n.S, len(st), snap.shape[0], c_(st, np.int32), c_(snap), c_(n.c[:, 0]), c_(n.c[:, 1]), c_(lg), c_(Wk), c_(n.kap), KX, c_(n.rm), par]


ar = lambda d: (np.ascontiguousarray(d[0], np.int32).reshape(-1).copy(), np.array(d[1], float), np.array(d[2], np.int32))
def predict(n, lg, d0, d): J = np.zeros(n.G); P.predict(*lg, *ar(d0), *ar(d), J); return J
def hashd(n, d): return P.hashd(n.G, n.S, *ar(d))
def plan(n, lg, d0, moves, ban=()): a = ar(d0); info = np.zeros(2); b = np.array(list(ban) + [0], np.uint64); J = P.plan(*lg, *a, moves, DU, b, len(ban), info); return (a[0].reshape(n.G, n.S), a[1], a[2]), J, info


VP = ctypes.c_void_p; P.run_new.argtypes = _a + [I, D, I, D]; P.run_new.restype = VP; P.run_free.argtypes = [VP]; PP = ctypes.POINTER(VP)
P.predict2.argtypes = [ci, ci, PP, ci, ci, I, D, I, cd, D]; P.predict2.restype = cd; P.plan2.argtypes = [ci, ci, PP, ci, ci, I, D, I, I, ci, cd, cd, cd, ci, ci, ctypes.c_ulong, D]; P.plan2.restype = cd


class Logs:
    """all logs of a design session; predict and plan with every one of them"""
    def __init__(s, n, near=4): s.n, s.near, s.h = n, near, []
    def add(s, d, res): s.h.append(P.run_new(*log_of(s.n, res), *ar(d), res[0][:, 0].copy()))
    def arr(s): h = s.h[:64]; return (VP * len(h))(*h), len(h)
    def predict(s, d): J = np.zeros(s.n.G); a, k = s.arr(); P.predict2(s.n.G, s.n.S, a, k, s.near, *ar(d), DU, J); return J
    def plan(s, d, moves, kap, sg=0.025, rst=0, shake=6, seed=1):
        a, k = s.arr(); x = ar(d); info = np.zeros(2); J = P.plan2(s.n.G, s.n.S, a, k, s.near, *x, np.minimum(s.n.m, KX - 1).astype(np.int32), moves, DU, kap, sg, rst, shake, seed, info); return (x[0].reshape(s.n.G, s.n.S), x[1], x[2]), J, info
    def close(s): [P.run_free(h) for h in s.h]; s.h = []
