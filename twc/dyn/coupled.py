"""Python side of the coupled probe simulator (dyn/coupled.c). run(...) -> dict."""
import ctypes, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); sys.path[:0] = [HERE, TWC, os.path.dirname(TWC)]
from theory_v3 import field, tour_order
import theory_v35 as v35, heldout19_channels as t19
L = ctypes.CDLL(os.path.join(HERE, "libcoupled.so")); D = np.ctypeslib.ndpointer(np.float64); I = np.ctypeslib.ndpointer(np.int32)
L.coupled.argtypes = [ctypes.c_int, ctypes.c_int, D, D, D, I, I, ctypes.c_double, ctypes.c_double, D, ctypes.c_int, ctypes.c_double, ctypes.c_double, D]
FIXED, IDLE, PRICE, PRICE_EQ, GENIE, MAXW = range(6); _T = {}


def setting(lay, M, E, seed):
    if (lay, M, E, seed) not in _T: _T[(lay, M, E, seed)] = (*field(lay, M, E, t19.side(lay), seed), {})
    return _T[(lay, M, E, seed)]


def tours(p, F, K, memo):
    if K not in memo:
        s = [0]; t = []
        for o in v35.partition(F.pos, p.home, K, "kmeans"):
            o = np.asarray(o); t += list(o[np.asarray(tour_order(F.pos[o], p.home))]) if len(o) else []; s.append(len(t))
        memo[K] = np.array(s, np.int32), np.array(t, np.int32)
    return memo[K]


def run(lay, M, E, seed, K, W, ga, gb, policy, b=0.5, th=1.0, dt=2.0):
    p, F, memo = setting(lay, M, E, seed); s, t = tours(p, F, K, memo); U = (1 - p.rho) * p.Emax; o = np.zeros(9)
    tc = 2 * float(np.mean([np.hypot(*(F.pos[t[s[k]:s[k + 1]]].mean(0) - p.home)) for k in range(K) if s[k + 1] > s[k]])) / p.v; a = tc * K * p.Pf / U; b1 = a * (p.Ph - p.Pf) / p.Pf
    h = min(M * p.lam_bits / (K * W * np.log2(1 + ga / W)), .9); f = max(1 - h - a - b1 * h, .1)
    par = np.array([p.v, p.Pf, p.Ph, p.lam_bits, p.B_bits, U, p.T_horizon, p.T_burnin, W, ga, gb, 90.0 ** 2, dt, b1, f])
    pos = np.ascontiguousarray(F.pos, float); assert L.coupled(M, K, pos[:, 0].copy(), pos[:, 1].copy(), np.asarray(F.wi_base, float).copy(), s, t, float(p.home[0]), float(p.home[1]), par, policy, b, th, o) == 0
    return dict(zip("J Jc hover access_on backhaul_on both beta_both visits landings".split(), o))
