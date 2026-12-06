"""Scan for concavity of the capped delay D(c) (paper, Lemma on the landing cap), using the identity's two terms
directly: is int_0^{s*} g_cc ds < g_c(s*)^2/(1+g_s(s*))?  Random (load ratio rho = a/c, chunk-to-sortie ratio
b/(c T), noise) over the ranges met in the tests. E[Q(s)] from delay_rbm.mean_rbm on a fine grid; derivatives by
central differences. Usage: python twc/scan_cap_convexity.py N"""
import math, sys
import numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delay_rbm import mean_rbm
rng = np.random.default_rng(7); N = int(sys.argv[1]); worst = []; neg = 0


def D(c, a, b, T, ns=2000):
    s = (np.arange(ns) + 0.5) * T / ns
    return float(np.mean(np.minimum((mean_rbm(a - c, a * b, s) + b) / c, T - s)))


for i in range(N):
    T = 10 ** rng.uniform(2.5, 3.7); c = 1e5; rho = 10 ** rng.uniform(-1, 1); a = rho * c
    b = 10 ** rng.uniform(-4, -0.3) * c * T
    h = 0.02 * c
    d2 = (D(c + h, a, b, T) - 2 * D(c, a, b, T) + D(c - h, a, b, T)) / h ** 2
    scale = abs(D(c + h, a, b, T) - D(c - h, a, b, T)) / (2 * h) / c        # |D'|/c, to judge the size of d2
    worst.append((d2 / max(scale, 1e-30), rho, b / (c * T), T)); neg += d2 < -1e-6 * scale
worst.sort()
for thr in (1e-6, 0.05, 0.3):
    nn = [w for w in worst if w[0] < -thr]
    print(f"D''/(|D'|/c) < -{thr}: {len(nn)} cases; with rho < 1: {sum(w[1] < 1 for w in nn)}; b/(cT) range {min([w[2] for w in nn], default=0):.3f}-{max([w[2] for w in nn], default=0):.3f}")
negs = [w for w in worst if w[0] < -1e-6]
if negs: print(f"concave cases: b/(cT) from {min(w[2] for w in negs):.3f} to {max(w[2] for w in negs):.3f}, rho {min(w[1] for w in negs):.2f}-{max(w[1] for w in negs):.2f}; convex cases with b/(cT) >= that minimum: {sum(1 for w in worst if w[0] >= -1e-6 and w[2] >= min(x[2] for x in negs))}")
print(f"{N} random (rho, b/(cT), T): D'' < 0 (beyond numerical noise) in {neg}")
for w in worst[:5]: print(f"   most negative D''/(|D'|/c) {w[0]:+.3e} at rho {w[1]:.2f}, b/(cT) {w[2]:.2e}, T {w[3]:.0f}")
