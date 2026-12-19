"""Numerical check of Proposition 15 (DELIVERY_THEORY 10ae, 20 Dec 2026): for J(x; th) = x'Hx/2 + th g'x + cubic terms,
x = (beta, L), at th = D the one-shot regret is D^2 g'H^-1 g / 2, the fleet-fixed regret is
D^2 (g_L - H_bL g_b / H_bb)^2 / (2 S_L) with S_L = H_LL - H_bL^2 / H_bb, and their difference is D^2 g_b^2 / (2 H_bb),
all up to O(D^3). 300 random positive-definite H, sensitivities g and cubic terms; exact optima numerically.
  python twc/check_prop15.py > twc/check_prop15.txt"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
rng = np.random.default_rng(5); out = {0.1: [], 0.01: []}
for t in range(300):
    A = rng.normal(size=(2, 2)); H = A @ A.T + 0.3 * np.eye(2); g = rng.normal(size=2); c3 = rng.normal(size=4) * 0.3
    J = lambda x, th: 0.5 * x @ H @ x + th * (g @ x) + c3[0] * x[0]**3 / 6 + c3[1] * x[1]**3 / 6 + c3[2] * x[0]**2 * x[1] / 2 + c3[3] * th * x[0] * x[1]
    for D in out:
        xs = minimize(lambda x: J(x, D), np.zeros(2), tol=1e-14, method="BFGS").x; Jmin = J(xs, D)
        R1 = J(np.zeros(2), D) - Jmin
        RF = minimize_scalar(lambda b: J(np.array([b, 0.0]), D), bounds=(-5, 5), method="bounded", options={"xatol": 1e-14}).fun - Jmin
        S = H[1, 1] - H[0, 1]**2 / H[0, 0]
        p1 = 0.5 * D**2 * g @ np.linalg.solve(H, g); pF = 0.5 * D**2 * (g[1] - H[0, 1] * g[0] / H[0, 0])**2 / S
        pd = 0.5 * D**2 * g[0]**2 / H[0, 0]
        out[D].append((abs(R1 - p1) / p1, abs(RF - pF) / max(pF, 1e-12), abs((R1 - RF) - pd) / pd))
print(__doc__.split("\n")[0])
for D, v in out.items():
    e = np.array(v)
    print(f"D = {D}: relative error median / 95th pct: one-shot {np.median(e[:,0]):.4f} / {np.percentile(e[:,0],95):.4f}; "
          f"fleet fixed {np.median(e[:,1]):.4f} / {np.percentile(e[:,1],95):.4f}; difference {np.median(e[:,2]):.4f} / {np.percentile(e[:,2],95):.4f}")
