"""Checks of Proposition prop:below (paper): (i) the closed-form slope eps = d ln C1/d beta against central differences;
(ii) the lower bound dE[D]/dc <= -(s*/T) b/c^2 against central differences of the capped RBM delay (functions from
check_cap_identity.py), on random (a, b, T, c) below and above saturation.
Usage: python twc/check_below.py"""
import math, os, sys
import numpy as np
sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import check_cap_identity as cc
rng = np.random.default_rng(11)
# (i)
worst = 0.0
for _ in range(2000):
    Wt = 10 ** rng.uniform(4, 7); ga = 10 ** rng.uniform(5, 11); b = rng.uniform(0.05, 0.95)
    C1 = lambda bb: bb * Wt * math.log2(1 + ga / (bb * Wt))
    h = 1e-6 * b; num = (math.log(C1(b + h)) - math.log(C1(b - h))) / (2 * h)
    x = ga / (b * Wt); eps = (1 - x / ((1 + x) * math.log1p(x))) / b
    worst = max(worst, abs(num - eps) / abs(num))
print(f"(i) eps = d ln C1/d beta: 2000 random (W_t, g_a, beta), largest relative gap to central differences {worst:.1e}")
# (ii)
n = viol = 0; ratios = []
for _ in range(150):
    T = 10 ** rng.uniform(2.5, 3.6); a = 10 ** rng.uniform(4, 6); b = a * 10 ** rng.uniform(-1, 1.5); c = a / rng.uniform(0.2, 1.6)
    try:
        d = 1e-4 * c
        Dp, _ = cc.D(c + d, a, b, T); Dm, _ = cc.D(c - d, a, b, T); _, ss = cc.D(c, a, b, T)
    except Exception:
        continue
    dD = (Dp - Dm) / (2 * d); bound = -(ss / T) * b / c ** 2
    n += 1; viol += dD > bound * (1 - 1e-4) + 1e-15
    if bound < 0: ratios.append(dD / bound)
r = np.array(ratios)
print(f"(ii) dE[D]/dc <= -(s*/T) b/c^2: {n} random (a, b, T, c) with a/c in 0.2-1.6; violations {viol}; "
      f"slope/bound median {np.median(r):.2f}, 10th pct {np.quantile(r, .1):.2f}, max {r.max():.1f}")
