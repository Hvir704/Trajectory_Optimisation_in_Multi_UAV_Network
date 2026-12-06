"""Numerical check of the capped-delay curvature identity (paper, Lemma on the landing cap):
  D(c) = (1/T) int_0^T min{g(s,c), T-s} ds,  g(s,c) = (E[Q(s)] + b)/c,  Q an RBM from 0 with drift a-c, variance a*b;
  D''(c) = (1/T) [ int_0^{s*} g_cc ds - g_c(s*,c)^2 / (1 + g_s(s*,c)) ],  where g(s*,c) = T - s*.
D'' by central differences of D; the right side by differences of g and a root for s*. E[Q(s)] by adaptive quadrature
of the RBM survival function. Also reports the sign of D'' (the landing cap can make it negative).
Usage: python twc/check_cap_identity.py"""
import math
import numpy as np
from scipy import integrate, optimize
from scipy.special import log_ndtr


def EQ(mu, s2, t):
    if t <= 0: return 0.0
    sd = math.sqrt(s2 * t)
    f = lambda z: min(max(1 - math.exp(log_ndtr((z - mu * t) / sd)) + math.exp(2 * mu * z / s2 + log_ndtr((-z - mu * t) / sd)), 0.0), 1.0)
    top = max(mu * t, 0.0) + 14 * sd
    return integrate.quad(f, 0, top, limit=200, epsabs=1e-10, epsrel=1e-10)[0]


def g(s, c, a, b): return (EQ(a - c, a * b, s) + b) / c


def D(c, a, b, T):
    ss = optimize.brentq(lambda s: g(s, c, a, b) - (T - s), 1e-9, T * (1 - 1e-12)) if g(1e-9, c, a, b) < T else 0.0
    return (integrate.quad(lambda s: g(s, c, a, b), 0, ss, limit=200, epsrel=1e-10)[0] + (T - ss) ** 2 / 2) / T, ss


print("a (b/s), b (bits), T (s), c (b/s): D'' by differences | identity | relative gap | sign")
for a, b, T, c in [(1.45e5, 2e6, 1800, 1.2e5), (1.45e5, 2e6, 1800, 1.6e5), (1.45e5, 2e6, 1800, 2.5e5), (5e4, 5e5, 3000, 4e4),
                   (5e4, 5e5, 3000, 6e4), (5e4, 5e5, 3000, 1e5), (2e5, 8e6, 1200, 3e5), (2e5, 8e6, 1200, 1.5e5)]:
    h = 0.01 * c
    Dm, Dc, Dp = D(c - h, a, b, T)[0], D(c, a, b, T)[0], D(c + h, a, b, T)[0]; d2 = (Dp - 2 * Dc + Dm) / h ** 2
    ss = D(c, a, b, T)[1]
    gcc = lambda s: (g(s, c + h, a, b) - 2 * g(s, c, a, b) + g(s, c - h, a, b)) / h ** 2
    gc = (g(ss, c + h, a, b) - g(ss, c - h, a, b)) / (2 * h); hs = 1e-3 * max(ss, 1.0)
    gs = (g(ss + hs, c, a, b) - g(ss - hs, c, a, b)) / (2 * hs)
    rhs = (integrate.quad(gcc, 0, ss, limit=200)[0] - gc ** 2 / (1 + gs)) / T
    print(f"{a:.2e} {b:.1e} {T:.0f} {c:.2e}: {d2:+.4e} | {rhs:+.4e} | {abs(d2 - rhs) / max(abs(d2), 1e-30):.2e} | {'convex' if d2 > 0 else 'concave'} here")
