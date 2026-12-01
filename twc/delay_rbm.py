"""Continuous backhaul delay model (development, seen data): finite-horizon reflected Brownian motion (RBM).
Per territory k: bits arrive at rate a (chunks of b bits, Poisson), leave at rate c. Net input drift mu = a - c,
variance rate sigma^2 = a b. The backlog Q(s) at time s into the sortie (empty at launch) is an RBM started at 0:
  P(Q(s) > z) = 1 - Phi((z - mu s)/(sigma sqrt s)) + exp(2 mu z / sigma^2) Phi((-z - mu s)/(sigma sqrt s)).
A bit collected at time s is delivered at about s + (E[Q(s)] + b)/c, or at landing (T_s) if that is earlier:
  D = (1/T) int_0^T min((E[Q(s)] + b)/c, T - s) ds.
Limits (no fitted constant): sigma -> 0, a > c gives the fluid law (T/2)(1 - 1/rho); T -> infinity, a < c gives
b/c + a b / (2 c (c - a)), the M/D/1 sojourn used before. Continuous across rho = 1 (the piecewise model is not).
relay_term_rbm mirrors surrogate_delivery.relay_term (same territories, rates, n_eff fixed point, T_s, chunk size)
and changes only the delay formula."""
import math
import numpy as np
from scipy.special import log_ndtr
import delivery as dv
import theory_v35 as v35


def mean_rbm(mu, s2, t):
    """E[Q(t)] for an RBM from 0 with drift mu and variance rate s2 (vectorised over t)."""
    t = np.atleast_1d(np.asarray(t, float)); out = np.zeros_like(t)
    if s2 <= 0:
        return np.maximum(mu * t, 0.0)
    for i, ti in enumerate(t):
        if ti <= 0: continue
        sd = math.sqrt(s2 * ti)
        # Q(t) from 0 is stochastically below its stationary law (exponential, mean s2 / (2 |mu|)) when mu < 0
        top = max(mu * ti, 0.0) + 12 * sd if mu >= 0 else min(12 * sd, 40 * s2 / (2 * abs(mu)))
        z = np.linspace(0.0, top, 600)
        surv = 1 - np.exp(log_ndtr((z - mu * ti) / sd)) + np.exp(2 * mu * z / s2 + log_ndtr((-z - mu * ti) / sd))
        out[i] = np.trapezoid(np.clip(surv, 0, 1), z)
    return out


def delay_rbm(a, c, b, T, ns=48):
    s = (np.arange(ns) + 0.5) * T / ns
    q = mean_rbm(a - c, a * b, s)
    return float(np.mean(np.minimum((q + b) / c, T - s)))


def relay_term_rbm(p, F, K, C1, coll_frac, J_served, Wb, gb, env="fs"):
    U = (1 - p.rho) * p.Emax; lam = p.lam_bits; w = F.wi_base; M = len(w)
    H = coll_frac * M * lam / C1
    Pbar = p.Pf + (p.Ph - p.Pf) * min(H / K, 0.95)
    Ts = U / (K * Pbar)
    bbar = max(min(lam * 2 * J_served / max(w.sum(), 1e-9), p.B_bits), 1.0)
    s1 = 10 * math.log10(gb / Wb)
    terr = []
    for o in v35.partition(F.pos, p.home, K, "kmeans"):
        if not len(o): continue
        d = np.linalg.norm(F.pos[o] - p.home, axis=1)
        terr.append((lam * len(o) * coll_frac, float(w[o].sum()), d))
    rates = lambda n: [1.0 / np.mean(1.0 / ((Wb / n) * np.log2(1 + n * dv.snr_b(d, s1, env)))) for _, _, d in terr]
    n = 1.0
    for _ in range(60):
        cc = rates(n); nn = max(1.0, float(sum(min(1.0, a / ci) for (a, _, _), ci in zip(terr, cc))))
        if abs(nn - n) < 1e-3: break
        n = 0.5 * (n + nn)
    cc = rates(n)
    return sum(Wk * delay_rbm(a, ci, bbar, Ts) for (a, Wk, _), ci in zip(terr, cc))
