"""Closed-form access/backhaul split rule, version 2 (frozen for TWC held-out test 7).
Changes from split_rule.py (test 6): (1) the backhaul delay is the continuous finite-horizon RBM model
(delay_rbm.relay_term_rbm) instead of the piecewise fluid / M/D/1 model; (2) the sensor link budget g_a is a parameter.
Rule, given K0 and J0 = simulated collection-age optimum and its value at beta = 0.9 (the TVT procedure):
  C1(beta)   = beta W_t log2(1 + g_a / (beta W_t))
  h(beta)    = min(Lambda / (K0 C1(beta)), 0.95)
  f(beta)    = max(1 - h - t_c K0 (Pf + (Ph - Pf) h) / U, 0.02),  t_c = 2 x mean depot distance of the k-means
               territory centroids at K0, / v
  J_c(beta)  = J0 f(0.9) / f(beta)
  R(beta)    = relay_term_rbm(p, F, K0, C1(beta), 1, J_c(beta), (1 - beta) W_t, g_b, env)
  beta_A     = argmin over the grid of J_c(beta) + R(beta); K = collection-age optimum at beta_A.
Developed on seen data: tests 3-6 (dev_rbm_rule.txt) and probe 9 (analyse_probe9.txt)."""
import math
import numpy as np
import theory_v35 as v35
from delay_rbm import relay_term_rbm


def c1_of(Wt, beta, ga):
    Wa = beta * Wt
    return Wa * math.log2(1 + ga / Wa)


def beta_analytic(p, F, Wt, ga, gb, env, K0, J0, betas):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    parts = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
    h = lambda b: min(Lam / (K0 * c1_of(Wt, b, ga)), 0.95)
    f = lambda b: max(1 - h(b) - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
    tot = {}
    for b in betas:
        Jc = J0 * f(0.9) / f(b)
        tot[b] = Jc + relay_term_rbm(p, F, K0, c1_of(Wt, b, ga), 1.0, Jc, (1 - b) * Wt, gb, env)
    return min(tot, key=tot.get), tot
