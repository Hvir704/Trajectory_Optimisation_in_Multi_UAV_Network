"""Analytical access/backhaul split rule (frozen for TWC held-out test 6).

Inputs a designer has: the field (positions, priorities, rates), the airframe and inventory, the band W_t, the
backhaul link budget (gb, env), and the collection-age optimum at beta = 0.9 from the TVT procedure: K0 and
J0 = J_collect(0.9, K0). Rule:
  h(beta)    = min(Lambda / (K0 C1(beta)), 0.95)                          hover fraction per UAV
  f(beta)    = max(1 - h - t_c K0 (Pf + (Ph - Pf) h) / U, 0.02)           productive fraction (TVT Cor. cor:pbar)
  t_c        = 2 x mean depot distance of the k-means territory centroids at K0, / v
  J_c(beta)  = J0 f(0.9) / f(beta)
  R(beta)    = surrogate_delivery.relay_term(p, F, K0, C1(beta), 1, J_c(beta), (1 - beta) W_t, gb, env)
  beta_A     = argmin over the beta grid of J_c(beta) + R(beta)
Then K = the collection-age optimum at beta_A (the TVT procedure at the chosen split).
Developed on seen data (tests 3-5; dev_anchor_rule.py, JC_MODEL=energy)."""
import math
import numpy as np
import theory_v35 as v35
from surrogate_delivery import relay_term

GA = 1e9


def c1_of(Wt, beta):
    Wa = beta * Wt
    return Wa * math.log2(1 + GA / Wa)


def beta_analytic(p, F, Wt, gb, env, K0, J0, betas):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    parts = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
    h = lambda b: min(Lam / (K0 * c1_of(Wt, b)), 0.95)
    f = lambda b: max(1 - h(b) - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
    tot = {}
    for b in betas:
        Jc = J0 * f(0.9) / f(b)
        tot[b] = Jc + relay_term(p, F, K0, c1_of(Wt, b), 1.0, Jc, (1 - b) * Wt, gb, env)
    return min(tot, key=tot.get), tot
