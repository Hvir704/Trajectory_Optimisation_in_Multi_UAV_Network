"""Split rule v5 (frozen for TWC held-out test 12). Rule v4 (split_rule_v4.py) with one change to the delay model:
each territory's backhaul rate is computed with the number of transmitters it sees while it transmits,
n_k = 1 + sum_{j != k} min(1, rho_j) (delay_rbm3.relay_term_rbm3, ncond=True), instead of the overall time-average
count n = sum_j min(1, rho_j), which counts the territory's own idle time against itself. Below saturation the two
differ; at saturation (all rho_j = 1) they coincide. Developed on seen data: dev_v5_model.txt (model error),
dev_v5_rule_t9/t10/t11.txt (rule)."""
import numpy as np
import theory_v35 as v35
from delay_rbm3 import relay_term_rbm3
from split_rule_v2 import c1_of


def penalty(p, F, K, C1, J_served, Wb, gb, env):
    return relay_term_rbm3(p, F, K, C1, J_served, Wb, gb, env, ncond=True, cv2=0.0)


def beta_v5(p, F, Wt, ga, gb, env, K0, J0, betas):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    parts = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
    h = lambda b: min(Lam / (K0 * c1_of(Wt, b, ga)), 0.95)
    f = lambda b: max(1 - h(b) - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
    tot = {}
    for b in betas:
        Jc = J0 * f(0.9) / f(b)
        tot[b] = Jc + penalty(p, F, K0, c1_of(Wt, b, ga), Jc, (1 - b) * Wt, gb, env)
    return min(tot, key=tot.get)


def rule_v5(p, F, Wt, ga, gb, env, K0, J0, betas, coll_at):
    """coll_at(beta) -> {K: simulated collection age}. Returns (beta_A, K_D)."""
    bA = beta_v5(p, F, Wt, ga, gb, env, K0, J0, betas)
    cu = coll_at(bA); C1 = c1_of(Wt, bA, ga)
    tot = {k: cu[k] + penalty(p, F, k, C1, cu[k], (1 - bA) * Wt, gb, env) for k in sorted(cu)}
    return bA, min(tot, key=tot.get)
