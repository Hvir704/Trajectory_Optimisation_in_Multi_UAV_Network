"""Split rule v4 (frozen for TWC held-out test 11). Same closed form as v2/v3; the backhaul delay is the corrected model
delay_rbm2.relay_term_rbm2(rate="split", dwell=True, tour=True): saturation drift at the time-averaged rate along the
predicted sortie path, chunk transmission at the harmonic rate over the territory's sensors, the upload time b/C1 added
to every delay, and each territory's sortie capped at its one-tour time. Fleet size: argmin over the simulated K grid at
beta_A of simulated collection age + modelled penalty (as v3). Developed on seen data: diag_tour.txt (model error),
dev_v4_rule.txt (rule)."""
import numpy as np
import theory_v35 as v35
from delay_rbm2 import relay_term_rbm2
from split_rule_v2 import c1_of


def penalty(p, F, K, C1, J_served, Wb, gb, env):
    return relay_term_rbm2(p, F, K, C1, 1.0, J_served, Wb, gb, env, "split", True, True)


def beta_v4(p, F, Wt, ga, gb, env, K0, J0, betas):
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


def rule_v4(p, F, Wt, ga, gb, env, K0, J0, betas, coll_at):
    """coll_at(beta) -> {K: simulated collection age}. Returns (beta_A, K_D)."""
    bA = beta_v4(p, F, Wt, ga, gb, env, K0, J0, betas)
    cu = coll_at(bA); C1 = c1_of(Wt, bA, ga)
    tot = {k: cu[k] + penalty(p, F, k, C1, cu[k], (1 - bA) * Wt, gb, env) for k in sorted(cu)}
    return bA, min(tot, key=tot.get)
