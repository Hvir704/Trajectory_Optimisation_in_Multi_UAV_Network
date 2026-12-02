"""Split rule v3 (frozen for TWC held-out test 10): the split of v2 (split_rule_v2.beta_analytic) and a
delivery-aware fleet size. v2 took K = collection-age optimum at beta_A (separability); test 9 showed that this fails
at weak backhaul (separability +4.6-5.4% at g_b = 1e4). v3 takes
  K_D = argmin over the simulated K grid at beta_A of  J_collect_sim(beta_A, K) + R_model(K, beta_A),
R_model = delay_rbm.relay_term_rbm at that K (same inputs as in the split step). Inputs from simulation: the
collection-age curve at beta = 0.9 (for K0, J0) and at beta_A (as v2). Developed on seen data (tests 7, 9:
dev_kdel_rule.txt)."""
from delay_rbm import relay_term_rbm
import split_rule_v2 as v2

c1_of = v2.c1_of


def rule_v3(p, F, Wt, ga, gb, env, K0, J0, betas, coll_at):
    """coll_at(beta) -> {K: simulated collection age}. Returns (beta_A, K_D)."""
    bA, _ = v2.beta_analytic(p, F, Wt, ga, gb, env, K0, J0, betas)
    cu = coll_at(bA); C1 = c1_of(Wt, bA, ga)
    tot = {k: cu[k] + relay_term_rbm(p, F, k, C1, 1.0, cu[k], (1 - bA) * Wt, gb, env) for k in sorted(cu)}
    return bA, min(tot, key=tot.get)
