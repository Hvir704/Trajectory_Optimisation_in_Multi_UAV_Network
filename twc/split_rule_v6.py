"""Split rule v6 (frozen for TWC held-out tests 14 and 15): joint choice of split and fleet size from the collection age
and the delay model,
    (beta_A, K_A) = argmin over candidate (beta, K) of  J_c(beta, K) + R_hat(beta, K),
with J_c the collection age at (beta, K) (the collection-age procedure run at every candidate split) and R_hat
Algorithm 1's corrected delay model (split_rule_v5.penalty: delay_rbm3 with the transmitter count n_k). Ties: smaller
beta, then smaller K. Unlike v5 it uses neither the anchored model J0 f(0.9)/f(beta) nor separability.
Developed on seen data: dev_v6_rule_t12/t13.txt (split step at the collection-optimal K: v6 there),
dev_v6j_rule_t12/t13.txt (joint search: v6j there; this rule). The split-step-only version failed three verdicts for
the cluster patrol in the dry run on seen seed 216 (dry_run_t12s216_v6split.txt), mostly at g_b = 1e4."""
from split_rule_v2 import c1_of
from split_rule_v5 import penalty


def rule_v6(p, F, Wt, ga, gb, env, betas, coll_at):
    """coll_at(beta) -> {K: collection age}. Returns (beta_A, K_A)."""
    tot = {}
    for b in sorted(betas):
        cu = coll_at(b); C1 = c1_of(Wt, b, ga)
        for k in sorted(cu):
            tot[(b, k)] = cu[k] + penalty(p, F, k, C1, cu[k], (1 - b) * Wt, gb, env)
    return min(sorted(tot), key=tot.get)
