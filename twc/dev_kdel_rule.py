"""Development (seen data: tests 7 and 9): fleet-size step of the rule. v2 takes K = collection-age optimum at beta_A
(separability). Variant "kdel": K = argmin over the simulated K grid of J_collect_sim(beta_A, K) + R_model(K, beta_A)
(RBM delay at each K). Output dev_kdel_rule.txt."""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout7_delivery as h7, heldout9_delivery as h9, split_rule_v2 as sr
from delay_rbm import relay_term_rbm
from theory_v3 import field
out = []
for name, mod, envkey in (("test9", h9, True), ("test7", h7, True)):
    sim, col = mod.load_runs(); EM = {(l, M): e for l, M, e in mod.CELLS}; fc = {}; R = defaultdict(list)
    keys = sorted(sim) if name == "test9" else sorted(sim)[::4]
    for key in keys:
        cu = sim[key]
        if len({b for b, _ in cu}) < 6: continue
        pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]; best = min(cu.values())
        kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
        if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
        p, F = fc[(lay, M, s)]; K0 = kc(0.9)
        bA, _ = sr.beta_analytic(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], mod.BETAS)
        ks = sorted(k for bb, k in c if bb == bA and (bA, k) in cu)
        C1 = sr.c1_of(Wt, bA, ga)
        tot = {k: c[(bA, k)] + relay_term_rbm(p, F, k, C1, 1.0, c[(bA, k)], (1 - bA) * Wt, gb, env) for k in ks}
        kd = min(tot, key=tot.get)
        R[(pl, gb)].append((cu[(bA, kc(bA))] / best - 1, cu[(bA, kd)] / best - 1))
    for pl in ("cyc", "cluster_patrol"):
        allv = np.array([v for (p_, g), vs in R.items() if p_ == pl for v in vs])
        out.append(f"{name} {pl} (n {len(allv)}): v2 {allv[:, 0].mean() * 100:+.2f}% (max {allv[:, 0].max() * 100:+.0f}), "
                   f"kdel {allv[:, 1].mean() * 100:+.2f}% (max {allv[:, 1].max() * 100:+.0f})")
        for g in sorted({g for (p_, g) in R if p_ == pl}):
            v = np.array(R[(pl, g)]); out.append(f"   g_b {g:.0e}: v2 {v[:, 0].mean() * 100:+.2f}%, kdel {v[:, 1].mean() * 100:+.2f}%")
open(os.path.join(HERE, "dev_kdel_rule.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
