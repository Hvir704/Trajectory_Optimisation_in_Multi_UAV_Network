"""Diagnosis of rule v3's misses in test 10 (post hoc): model (RBM) vs simulated delivery penalty at the rule's split
beta_A, over all simulated K, by backhaul budget and layout. Output diag_v3_penalty.txt."""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout10_delivery as h10, split_rule_v2 as sr
from delay_rbm import relay_term_rbm
from theory_v3 import field
sim, col = h10.load_runs(); EM = {(l, M): e for l, M, e in h10.CELLS}; fc = {}; R = defaultdict(list)
for key in sorted(sim)[::3]:
    cu = sim[key]; pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]
    if len({b for b, _ in cu}) < 6: continue
    if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
    p, F = fc[(lay, M, s)]
    kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)]); K0 = kc(0.9)
    bA, _ = sr.beta_analytic(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], h10.BETAS); C1 = sr.c1_of(Wt, bA, ga)
    ks = sorted(k for bb, k in c if bb == bA and (bA, k) in cu); kA = kc(bA)
    for k in ks:
        Rs = cu[(bA, k)] - c[(bA, k)]
        if Rs <= 0.01 * cu[(bA, k)]: continue
        Rm = relay_term_rbm(p, F, k, C1, 1.0, c[(bA, k)], (1 - bA) * Wt, gb, env)
        R[(gb, lay, "K<=K_A" if k <= kA else "K>K_A")].append(Rm / Rs)
out = ["model/simulated delivery penalty at beta_A (every 3rd test-10 configuration; points with penalty > 1% of J_del)"]
for k in sorted(R): out.append(f"g_b {k[0]:.0e} {k[1]:5s} {k[2]:7s}: n {len(R[k]):4d}, median ratio {np.median(R[k]):.2f} (p10 {np.percentile(R[k], 10):.2f}, p90 {np.percentile(R[k], 90):.2f})")
open(os.path.join(HERE, "diag_v3_penalty.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
