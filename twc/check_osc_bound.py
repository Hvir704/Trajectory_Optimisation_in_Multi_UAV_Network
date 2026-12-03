"""Check of Proposition (choice under model error) on test 10 (seen): for the split step (beta grid at K0) and the
fleet-size step (K grid at beta_A), the realised regret of choosing by the model vs the bound osc(e)/J*,
e = model J - simulated J; model J = simulated collection age + RBM penalty (delay_rbm.py), so e = model penalty error.
Also osc over beta and over K of the simulated penalty R itself (what a multiplicative error is multiplied by).
Output check_osc_bound.txt."""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout10_delivery as h10, split_rule_v2 as sr
from delay_rbm import relay_term_rbm
from theory_v3 import field
sim, col = h10.load_runs(); EM = {(l, M): e for l, M, e in h10.CELLS}; fc = {}; R = defaultdict(list)
for key in sorted(sim)[::7]:
    cu = sim[key]; pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]
    if len({b for b, _ in cu}) < 6: continue
    if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
    p, F = fc[(lay, M, s)]; best = min(cu.values())
    kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)]); K0 = kc(0.9)
    model = lambda b, k: c[(b, k)] + relay_term_rbm(p, F, k, h10.c1_of(Wt, b, ga), 1.0, c[(b, k)], (1 - b) * Wt, gb, env)
    # split step at K0 over the betas simulated at K0
    bs = [b for b in h10.BETAS if (b, K0) in cu]
    eb = {b: model(b, K0) - cu[(b, K0)] for b in bs}; Rb = {b: cu[(b, K0)] - c[(b, K0)] for b in bs}
    bhat = min(bs, key=lambda b: model(b, K0)); bst = min(bs, key=lambda b: cu[(b, K0)])
    # fleet-size step at beta_A over simulated K
    bA, _ = sr.beta_analytic(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], h10.BETAS)
    ks = sorted(k for bb, k in c if bb == bA and (bA, k) in cu)
    ek = {k: model(bA, k) - cu[(bA, k)] for k in ks}; Rk = {k: cu[(bA, k)] - c[(bA, k)] for k in ks}
    khat = min(ks, key=lambda k: model(bA, k)); kst = min(ks, key=lambda k: cu[(bA, k)])
    osc = lambda d: (max(d.values()) - min(d.values())) / best
    R[(gb, lay)].append((( cu[(bhat, K0)] - cu[(bst, K0)]) / best, osc(eb), osc(Rb), (cu[(bA, khat)] - cu[(bA, kst)]) / best, osc(ek), osc(Rk)))
out = ["choice under model error, test 10 (every 7th configuration): regret and bound osc(e)/J*, and osc(R)/J*, as % of J*",
       "columns: split step [regret, bound osc_beta(e), osc_beta(R)] | fleet-size step [regret, bound osc_K(e), osc_K(R)] (means)"]
allr = []
for k in sorted(R):
    v = np.array(R[k]) * 100; allr.append(v)
    out.append(f"g_b {k[0]:.0e} {k[1]:5s} (n {len(v)}): split [{v[:, 0].mean():.2f}, {v[:, 1].mean():.1f}, {v[:, 2].mean():.1f}] | "
               f"fleet [{v[:, 3].mean():.2f}, {v[:, 4].mean():.1f}, {v[:, 5].mean():.1f}]")
v = np.vstack(allr)
out.append(f"bound holds: split {np.mean(v[:, 0] <= v[:, 1] + 1e-9) * 100:.0f}%, fleet {np.mean(v[:, 3] <= v[:, 4] + 1e-9) * 100:.0f}% (n {len(v)})")
open(os.path.join(HERE, "check_osc_bound.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
