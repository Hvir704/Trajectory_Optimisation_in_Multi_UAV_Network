"""Development (seen data: tests 9 and 10): rules built on the corrected delay model (delay_rbm2: drift at the path rate,
chunk at the harmonic rate, upload time added, tour-limited sortie) against the registered v2 and v3.
  v2  : split by split_rule_v2 (old delay), K = collection-age optimum at the split
  v3  : v2's split, K minimising simulated collection age + old-model penalty
  v2n : split by the same closed form with the corrected delay, K by collection age
  v4  : v2n's split, K minimising simulated collection age + corrected penalty
Usage: python twc/dev_v4_rule.py STEP9 STEP10. Output dev_v4_rule.txt."""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout9_delivery as h9, heldout10_delivery as h10, split_rule_v2 as sr
import theory_v35 as v35
from delay_rbm import relay_term_rbm
from delay_rbm2 import relay_term_rbm2
from theory_v3 import field
NEW = lambda p, F, K, C1, cf, Js, Wb, gb, env: relay_term_rbm2(p, F, K, C1, cf, Js, Wb, gb, env, "split", True, True)


def beta_rule(p, F, Wt, ga, gb, env, K0, J0, betas, fn):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    parts = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
    h = lambda b: min(Lam / (K0 * sr.c1_of(Wt, b, ga)), 0.95)
    f = lambda b: max(1 - h(b) - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
    tot = {b: J0 * f(0.9) / f(b) + fn(p, F, K0, sr.c1_of(Wt, b, ga), 1.0, J0 * f(0.9) / f(b), (1 - b) * Wt, gb, env) for b in betas}
    return min(tot, key=tot.get)


step9 = int(sys.argv[1]) if len(sys.argv) > 1 else 2; step10 = int(sys.argv[2]) if len(sys.argv) > 2 else 3
out = []
for name, mod, step in (("test9", h9, step9), ("test10", h10, step10)):
    sim, col = mod.load_runs(); EM = {(l, M): e for l, M, e in mod.CELLS}; fc = {}; R = defaultdict(list)
    for key in sorted(sim)[::step]:
        cu = sim[key]
        if len({b for b, _ in cu}) < 6: continue
        pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]; best = min(cu.values())
        kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
        if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
        p, F = fc[(lay, M, s)]; K0 = kc(0.9)
        kdel = lambda b, fn: min((k for bb, k in c if bb == b and (b, k) in cu),
                                 key=lambda k: c[(b, k)] + fn(p, F, k, sr.c1_of(Wt, b, ga), 1.0, c[(b, k)], (1 - b) * Wt, gb, env))
        bo = beta_rule(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], mod.BETAS, relay_term_rbm)
        bn = beta_rule(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], mod.BETAS, NEW)
        g = lambda b, k: cu[(b, k)] / best - 1
        R[pl].append((gb, g(bo, kc(bo)), g(bo, kdel(bo, relay_term_rbm)), g(bn, kc(bn)), g(bn, kdel(bn, NEW))))
    for pl, v in R.items():
        v = np.array(v); w = v[:, 0] <= 1e6; st = v[:, 0] >= 1e8
        out.append(f"{name} {pl} (n {len(v)}): mean v2 {v[:, 1].mean() * 100:+.2f}  v3 {v[:, 2].mean() * 100:+.2f}  v2n {v[:, 3].mean() * 100:+.2f}  "
                   f"v4 {v[:, 4].mean() * 100:+.2f} | max v2 {v[:, 1].max() * 100:+.0f} v3 {v[:, 2].max() * 100:+.0f} v2n {v[:, 3].max() * 100:+.0f} "
                   f"v4 {v[:, 4].max() * 100:+.0f} | weak v2-v4 {(v[w, 1] - v[w, 4]).mean() * 100:+.2f} pts"
                   + (f" | strong v2-v4 {(v[st, 1] - v[st, 4]).mean() * 100:+.2f} pts" if st.any() else ""))
    print("\n".join(out[-len(R):]), flush=True)
open(os.path.join(HERE, "dev_v4_rule.txt"), "w").write("\n".join(out) + "\n")
