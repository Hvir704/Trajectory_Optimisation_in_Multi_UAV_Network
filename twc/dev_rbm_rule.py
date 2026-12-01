"""Development (seen data, tests 3-6): the closed-form split rule with the continuous RBM backhaul delay
(delay_rbm.relay_term_rbm) in place of the piecewise fluid/M-D-1 delay. Same anchor, same J_c(beta) model, same grid.
Output dev_rbm_rule.txt."""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import baseline_splits as bs
import theory_v35 as v35
from surrogate_delivery import relay_term
from delay_rbm import relay_term_rbm
from theory_v3 import field
B = bs.B


def rule(fn, p, F, Wt, gb, env, K0, J0, betas=B):
    c1 = lambda b: bs.c1(Wt, b); U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(b)), 0.95); return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    tot = {b: J0 * f(0.9) / f(b) + fn(p, F, K0, c1(b), 1.0, J0 * f(0.9) / f(b), (1 - b) * Wt, gb, env) for b in betas}
    return min(tot, key=tot.get)


if __name__ == "__main__":
    fc = {}; res = defaultdict(lambda: defaultdict(list)); miss = defaultdict(lambda: defaultdict(list))
    for name, sim, col, pred in bs.tests():
        for key, cu in sorted(sim.items()):
            if len({b for b, _ in cu}) < len(B): continue
            pl, lay, M, s, Wt, gb, env = key; c = col[key[:5]]; best = min(cu.values()); bst = min(cu, key=cu.get)[0]
            kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
            if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, bs.EM[(lay, M)], 12600.0, s)
            p, F = fc[(lay, M, s)]; K0 = kc(0.9)
            for nm, fn in (("old", relay_term), ("rbm", relay_term_rbm)):
                b = rule(fn, p, F, Wt, gb, env, K0, c[(0.9, K0)]); r = cu[(b, kc(b))] / best - 1
                res[(name, pl)][nm].append(r); miss[nm][B.index(b) - B.index(bst)].append(r)
            res[(name, pl)]["fixed0.5"].append(cu[(0.5, kc(0.5))] / best - 1)
            res[(name, pl)]["D2"].append(cu[(pred[key], kc(pred[key]))] / best - 1)
    out = []; pool = defaultdict(list)
    for k, d in res.items():
        out.append(f"{k[0]} {k[1]:15s} n {len(d['old']):4d}: " + "  ".join(f"{x} {np.mean(v) * 100:+.1f}% (max {np.max(v) * 100:+.0f})" for x, v in d.items()))
        for x, v in d.items(): pool[x] += v
    out.append("pooled n %d: " % len(pool["old"]) + "  ".join(f"{x} {np.mean(v) * 100:+.1f}% (max {np.max(v) * 100:+.0f})" for x, v in pool.items()))
    for nm in ("old", "rbm"):
        out.append(f"{nm} misses (grid steps: n, mean regret): " + ", ".join(f"{k:+d}: {len(v)}, {np.mean(v) * 100:+.1f}%" for k, v in sorted(miss[nm].items())))
    open(os.path.join(HERE, "dev_rbm_rule.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
