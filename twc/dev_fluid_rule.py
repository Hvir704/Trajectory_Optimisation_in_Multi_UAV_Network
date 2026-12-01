"""Development (seen data: tests 3-6 and probe 9): the closed-form split rule with the FLUID backhaul delay only
(the RBM model at chunk size -> 0: J_served = 0 gives a 1-bit chunk), against the RBM rule. If the fluid rule is
nearly as good, the convexity theorem (fluid model) covers the rule in use. Output dev_fluid_rule.txt."""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import baseline_splits as bs, probe9_linkbudget as p9
import theory_v35 as v35
from delay_rbm import relay_term_rbm
from theory_v3 import field
B = bs.B


def rule(p, F, Wt, ga, gb, env, K0, J0, fluid):
    c1 = lambda b: b * Wt * math.log2(1 + ga / (b * Wt)); U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(b)), 0.95); return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    tot = {b: J0 * f(0.9) / f(b) + relay_term_rbm(p, F, K0, c1(b), 1.0, 0.0 if fluid else J0 * f(0.9) / f(b), (1 - b) * Wt, gb, env) for b in B}
    return min(tot, key=tot.get)


def data():
    for name, sim, col, pred in bs.tests():
        for key, cu in sim.items():
            pl, lay, M, s, Wt, gb, env = key
            yield name, (pl, lay, M, s), 1e9, Wt, gb, env, cu, col[key[:5]]
    sim, col = p9.load_runs()
    for key, cu in sim.items():
        pl, lay, M, s, ga, Wt, gb = key
        yield "probe9", (pl, lay, M, s), ga, Wt, gb, "fs", cu, col[key[:6]]


if __name__ == "__main__":
    fc = {}; R = defaultdict(lambda: defaultdict(list))
    for name, inst, ga, Wt, gb, env, cu, c in data():
        if len({b for b, _ in cu}) < len(B): continue
        pl, lay, M, s = inst; best = min(cu.values())
        kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
        if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, bs.EM[(lay, M)], 12600.0, s)
        p, F = fc[(lay, M, s)]; K0 = kc(0.9)
        for nm, fl in (("fluid", True), ("rbm", False)):
            b = rule(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], fl); R[name if name == "probe9" else "tests3-6"][nm].append(cu[(b, kc(b))] / best - 1)
    out = []
    for k, d in R.items():
        out.append(f"{k} (n {len(d['rbm'])}): " + "  ".join(f"{nm} {np.mean(v) * 100:+.2f}% (max {np.max(v) * 100:+.0f})" for nm, v in d.items()))
    open(os.path.join(HERE, "dev_fluid_rule.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
