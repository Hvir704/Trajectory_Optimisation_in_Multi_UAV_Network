"""Wall time of split_rule_v2.beta_analytic (six splits) on 30 test-7 configurations (every 97th key). Output rule_timing.txt."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout7_delivery as h7, split_rule_v2 as sr
from theory_v3 import field
sim, col = h7.load_runs(); EM = {(l, M): e for l, M, e in h7.CELLS}; ts = []
for key in sorted(sim)[::97][:30]:
    pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]
    kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)]); K0 = kc(0.9)
    p, F = field(lay, M, EM[(lay, M)], 12600.0, s)
    t = time.time(); sr.beta_analytic(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], h7.BETAS); ts.append(time.time() - t)
line = f"rule evaluation (six splits), seconds: median {np.median(ts):.2f}, max {np.max(ts):.2f} (n {len(ts)}; sandbox CPU)"
open(os.path.join(HERE, "rule_timing.txt"), "w").write(line + "\n"); print(line)
