"""Development (seen data: tests 3 and 4): K correction where the backhaul saturates.
D2  : beta_hat (surrogate), K = argmin simulated collection age at beta_hat            (registered in test 4)
D2+ : beta_hat (surrogate), K = argmin [simulated collection age + modelled relay term R_hat] at beta_hat
D2* : (beta, K) = argmin [simulated collection age + R_hat] over all beta (needs collection sims at every beta)
R_hat(beta, K) = J_hat - J_collect_hat from the registered surface files."""
import csv, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout3_delivery as h3, heldout4_delivery as h4

def run(test):
    if test == 3:
        sim, col = h3.load_runs(); surf = h3.SURF; pk = lambda r: ("cyc", r["layout"], int(r["M"]), int(r["seed"]))
        key_s = lambda k: ("cyc",) + k[:3]; Wt_i, gb_i = 3, 4
    else:
        sim, col = h4.load_runs(); surf = h4.SURF; pk = lambda r: (r["planner"], r["layout"], int(r["M"]), int(r["seed"]))
        key_s = lambda k: k[:4]; Wt_i, gb_i = 4, 5
    R = defaultdict(dict); Jh = defaultdict(dict)
    for r in csv.DictReader(open(surf)):
        k = pk(r) + (float(r["Wt"]), float(r["gb"]))
        q = (float(r["beta"]), int(r["K"])); R[k][q] = float(r["J_hat"]) - float(r["J_collect_hat"]); Jh[k][q] = float(r["J_hat"])
    res = defaultdict(lambda: defaultdict(list))
    for key, cu in sim.items():
        sk = key_s(key) + (key[Wt_i], key[gb_i]); c = col[key[:Wt_i + 1]]
        best = min(cu.values()); bh = min(Jh[sk], key=Jh[sk].get)[0]
        ks = sorted(k for b, k in c if b == bh)
        k2 = min(ks, key=lambda k: c[(bh, k)])
        k2p = min((k for k in ks if (bh, k) in R[sk]), key=lambda k: c[(bh, k)] + R[sk][(bh, k)])
        qs = min((q for q in c if q in R[sk]), key=lambda q: c[q] + R[sk][q])
        pl = sk[0]
        res[pl]["D2"].append(cu[(bh, k2)] / best - 1); res[pl]["D2+"].append(cu[(bh, k2p)] / best - 1)
        res[pl]["D2*"].append(cu[qs] / best - 1)
    for pl, d in res.items():
        print(f"test {test} {pl}: " + "  ".join(f"{n} mean {np.mean(v) * 100:+.1f}% max {np.max(v) * 100:+.1f}%" for n, v in d.items()))

run(3); run(4)
