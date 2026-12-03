"""Development diagnosis (seen data, test 10): model / simulated delivery penalty for the rate variants of
delay_rbm2 (harm = current model), over every simulated (beta, K) of every 5th configuration, by g_b and layout.
Also the error in the penalty's slope over K (ratio at the largest K over ratio at the smallest K), which drove v3.
Output diag_rate_variants.txt."""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout10_delivery as h10
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 5
OUT = sys.argv[2] if len(sys.argv) > 2 else 'diag_rate_variants.txt'
from delay_rbm2 import relay_term_rbm2
from theory_v3 import field
VAR = ["harm", "split+dwell", "split+dwell+tour"]
sim, col = h10.load_runs(); EM = {(l, M): e for l, M, e in h10.CELLS}; fc = {}
R = defaultdict(lambda: defaultdict(list)); S = defaultdict(lambda: defaultdict(list))
for key in sorted(sim)[::STEP]:
    cu = sim[key]; pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]
    if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
    p, F = fc[(lay, M, s)]
    for b in h10.BETAS:
        ks = sorted(k for bb, k in c if bb == b and (b, k) in cu); C1 = h10.c1_of(Wt, b, ga); rat = defaultdict(dict)
        for k in ks:
            Rs = cu[(b, k)] - c[(b, k)]
            if Rs <= 0.01 * cu[(b, k)]: continue
            for v in VAR:
                r = relay_term_rbm2(p, F, k, C1, 1.0, c[(b, k)], (1 - b) * Wt, gb, env, v.split("+")[0], "+dwell" in v, "+tour" in v) / Rs
                R[v][(gb, lay)].append(np.log(r)); rat[v][k] = r
        for v in VAR:
            if len(rat[v]) >= 3:
                kk = sorted(rat[v]); S[v][(gb, lay)].append(np.log(rat[v][kk[-1]] / rat[v][kk[0]]))
out = ["model / simulated delivery penalty, test 10 (every STEP-th configuration, all simulated (beta, K) with penalty > 1% of J_del)",
       "cells: median ratio [p10, p90] | median slope error = ratio(largest K) / ratio(smallest K)"]
for g in h10.GBS:
    for lay in ("paper", "ring", "core"):
        out.append(f"g_b {g:.0e} {lay:5s}: " + " | ".join(
            f"{v} {np.exp(np.median(R[v][(g, lay)])):.2f} [{np.exp(np.percentile(R[v][(g, lay)], 10)):.2f}, "
            f"{np.exp(np.percentile(R[v][(g, lay)], 90)):.2f}] s{np.exp(np.median(S[v][(g, lay)])):.2f}" for v in VAR if R[v][(g, lay)]))
allv = {v: np.concatenate([np.array(x) for x in R[v].values()]) for v in VAR}
out.append("overall: " + " | ".join(f"{v} median {np.exp(np.median(allv[v])):.2f}, mean |log| {np.mean(np.abs(allv[v])):.3f}, "
                                    f"share within x1.5 {np.mean(np.abs(allv[v]) < np.log(1.5)) * 100:.0f}%" for v in VAR))
open(os.path.join(HERE, OUT), "w").write("\n".join(out) + "\n"); print("\n".join(out))
