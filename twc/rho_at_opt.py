"""Separability check (test-3 data, post hoc): backhaul load factor rho_k of the surrogate's model at the SIMULATED
optimum (beta*, K*), and the relay term's share of J there. Hypothesis: the optimal split keeps the backhaul at
rho <~ 1, where the delay is only the chunk term."""
import csv, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout3_delivery as h3
import theory_v35 as v35
import delivery as dv
from theory_v3 import field
sim, col = h3.load_runs()
out = []
for (lay, M, s, Wt, gb), cu in sorted(sim.items()):
    (b, K) = min(cu, key=cu.get)
    E = 1.5e6 if M == 100 else 3e6
    p, F = field(lay, M, E, 12600.0, s); lam = p.lam_bits; Wb = (1 - b) * Wt; s1 = 10 * math.log10(gb / Wb)
    parts = v35.partition(F.pos, p.home, K, "kmeans")
    terr = [(lam * len(o), np.linalg.norm(F.pos[o] - p.home, axis=1)) for o in parts if len(o)]
    rates = lambda n: [1 / np.mean(1 / ((Wb / n) * np.log2(1 + n * dv.snr_b(d, s1, "fs")))) for _, d in terr]
    n = 1.0
    for _ in range(60):
        c = rates(n); nn = max(1.0, sum(min(1, a / ci) for (a, _), ci in zip(terr, c)))
        if abs(nn - n) < 1e-3: break
        n = 0.5 * (n + nn)
    rho = np.array([a / ci for (a, _), ci in zip(terr, rates(n))])
    jc = col[(lay, M, s, Wt)][(b, K)]
    out.append((lay, M, s, Wt, gb, b, K, float(np.median(rho)), float(rho.max()), cu[(b, K)] / jc - 1))
r = np.array([o[7] for o in out]); rm = np.array([o[8] for o in out]); share = np.array([o[9] for o in out])
print(f"n {len(out)}: median rho_k at the optimum: median {np.median(r):.2f} (p10 {np.percentile(r, 10):.2f}, p90 "
      f"{np.percentile(r, 90):.2f}); max rho_k <= 1 in {np.mean(rm <= 1) * 100:.0f}%; median rho_k <= 1 in "
      f"{np.mean(r <= 1) * 100:.0f}%; delivery penalty at the optimum (J_del/J_collect - 1): median "
      f"{np.median(share) * 100:.1f}% (p90 {np.percentile(share, 90) * 100:.1f}%)")
# contrast: at beta = 0.9 (TVT-style) and the same K
r9 = []
for (lay, M, s, Wt, gb), cu in sorted(sim.items()):
    c = col[(lay, M, s, Wt)]; k9 = min((k for bb, k in c if bb == 0.9), key=lambda k: c[(0.9, k)])
    r9.append(cu[(0.9, k9)] / c[(0.9, k9)] - 1)
print(f"delivery penalty at the TVT-style design (beta 0.9): median {np.median(r9) * 100:.1f}% (p90 {np.percentile(r9, 90) * 100:.1f}%)")
