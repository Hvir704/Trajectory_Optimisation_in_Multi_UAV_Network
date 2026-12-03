# Written by independent check E3 (2 Dec 2026), committed unchanged.
"""E3: count fields whose measured optimum is a size the admissibility (gray) condition excludes.
Excluded at K: some sensor lies beyond full-buffer reach and at least one such sensor lies within flight-only reach.
usage: python gray_excluded.py REPO
"""
import sys, os, csv, collections
REPO = sys.argv[1]; sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from theory_v3 import field

def excluded(p, F, K):
    U = (1 - p.rho) * p.Emax; r = np.linalg.norm(F.pos - p.home, axis=1)
    keep = r <= p.v * (U / K - p.Ph * p.B_bits / p.R) / (2 * p.Pf)
    return bool((~keep).sum() > 0 and np.any(r[~keep] <= p.v * U / (2 * p.Pf * K)))

for test, path, pls in ((7, "theory_v3_results/heldout7_v36.csv", ("gzz_rev", "liu_mpga")), (8, "theory_v3_results/heldout8_v37.csv", ("gzz_rev",))):
    J = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        J[(r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), float(r["L"]), int(r["seed"]))][int(r["K"])] = float(r["J"])
    for pl in pls:
        n = 0; by = collections.Counter(); tot = 0
        for k, v in J.items():
            if k[0] != pl: continue
            tot += 1; Ks = min(v, key=v.get); p, F = field(k[1], k[2], k[3], k[4], k[5])
            if excluded(p, F, Ks): n += 1; by[k[1]] += 1
        print(f"test {test} {pl}: optimum at an excluded size in {n} of {tot}; by layout {dict(by)}")
