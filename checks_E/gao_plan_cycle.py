"""Round E (E1-C2, E1-03): Gao et al.'s revisit interval on the field examined in the paper (test 7, ring M=100,
3 MJ, seed 140). Prints, per fleet size, measured T_rev over (a) the one-tour territorial cycle (v3.6), (b) the cycle
from Gao's own plan with the registered rule's full-buffer reach filter, (c) the same without the filter.
usage: python checks_E/gao_plan_cycle.py REPO"""
import sys, os, csv
REPO = sys.argv[1]; sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from theory_v3 import field
import theory_v35, theory_v36, theory_v37
p, F = field("ring", 100, 3e6, 12600.0, 140); r = np.linalg.norm(F.pos - p.home, axis=1)
w = F.wi_base; lam = np.full(100, p.lam_bits)
rows = [x for x in csv.DictReader(open("theory_v3_results/heldout7_v36.csv")) if x["planner"] == "gzz_rev"
        and x["layout"] == "ring" and x["M"] == "100" and float(x["Emax"]) == 3e6 and x["seed"] == "140"]
meas = {int(x["K"]): float(x["T_rev"]) for x in rows}; never = {int(x["K"]): x["n_never"] for x in rows}
print("K | measured/one-tour | plan(reach filter)/measured | plan(all trips)/measured | plan covers | never visited")
for K in sorted(meas):
    Es = (1 - p.rho) * p.Emax / K; nC = 0
    for order in theory_v36.partition(F.pos, p.home, K, "cukk", 140):
        o = np.array(order, int)
        if len(o) == 0: continue
        a = theory_v35._territory_age(p, F.pos, r, w, lam, o, Es, "cyclic")
        if a is not None: nC += len(o) / (2 * a / w[o].sum())
    one = meas[K] / (100 / nC) if nC else float("nan")
    plan, _ = theory_v37._plan(p, F, K, 140); keep = r <= p.v * (Es - p.Ph * p.B_bits / p.R) / (2 * p.Pf); out = []
    for filt in (True, False):
        nT = 0; cov = set()
        for trips in plan:
            tr = [[i for i in t if keep[i] or not filt] for t in trips]; idx = [i for t in tr for i in t]
            if not idx: continue
            cov |= set(idx)
            fl = sum(np.linalg.norm(np.diff(np.vstack([p.home, F.pos[t], p.home]), axis=0), axis=1).sum() for t in tr if t) / p.v
            nT += len(idx) / (fl / (1 - len(idx) * p.lam_bits / p.R))
        out.append(((100 / nT) / meas[K], len(cov)))
    print(f"{K:2d} | {one:.3f} | {out[0][0]:.3f} | {out[1][0]:.3f} | {out[1][1]} | {never[K]}")
