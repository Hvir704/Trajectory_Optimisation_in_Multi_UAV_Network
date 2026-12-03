"""Independent recompute of TWC held-out test 10 (rule v3: v2 split + delivery-aware fleet size) from the raw runs CSV: own loader and scorer (not heldout9_delivery's),
the split rule re-implemented from the protocol formula (not split_rule_v2.py). Usage: python twc/verify_heldout10.py RUNS.csv"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
import theory_v35 as v35
from delay_rbm import relay_term_rbm
B = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]; WT = [2e5, 1e6]; GAS = [1e8, 1e9]; GB = [1e4, 1e6, 1e8, 1e10]; SEEDS = {206, 207, 208, 209, 210}
EM = {("paper", 100): 1.5e6, ("ring", 100): 1.5e6, ("core", 100): 1.5e6, ("paper", 200): 3e6, ("ring", 200): 3e6, ("core", 200): 3e6}
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
rows = list(csv.DictReader(open(sys.argv[1], newline="")))
key = lambda r: (r["planner"], r["layout"], r["M"], r["Emax"], r["K"], r["seed"], r["C1"], r["mode"], r["Wb"], r["snr1km_db"], r["env"])
cnt = defaultdict(int)
for r in rows: cnt[key(r)] += 1
print("rows", len(rows), "| seeds", sorted({int(r["seed"]) for r in rows}), "registered only:", {int(r["seed"]) for r in rows} == SEEDS,
      "| non-finite", sum(not math.isfinite(float(r["J_del"])) for r in rows), "| repeated keys", sum(v > 1 for v in cnt.values()),
      "| simulations", sum(r["mode"] == "collect" for r in rows), "| access rates", len({r["C1"] for r in rows}))
col = defaultdict(dict); dl = defaultdict(dict)
for r in rows:
    C1 = float(r["C1"]); inst = (r["planner"], r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"])
    for ga in GAS:
        for Wt in WT:
            for b in B:
                if abs(c1(Wt, b, ga) - C1) > 1e-6 * C1: continue
                if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                    for gb in GB:
                        if abs(10 * math.log10(gb / ((1 - b) * Wt)) - float(r["snr1km_db"])) < 1e-2: dl[inst + (ga, Wt, gb)][(b, K)] = float(r["J_del"])
fc = {}


def rule(p, F, Wt, ga, gb, K0, J0):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.hypot(*(F.pos[o].mean(axis=0) - p.home)) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(Wt, b, ga)), 0.95); return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    v = {b: J0 * f(0.9) / f(b) + relay_term_rbm(p, F, K0, c1(Wt, b, ga), 1.0, J0 * f(0.9) / f(b), (1 - b) * Wt, gb, "fs") for b in B}
    return min(v, key=v.get)


for pl in ("cyc", "cluster_patrol"):
    R = []; ex = 0
    for k, cu in sorted(dl.items()):
        if k[0] != pl: continue
        _, lay, M, s, ga, Wt, gb = k; c = col[k[:6]]
        if {b for b, _ in cu} != set(B): ex += 1; continue
        best = min(cu.values())
        kc = lambda b: min((K for bb, K in c if bb == b), key=lambda K: (c[(b, K)], K))
        if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
        p, F = fc[(lay, M, s)]; K0 = kc(0.9); bA = rule(p, F, Wt, ga, gb, K0, c[(0.9, K0)])
        ks = sorted(K for bb, K in c if bb == bA and (bA, K) in cu)
        tot = {K: c[(bA, K)] + relay_term_rbm(p, F, K, c1(Wt, bA, ga), 1.0, c[(bA, K)], (1 - bA) * Wt, gb, "fs") for K in ks}
        KD = min(tot, key=tot.get)
        R.append((gb, cu[(bA, KD)] / best - 1, cu[(bA, kc(bA))] / best - 1))
    R = np.array(R); w = R[:, 0] <= 1e6; st = R[:, 0] >= 1e8
    print(f"{pl}: n {len(R)} excluded {ex} | X1 v3 {R[:, 1].mean() * 100:+.2f}% | X2 v2-v3 weak {(R[w, 2] - R[w, 1]).mean() * 100:+.2f} pts | "
          f"X3 v2-v3 strong {(R[st, 2] - R[st, 1]).mean() * 100:+.2f} pts | X4 max v3 {R[:, 1].max() * 100:+.1f}% vs v2 {R[:, 2].max() * 100:+.1f}%")
