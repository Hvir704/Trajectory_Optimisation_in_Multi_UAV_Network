"""Independent recompute of TWC held-out test 8 (Chicago) from the raw runs CSV: own loader and scorer (not heldout7_delivery's),
the split rule re-implemented from the protocol's formula (not split_rule_v2.py); shared model pieces (field, k-means
partition, relay_term_rbm) are the registered ones. Integrity checks. Usage: python twc/verify_heldout8.py RUNS.csv"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
import theory_v35 as v35
from delay_rbm import relay_term_rbm
B = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]; WT = [2e5, 1e6]; GA = [1e7, 1e8, 1e9]; GB = [1e7, 1e8, 1e9, 1e10]
SEEDS = {186, 187, 188, 189, 190}
import json
L = float(json.load(open(os.path.join(os.path.dirname(HERE), 'layouts', 'chicago_aot.json')))['L'])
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
    C1 = float(r["C1"]); inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"])); K = int(r["K"])
    for ga in GA:
        for Wt in WT:
            for b in B:
                if abs(c1(Wt, b, ga) - C1) > 1e-6 * C1: continue
                if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                    for gb in GB:
                        if abs(10 * math.log10(gb / ((1 - b) * Wt)) - float(r["snr1km_db"])) < 1e-2:
                            dl[inst + (ga, Wt, gb, r["env"])][(b, K)] = float(r["J_del"])
fc = {}


def rule(p, F, Wt, ga, gb, env, K0, J0):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.hypot(*(F.pos[o].mean(axis=0) - p.home)) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(Wt, b, ga)), 0.95); return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    v = {b: J0 * f(0.9) / f(b) + relay_term_rbm(p, F, K0, c1(Wt, b, ga), 1.0, J0 * f(0.9) / f(b), (1 - b) * Wt, gb, env) for b in B}
    return min(v, key=v.get)


for pl in ("cyc", "cluster_patrol"):
    R = defaultdict(list); ex = 0
    for k, cu in sorted(dl.items()):
        if k[0] != pl: continue
        _, lay, M, E, s, ga, Wt, gb, env = k; c = col[k[:7]]
        if {b for b, _ in cu} != set(B): ex += 1; continue
        best = min(cu.values()); bs = min(cu, key=cu.get)[0]
        kc = lambda b: min((K for bb, K in c if bb == b), key=lambda K: (c[(b, K)], K))
        if (E, s) not in fc: fc[(E, s)] = field(lay, M, E, L, s)
        p, F = fc[(E, s)]; K0 = kc(0.9); bA = rule(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)])
        g = lambda b: cu[(b, kc(b))] / best - 1
        R["A"].append(g(bA)); R["f5"].append(g(0.5)); R["f7"].append(g(0.7)); R["tvt"].append(cu[(0.9, K0)] / best - 1); R["sep"].append(g(bs))
    A, f5, f7 = map(np.array, (R["A"], R["f5"], R["f7"]))
    print(f"{pl}: n {len(A)} excluded {ex} | V1 {A.mean() * 100:+.1f}% | V2 {(f5 - A).mean() * 100:+.2f} pts | V3 {(f7 - A).mean() * 100:+.2f} pts | "
          f"V4 max {A.max() * 100:+.1f} vs {f5.max() * 100:+.1f} / {f7.max() * 100:+.1f} | V5 {np.mean(R['tvt']) * 100:+.1f}% | V6 {np.mean(R['sep']) * 100:+.1f}%"
          f" | paired: rule better than 0.7 in {np.mean(A < f7 - 1e-12) * 100:.0f}%, worse in {np.mean(A > f7 + 1e-12) * 100:.0f}%")
