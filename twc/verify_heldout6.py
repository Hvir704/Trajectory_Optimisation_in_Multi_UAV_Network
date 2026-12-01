"""Independent recompute of TWC held-out test 6 from the raw runs CSV: own loader and scorer (not heldout6_delivery's),
the analytical split rule re-implemented from its formula in HELDOUT6_DELIVERY.md (not split_rule.py); shared model
pieces (field, k-means partition, relay_term) are the registered ones. Integrity checks and the sandbox cross-check.
Usage: python twc/verify_heldout6.py RUNS.csv [SANDBOX_PARTIAL.csv]"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
import theory_v35 as v35
from surrogate_delivery import relay_term
B = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]; WT = [2e5, 1e6]; GB = [1e7, 1e8]; ENVS = ["suburban", "dense"]
SEEDS = {126, 127, 128, 129, 150}; EM = {("paper", 100): 1.5e6, ("ring", 100): 1.5e6, ("core", 100): 1.5e6,
                                         ("paper", 200): 3e6, ("ring", 200): 3e6, ("core", 200): 3e6}
c1 = lambda Wt, b: b * Wt * math.log2(1 + 1e9 / (b * Wt))
rows = list(csv.DictReader(open(sys.argv[1], newline="")))
key = lambda r: (r["planner"], r["layout"], r["M"], r["K"], r["seed"], r["C1"], r["mode"], r["Wb"], r["snr1km_db"], r["env"])
cnt = defaultdict(list)
for r in rows: cnt[key(r)].append(r["J_del"])
print("rows", len(rows), "| planners", sorted({r["planner"] for r in rows}), "| seeds", sorted({int(r["seed"]) for r in rows}),
      "| envs", sorted({r["env"] for r in rows if r["env"]}))
print("seeds all registered", {int(r["seed"]) for r in rows} == SEEDS, "| non-finite",
      sum(not math.isfinite(float(r["J_del"])) for r in rows), "| repeated keys", sum(len(v) > 1 for v in cnt.values()),
      "| simulations", sum(r["mode"] == "collect" for r in rows))
if len(sys.argv) > 2:
    sb = list(csv.DictReader(open(sys.argv[2], newline=""))); m = [cnt.get(key(r), [None])[0] == r["J_del"] for r in sb]
    print("sandbox partial rows", len(sb), "found and bit-identical", sum(m))
col = defaultdict(dict); dl = defaultdict(dict)
for r in rows:
    C1 = float(r["C1"]); inst = (r["planner"], r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"])
    for Wt in WT:
        for b in B:
            if abs(c1(Wt, b) - C1) > 1e-6 * C1: continue
            if r["mode"] == "collect": col[inst + (Wt,)][(b, K)] = float(r["J_del"])
            elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                for gb in GB:
                    if abs(10 * math.log10(gb / ((1 - b) * Wt)) - float(r["snr1km_db"])) < 1e-2:
                        dl[inst + (Wt, gb, r["env"])][(b, K)] = float(r["J_del"])
pred = {(r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]), r["env"]):
        (float(r["beta_hat"]), int(r["K_hat"])) for r in csv.DictReader(open(os.path.join(HERE, "heldout6_delivery_predictions.csv")))}
fc = {}


def beta_A(p, F, Wt, gb, env, K0, J0):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.hypot(*(F.pos[o].mean(axis=0) - p.home)) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(Wt, b)), 0.95)
        return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    best = None
    for b in B:
        Jc = J0 * f(0.9) / f(b); v = Jc + relay_term(p, F, K0, c1(Wt, b), 1.0, Jc, (1 - b) * Wt, gb, env)
        if best is None or v < best[1]: best = (b, v)
    return best[0]


for pl in ("cyc", "cluster_patrol"):
    res = defaultdict(list); ex = 0
    for k, cu in sorted(dl.items()):
        if k[0] != pl: continue
        _, lay, M, s, Wt, gb, env = k; c = col[k[:5]]
        if {b for b, _ in cu} != set(B) or pred[k] not in cu: ex += 1; continue
        best = min(cu.values()); bs = min(cu, key=cu.get)[0]
        kc = lambda b: min((K for bb, K in c if bb == b), key=lambda K: (c[(b, K)], K))
        if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
        p, F = fc[(lay, M, s)]; K0 = kc(0.9); bA = beta_A(p, F, Wt, gb, env, K0, c[(0.9, K0)])
        res["A"].append(cu[(bA, kc(bA))] / best - 1); res["tvt"].append(cu[(0.9, K0)] / best - 1)
        res["inter"].append(0.1 < bs < 0.9); res["d2"].append(cu[(pred[k][0], kc(pred[k][0]))] / best - 1)
        res["d3"].append(cu[pred[k]] / best - 1); res["sep"].append(cu[(bs, kc(bs))] / best - 1)
    mm = lambda x: f"{np.mean(res[x]) * 100:+.1f}% (max {np.max(res[x]) * 100:+.1f})"
    print(f"{pl}: n {len(res['A'])} excluded {ex} | A {mm('A')} | Q1 {mm('tvt')} | Q2 {np.mean(res['inter']) * 100:.0f}% | "
          f"Q3 {mm('d2')} | Q4 {mm('d3')} | Q5 {mm('sep')}")
