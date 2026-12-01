"""Independent recompute of TWC held-out test 5 (all planners) from the raw runs CSV, without heldout5_delivery's
loader or scorer. Integrity: seeds, cells, duplicates, non-finite values, SA grid coverage; agreement of the C4 and
cluster-patrol rows with the sandbox file. Usage: python twc/verify_heldout5_sa.py RYZEN_RUNS.csv [SANDBOX_RUNS.csv]"""
import csv, math, sys
from collections import defaultdict
import numpy as np
B = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]; WT = [2e5, 1e6]; GB = [1e7, 1e8]
c1 = lambda Wt, b: b * Wt * math.log2(1 + 1e9 / (b * Wt))
rows = list(csv.DictReader(open(sys.argv[1], newline="")))
print("rows", len(rows), "planners", sorted({r["planner"] for r in rows}))
print("seeds", sorted({int(r["seed"]) for r in rows}), "env", sorted({r["env"] for r in rows if r["env"]}))
bad = [r for r in rows if not math.isfinite(float(r["J_del"]))]; print("non-finite J_del", len(bad))
key = lambda r: (r["planner"], r["layout"], r["M"], r["K"], r["seed"], r["C1"], r["mode"], r["Wb"], r["snr1km_db"])
d = defaultdict(set)
for r in rows: d[key(r)].add(r["J_del"])
print("keys with conflicting values", sum(len(v) > 1 for v in d.values()))
cnt = defaultdict(int)
for r in rows: cnt[key(r)] += 1
print("keys appearing more than once", sum(c > 1 for c in cnt.values()))
print("SA collect rows (= SA simulations)", sum(r["planner"] == "sa" and r["mode"] == "collect" for r in rows))
sa_cells = sorted({(r["layout"], r["M"]) for r in rows if r["planner"] == "sa"}); print("SA cells", sa_cells)
if len(sys.argv) > 2:
    sb = {key(r): r["J_del"] for r in csv.DictReader(open(sys.argv[2], newline=""))}
    ry = {key(r): r["J_del"] for r in rows if r["planner"] != "sa"}
    print("non-SA rows: sandbox", len(sb), "ryzen", len(ry), "identical keys", set(sb) == set(ry),
          "identical values", all(sb[k] == ry[k] for k in sb if k in ry))
# collection and delivered curves, own construction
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
                        dl[inst + (Wt, gb)][(b, K)] = float(r["J_del"])
pred = {}
for r in csv.DictReader(open("twc/heldout5_delivery_predictions.csv", newline="")):
    pred[(r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))] = float(r["beta_hat"])
for pl in ("cyc", "cluster_patrol", "sa"):
    tvt, sep, d2, inter, n, miss = [], [], [], [], 0, 0
    for k, cu in dl.items():
        if k[0] != pl: continue
        c = col[k[:5]]
        if {b for b, _ in cu} != set(B): miss += 1; continue
        best = min(cu.values()); bs = min(cu, key=cu.get)[0]
        kc = lambda b: min((K for bb, K in c if bb == b), key=lambda K: (c[(b, K)], K))
        tvt.append(cu[(0.9, kc(0.9))] / best - 1); sep.append(cu[(bs, kc(bs))] / best - 1)
        bh = pred[k]; d2.append(cu[(bh, kc(bh))] / best - 1); inter.append(0.1 < bs < 0.9); n += 1
    print(f"{pl}: n {n} (incomplete {miss}) | Q1 {np.mean(tvt) * 100:+.1f}% (max {max(tvt) * 100:+.1f}) | Q2 {np.mean(inter) * 100:.0f}% "
          f"| Q3 {np.mean(d2) * 100:+.1f}% (max {max(d2) * 100:+.1f}) | Q5 {np.mean(sep) * 100:+.1f}% (max {max(sep) * 100:+.1f})")
