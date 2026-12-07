"""Absolute comparison of the planners in a delivery test: GS-side age J of C4 against the cluster patrol, per
configuration, at each planner's own optimum over (split, fleet size), and at the designs rule v6 / v5 choose
(rule CSV). Regret figures in the score files are relative to each planner's own optimum and do not compare planners.
Usage: python twc/compare_planners.py RUNS.csv RULE.csv"""
import csv, math, sys, statistics as st
from collections import defaultdict
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]; WT = [2e5, 1e6]; GA = [1e7, 1e8, 1e9]; GB = [1e4, 1e6, 1e7, 1e8, 1e10]
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
J = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    if r["mode"] != "relay": continue
    C1 = float(r["C1"])
    for ga in GA:
        for Wt in WT:
            for b in B:
                if abs(c1(Wt, b, ga) - C1) > 1e-6 * C1 or abs(float(r["Wb"]) - (1 - b) * Wt) > 1: continue
                for gb in GB:
                    if abs(10 * math.log10(gb / ((1 - b) * Wt)) - float(r["snr1km_db"])) < 1e-2:
                        k = (r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), ga, Wt, gb, r.get("env") or "fs")
                        J[(r["planner"],) + k][(b, int(r["K"]))] = float(r["J_del"])
rule = {}
for r in csv.DictReader(open(sys.argv[2])):
    k = (r["planner"], r["layout"], int(r["M"]), float(r.get("Emax") or 0), int(r["seed"]), float(r["ga"]), float(r["Wt"]), float(r["gb"]), r.get("env") or "fs")
    rule[k] = r
d_opt = defaultdict(list); d_v6 = defaultdict(list); d_v5 = defaultdict(list)
for k, v in J.items():
    if k[0] != "cyc": continue
    o = ("cluster_patrol",) + k[1:]
    if o not in J: continue
    d_opt[k[1]].append(min(v.values()) / min(J[o].values()) - 1)
    rc = rule.get(("cyc",) + k[1:3] + (0.0,) + k[4:]) or rule.get(k); ro = rule.get(("cluster_patrol",) + k[1:3] + (0.0,) + k[4:]) or rule.get(o)
    if rc and ro:
        for col, d in (("v6", d_v6), ("v5", d_v5)):
            a = v.get((float(rc[f"beta_{col}"]), int(rc[f"K_{col}"]))); b = J[o].get((float(ro[f"beta_{col}"]), int(ro[f"K_{col}"])))
            if a and b: d[k[1]].append(a / b - 1)
for name, d in (("own optimum", d_opt), ("design chosen by rule v6", d_v6), ("design chosen by rule v5", d_v5)):
    if not d: continue
    allv = [x for v in d.values() for x in v]
    print(f"C4 vs cluster patrol at each planner's {name}: median {st.median(allv) * 100:+.1f}% (C4 lower in {sum(x < 0 for x in allv)} of {len(allv)})")
    for lay, v in sorted(d.items()):
        print(f"   {lay}: median {st.median(v) * 100:+.1f}%, C4 lower in {sum(x < 0 for x in v)} of {len(v)}, range {min(v) * 100:+.1f} to {max(v) * 100:+.1f}%")
