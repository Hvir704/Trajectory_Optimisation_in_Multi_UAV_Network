"""Where does the simulated objective J(beta) fail to be unimodal, and does it matter? (test-11 curves at K0, seen data)
Unimodal / monotone 'within tol' = every step that goes the wrong way is smaller than tol x min J. Splits 0.2-0.9.
Joins the test-11 score detail (rule v4 and v2 regret per configuration).
Usage: python twc/diag_jc_monotone.py twc/diag_anchor_curves11.csv twc/heldout11_delivery_score.txt"""
import csv, re, sys, statistics as st
from collections import defaultdict
cfg = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    cfg[(r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]), float(r["gb"]))].append(
        {k: float(r[k]) for k in ("beta", "Jc_sim", "R_sim", "J_sim_K0", "J_sim_bestK")})
pat = re.compile(r"\('(\w+)', '(\w+)', (\d+), (\d+), ([\d.e+]+), ([\d.e+]+), ([\d.e+]+), 'fs'\): sim \(([\d.]+), (\d+)\) \| v4 \(([\d.]+), (\d+)\) ([+-][\d.]+)% \| v2 \(([\d.]+), (\d+)\) ([+-][\d.]+)%")
reg = {}
for l in open(sys.argv[2]):
    m = pat.match(l)
    if m:
        g = m.groups(); reg[(g[0], g[1], int(g[2]), int(g[3]), float(g[4]), float(g[5]), float(g[6]))] = (float(g[11]), float(g[14]))
def uni(v, t): return any(all(v[i + 1] <= v[i] + t for i in range(m)) and all(v[i + 1] >= v[i] - t for i in range(m, len(v) - 1)) for m in range(len(v)))
dec = lambda v, t: all(v[i + 1] <= v[i] + t for i in range(len(v) - 1)); inc = lambda v, t: all(v[i + 1] >= v[i] - t for i in range(len(v) - 1))
for tol in (0.0, 0.01, 0.02):
    u0 = ub = 0
    for rows in cfg.values():
        rows = sorted([x for x in rows if x["beta"] >= 0.2], key=lambda x: x["beta"]); t = tol * min(x["J_sim_K0"] for x in rows)
        u0 += uni([x["J_sim_K0"] for x in rows], t); ub += uni([x["J_sim_bestK"] for x in rows], tol * min(x["J_sim_bestK"] for x in rows))
    print(f"tol {tol * 100:.0f}%: simulated J unimodal at K0 {u0}/{len(cfg)} ({100 * u0 / len(cfg):.0f}%), at best K {ub}/{len(cfg)} ({100 * ub / len(cfg):.0f}%)")
tol = 0.02; nu = nujc = nur = 0; byl = defaultdict(lambda: [0, 0]); A = defaultdict(list)
for k, rows in cfg.items():
    rows = sorted([x for x in rows if x["beta"] >= 0.2], key=lambda x: x["beta"]); t = tol * min(x["J_sim_K0"] for x in rows)
    u = uni([x["J_sim_K0"] for x in rows], t); jd = dec([x["Jc_sim"] for x in rows], t); ri = inc([x["R_sim"] for x in rows], t)
    nu += not u; nujc += (not u) and (not jd); nur += (not u) and jd and (not ri)
    byl[(k[0], k[1])][0] += 1; byl[(k[0], k[1])][1] += u
    if k in reg: A[jd].append(reg[k])
print(f"tol 2%: not unimodal {nu}; of these, simulated collection age not decreasing in beta {nujc}; collection age decreasing but penalty not increasing {nur}")
for k, v in sorted(byl.items()): print(f"   {k[0]} {k[1]}: unimodal {100 * v[1] / v[0]:.0f}% of {v[0]}")
for jd, v in sorted(A.items(), reverse=True):
    print(f"configs with simulated collection age {'decreasing' if jd else 'NOT decreasing'} (tol 2%): {len(v)}; rule v4 regret {st.mean(x[0] for x in v):.2f}%, basic rule {st.mean(x[1] for x in v):.2f}%")
