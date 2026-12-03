# Written by independent check E3 (2 Dec 2026), committed unchanged.
"""E3 own recomputation of the 272-instance figures and Table I from results_v2/report/assembled/grid_final.csv.
usage: python table1_check.py REPO
"""
import sys, os, csv, json, math, collections
REPO = sys.argv[1]; os.chdir(REPO)
import numpy as np
A = "results_v2/report/assembled/"
d = collections.defaultdict(dict)
for r in csv.DictReader(open(A + "grid_final.csv")):
    d[(r["layout"], int(r["M"]), float(r["Emax"]), float(r["L"]), int(r["seed"]))][int(r["K"])] = r
V = {eval(k): v for k, v in json.load(open("results_v2/report/verdicts_global.json")).items()}
ex = w1 = n = 0; rows = []; lsweep = collections.defaultdict(list)
for k, byK in d.items():
    kr = int(byK[min(byK)]["K_ref"]) if byK[min(byK)].get("K_ref") else min(byK)
    r0 = byK[kr]; K0 = math.floor(float(r0["K_reach_i"])); kc = float(r0["K_commute_i"])
    ell = min(K0, round(kc)); J = {K: float(v["J"]) for K, v in byK.items()}; Ks = min(J, key=J.get)
    n += 1; ex += ell == Ks; w1 += abs(ell - Ks) <= 1
    reg = J[ell] / J[Ks] - 1
    if k[3] != 12600: lsweep[k[3]].append((Ks, ell)); continue
    reach_bound = K0 <= round(kc)
    grp = "ring" if not reach_bound else ("pass" if V.get(k[:3] + (k[4],)) else "flag")
    rows.append((grp, reg, k))
print(f"n={n} exact {ex/n:.3f} within-one {w1/n:.3f} ({w1})")
for L, v in sorted(lsweep.items()):
    print(f"L={L:.0f}: mean argmin {np.mean([a for a,_ in v]):.2f} mean ell {np.mean([b for _,b in v]):.2f} "
          f"all within one {all(abs(a-b)<=1 for a,b in v)}")
def nr(x, q): x = np.sort(x); return x[max(0, math.ceil(q * len(x)) - 1)]
for g in ("pass", "flag", "ring"):
    x = np.array([r for gg, r, _ in rows if gg == g]) * 100
    print(f"{g:5s} n={len(x)} median {np.median(x):.1f} p90 {nr(x,.9):.1f} max {x.max():.1f} <5% {np.mean(x<5)*100:.0f}")
fl = [(r, k) for g, r, k in rows if g == "flag"]
print("flagged clustered", sum(1 for _, k in fl if k[0]=="paper"), "p90", round(nr(np.array([r for r,k in fl if k[0]=="paper"])*100,.9),1),
      "flagged core", sum(1 for _, k in fl if k[0]=="core"), "median", round(np.median([r for r,k in fl if k[0]=="core"])*100,1))
