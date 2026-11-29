"""Probe 7b analysis: joint (K, beta) design under age at the ground station, vs a collection-age (TVT-style) design.
beta = access share of the total band Wt (recovered from C1 and Wt). Usage: python twc/analyse_probe7b.py twc/probe7b_runs.csv"""
import csv, math, sys
from collections import defaultdict
import numpy as np

GA = 1e9
rows = list(csv.DictReader(open(sys.argv[1])))
coll = defaultdict(dict); rel = defaultdict(dict)
for r in rows:
    inst = (r["layout"], r["M"], r["seed"]); C1 = float(r["C1"]); K = int(r["K"])
    if r["mode"] == "collect": coll[inst][(C1, K)] = float(r["J_del"])
    if r["mode"] == "relay":
        Wb = float(r["Wb"]); gb = round(10 ** (float(r["snr1km_db"]) / 10) * Wb, -5)
        # recover Wt from C1 and Wb: C1 = (Wt - Wb) log2(1 + GA / (Wt - Wb))
        rel[(inst, gb)][(C1, Wb, K)] = float(r["J_del"])
for gb in sorted({k[1] for k in rel}):
    for Wt_guess in (2e5, 1e6):
        out = []
        for (inst, g), cu in rel.items():
            if g != gb: continue
            pts = {}
            for (C1, Wb, K), J in cu.items():
                Wa = None
                Wt = None
                if Wt_guess > Wb and abs((Wt_guess - Wb) * math.log2(1 + GA / (Wt_guess - Wb)) - C1) / C1 < 1e-3: Wt = Wt_guess
                if Wt is None: continue
                beta = round((Wt - Wb) / Wt, 3)
                pts[(beta, K)] = (J, coll[inst][(C1, K)])
            if not pts: continue
            betas = sorted({b for b, _ in pts})
            if len(betas) < 6: continue                       # incomplete sweep
            kj = min(pts, key=lambda q: pts[q][0])            # joint optimum on delivered age
            kt = min(pts, key=lambda q: pts[q][1])            # TVT-style: collection age only
            # TVT-style with beta fixed at the largest access share, K by collection age
            bmax = max(betas); ks = [q for q in pts if q[0] == bmax]; kt2 = min(ks, key=lambda q: pts[q][1])
            # joint-optimal beta, K chosen by collection age
            kb = [q for q in pts if q[0] == kj[0]]; kt3 = min(kb, key=lambda q: pts[q][1])
            out.append((inst, kj, pts[kj][0], kt, pts[kt][0], kt2, pts[kt2][0], kt3, pts[kt3][0], betas))
        if not out: continue
        print(f"\n== Wt {Wt_guess / 1e3:.0f} kHz, backhaul received power / N0 at 1 km {gb:.0e} Hz: {len(out)} instances")
        bj = [o[1][0] for o in out]
        print(f"   joint-optimal beta: {sorted(bj)}  (interior = not the smallest or largest swept: "
              f"{sum(1 for o in out if min(o[9]) < o[1][0] < max(o[9]))}/{len(out)})")
        for name, i in (("collection-age design (beta, K)", 3), ("beta = max, K by collection age", 5),
                        ("beta joint, K by collection age", 7)):
            reg = np.array([o[i + 1] / o[2] - 1 for o in out]); dk = np.array([o[i][1] - o[1][1] for o in out])
            print(f"   {name}: regret on delivered age mean {reg.mean() * 100:+.1f}% median {np.median(reg) * 100:+.1f}% "
                  f"max {reg.max() * 100:+.1f}%; K - K*_joint median {np.median(dk):+.0f} ({dk.min():+d}..{dk.max():+d})")
        for o in sorted(out):
            print(f"      {o[0]}: joint (beta {o[1][0]}, K {o[1][1]}) J {o[2]:.3g} | collection design (beta {o[3][0]}, K {o[3][1]}) "
                  f"x{o[4] / o[2]:.2f}")
