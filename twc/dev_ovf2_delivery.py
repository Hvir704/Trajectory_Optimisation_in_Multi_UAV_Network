"""Development (seen data, tests 3-4): the delivery design with the backlog-aware collection surrogate (ovf2) in place
of ovf. J'(beta, K) = J_collect_ovf2 + R_hat (R_hat = J_hat - J_collect_hat from the registered surfaces).
Reports design regret on the simulated delivered-age surfaces: D3' = argmin J' ; D2' = beta of D3', K by simulated
collection age. Writes twc/dev_ovf2_surface.csv (cached)."""
import csv, os, sys
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout3_delivery as h3, heldout4_delivery as h4
OUT = os.path.join(HERE, "dev_ovf2_surface.csv")

def curve(a):
    pl, lay, M, E, s, Wt, beta = a
    from theory_v3 import field
    from surrogate_c4_ovf2 import c4_curve_ovf2
    p, F = field(lay, M, E, 12600.0, s)
    cu = c4_curve_ovf2(p, F, "fixed", h3.c1_of(Wt, beta), 100.0, planner=pl, key=(lay, M, E, 12600.0, s))
    return [(pl, lay, M, s, Wt, beta, K, v[0]) for K, v in cu.items()]

if __name__ == "__main__":
    if not os.path.exists(OUT):
        jobs = [("cyc", lay, M, E, s, Wt, b) for lay, M, E in h3.CELLS for s in h3.SEEDS for Wt in h3.WTS for b in h3.BETAS]
        jobs += [(pl, lay, M, E, s, Wt, b) for pl in h4.PLANNERS for lay, M, E in h4.CELLS for s in h4.SEEDS
                 for Wt in h4.WTS for b in h4.BETAS]
        with Pool(2) as pool, open(OUT, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["planner", "layout", "M", "seed", "Wt", "beta", "K", "J_collect_ovf2"])
            for i, rows in enumerate(pool.imap_unordered(curve, jobs)):
                for r in rows: w.writerow(r)
                if i % 100 == 0: print(i, len(jobs), flush=True)
    J2 = {}
    for r in csv.DictReader(open(OUT)):
        J2[(r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["beta"]), int(r["K"]))] = float(r["J_collect_ovf2"])
    for test, mod in ((3, h3), (4, h4)):
        sim, col = mod.load_runs(); R = defaultdict(dict); Jh = defaultdict(dict)
        for r in csv.DictReader(open(mod.SURF)):
            pl = r.get("planner", "cyc"); k = (pl, r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))
            q = (float(r["beta"]), int(r["K"])); R[k][q] = float(r["J_hat"]) - float(r["J_collect_hat"]); Jh[k][q] = float(r["J_hat"])
        res = defaultdict(lambda: defaultdict(list))
        for key, cu in sim.items():
            k6 = (("cyc",) + key) if test == 3 else key
            c = col[key[:4] if test == 3 else key[:5]]; best = min(cu.values())
            Jp = {q: J2[k6[:5] + q] + R[k6][q] for q in R[k6] if k6[:5] + q in J2 and q in cu}
            if not Jp: continue
            q3 = min(Jp, key=Jp.get); bh = q3[0]
            k2 = min((k for b, k in c if b == bh), key=lambda k: c[(bh, k)])
            q0 = min(Jh[k6], key=Jh[k6].get)
            res[k6[0]]["D3 (ovf, registered)"].append(cu[q0] / best - 1)
            res[k6[0]]["D3' (ovf2)"].append(cu[q3] / best - 1); res[k6[0]]["D2' (ovf2 beta)"].append(cu[(bh, k2)] / best - 1)
        for pl, d in res.items():
            print(f"test {test} {pl}: " + "  ".join(f"{n} {np.mean(v) * 100:+.1f}% (max {np.max(v) * 100:+.1f}%)" for n, v in d.items()))
