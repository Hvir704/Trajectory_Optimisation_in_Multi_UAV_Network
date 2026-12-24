"""Post hoc on test 25 (24 Dec 2026): (1) is a loss on site caused by the fleet limit or by the ten-point screen? (2) Algorithm 2 without a fleet limit in every channel.
For each question and faded channel: loss (100 ln) of the best grid point with K <= K_A + 1 (limit), of Algorithm 2 with K <= K_A + 1 (limit + screen), of Algorithm 2 over all fleets with
10, 15, 20 and 30 points beyond the b = 0.9 line, and the rank that the model gives to the grid optimum.
  python twc/posthoc_t25.py > twc/posthoc_t25.txt      (rows in posthoc_t25_rows.csv)"""
import csv, math, os, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19, heldout22_effrate as t22, heldout25_price as h
from heldout23_layout import surface
from heldout24_upper import scr, tasks, am
MS = (10, 15, 20, 30)


def one(task):
    t19._setup(); key, cu, c = task; pl, lay, M, E, s, ga, Wt, gb, env = key; p, F = t22.fld(lay, M, E, s); JN = cu["N"]; top = max(q[1] for q in JN); KA = scr(JN, surface(p, F, c["N"], JN, Wt, ga, gb, env, None), top)[0][1]; out = []
    for w in t19.FADED:
        J = cu[w]; H = surface(p, F, c[w], J, Wt, ga, gb, env, t19.CH[w]); b = min(J.values()); L = lambda x: 100 * math.log(x / b); lim = min(KA + 1, top); o = am(J)
        rk = [q for q in sorted(H, key=lambda q: (H[q], q)) if q[0] != 0.9]; pk = scr(J, H, lim)[0]
        out.append([w, KA, o[0], o[1], pk[0], pk[1], L(min(v for q, v in J.items() if q[1] <= lim)), L(J[pk])] + [L(J[scr(J, H, top, m)[0]]) for m in MS] + [0 if o[0] == 0.9 else rk.index(o) + 1])
    return key, out


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); rows = []
    for x, P in h.PART.items():
        with Pool(2) as pool: res = pool.map(one, tasks(*t19.load_runs(P, h.f_(x + "_runs.csv"))), chunksize=1)
        for pl in t19.PLANNERS:
            R = [r for k, o in res if k[0] == pl for r in o]; A = np.array([r[6:12] for r in R]); by = {w: np.mean([r[8] for r in R if r[0] == w]) for w in t19.FADED}
            print(f"part {x} {pl:15s}: K <= K_A + 1: grid {A[:,0].mean():.3f} (max {A[:,0].max():.1f}), Algorithm 2 {A[:,1].mean():.3f} (max {A[:,1].max():.1f}); no limit, screen " + ", ".join(f"{m}: {A[:,2+i].mean():.3f} (max {A[:,2+i].max():.1f})" for i, m in enumerate(MS))
                  + f"; screen-10 by channel " + "/".join(f"{w} {v:.2f}" for w, v in by.items()) + f"; model rank of the optimum median {np.median([r[12] for r in R]):.0f}, max {max(r[12] for r in R)}", flush=True)
        rows += [list(k) + r for k, o in res for r in o]
    with open(os.path.join(HERE, "posthoc_t25_rows.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("planner layout M Emax seed ga Wt gb env channel KA opt_beta opt_K pick_beta pick_K grid_limit alg2_limit alg2_m10 alg2_m15 alg2_m20 alg2_m30 model_rank".split()); w.writerows(rows)
    print("largest losses of Algorithm 2 without a limit:")
    for r in sorted(rows, key=lambda r: -r[17])[:12]: print("   ", r[0], r[1], f"{r[3]/1e6:.2f} MJ seed {r[4]} g_a {r[5]:.0e} W {r[6]:.0e} g_b {r[7]:.0e} {r[8]} {r[9]}: optimum (beta {r[11]}, K {r[12]}), loss {r[17]:.1f} with 10 points, {r[18]:.1f} with 15, {r[19]:.1f} with 20; model rank {r[21]}")
