"""Post hoc (22 Dec 2026): are the fleet moves of tests 18-21 channel effects or single-run variation? (DELIVERY_THEORY 10an)
Test 18 has two independent shadowing realisations of ONE channel (F, rep1 and rep2) on every grid point, and N. At each
(instance, split): does the collection-optimal fleet differ between N and F(rep1), N and F(rep2), and F(rep1) and
F(rep2)? If channel changes caused the moves, rep1-rep2 would agree and both would differ from N. Also the relative
change between fleets, |[ln J_w(K)/J_w'(K)] - [ln J_w(K0)/J_w'(K0)]| at K0 = the optimum of the first world, and its
correlation between (N -> rep1) and (N -> rep2): the part that repeats is the channel's, the rest is the realisation's.
With d1 = c + e1 - e0, d2 = c + e2 - e0 (c channel, e_i independent single-run terms), cov(d1, d2) = var c + var e0 and
var(d1 - d2) = var e1 + var e2.
  python twc/check_fleet_noise.py > twc/check_fleet_noise.txt"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout18_fading as h18


def main():
    print(__doc__.split("\n")[0]); G = defaultdict(list); D = defaultdict(list)
    for part in ("a", "b"):
        P = h18.PART[part]
        _, c1 = h18.load_runs(P, h18.files(part)[0]); _, c2 = h18.load_runs(P, os.path.join(HERE, f"heldout18{part}_runs_Frep2.csv"))
        for inst in sorted(c1["N"]):
            N, F1, F2 = c1["N"][inst], c1["F"][inst], c2["F"].get(inst, {})
            for b in sorted({x[0] for x in N}):
                Ks = sorted(k for bb, k in N if bb == b)
                if len(Ks) < 3 or not all((b, K) in F1 and (b, K) in F2 for K in Ks): continue
                o = lambda J: min(Ks, key=lambda K: (J[(b, K)], K))
                k0, k1, k2 = o(N), o(F1), o(F2); g = (inst[1], inst[0])
                near = [K for K in Ks if N[(b, K)] <= 1.5 * N[(b, k0)] and K != k0]
                mm = min(math.log(N[(b, K)] / N[(b, k0)]) for K in Ks if K != k0)
                G[g].append((k0 != k1, k0 != k2, k1 != k2, mm, k1 == k2 and k1 != k0, F1[(b, k0)] / F1[(b, k1)] - 1, F1[(b, k2)] / F1[(b, k1)] - 1))
                for K in near:
                    d = lambda A, B: math.log(A[(b, K)] / B[(b, K)]) - math.log(A[(b, k0)] / B[(b, k0)])
                    D[g].append((d(F1, N), d(F2, N), d(F1, F2)))
    print("layout, planner: cases; optimal fleet differs N vs F1 / N vs F2 / F1 vs F2; both realisations agree on a fleet other than N's;")
    print("   cost in F1 of N's fleet / of F2's fleet; std of the relative change between fleets N->F1, F1->F2; share of var(N->F) that repeats")
    for g in sorted(G):
        a = np.array(G[g], float); d = np.array(D[g]); cov = np.cov(d[:, 0], d[:, 1])[0, 1]; v = d[:, :2].var()
        print(f"  {g[0]:17s} {g[1]:15s} {len(a):4d}: {100*a[:,0].mean():5.1f}% / {100*a[:,1].mean():5.1f}% / {100*a[:,2].mean():5.1f}%; agree on another "
              f"fleet {100*a[:,4].mean():5.1f}%; cost {100*a[:,5].mean():.2f}% / {100*a[:,6].mean():.2f}%; std {100*d[:,0].std():.2f}%, {100*d[:,2].std():.2f}%; "
              f"repeating share {cov/v:.2f}; median smallest margin {100*np.median(a[:,3]):.1f}%")


if __name__ == "__main__":
    main()
