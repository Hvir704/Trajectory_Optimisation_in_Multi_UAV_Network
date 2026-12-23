"""Post hoc on test 24 (24 Dec 2026): where the upper-limit rule loses. Loss of the rule with K <= K_A and K <= K_A + 1 against the nominal margin of one UAV more
(known before deployment), against K_A - K_reach, and split into: a larger fleet was wanted (the limit binds) or the ten-point screen missed the best point.
  python twc/posthoc_t24.py > twc/posthoc_t24.txt"""
import csv, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19, heldout24_upper as h


def main():
    print(__doc__.split("\n")[0]); C = {}
    for r in csv.DictReader(open(h.f_("choices.csv"))): C[(r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]), float(r["gb"]), r["env"])] = r
    A = []
    for x, reach in (("u1", 4), ("u2", 6)):
        sim, _ = t19.load_runs(h.PART[x], h.f_(x + "_runs.csv"))
        for k, JN in sim["N"].items():
            r = C[k]; KA, KN = int(r["KA"]), int(r["KN"]); V = {K: min(v for q, v in JN.items() if q[1] == K) for K in {q[1] for q in JN}}; mg = 100 * math.log(min(v for K, v in V.items() if K > KA) / V[KA])
            for w in t19.FADED:
                J = sim[w][k]; b = min(J.values()); g = lambda c: 100 * (min(v for q, v in J.items() if q[1] <= c) / b - 1)
                A.append((x, k[0], KA - reach, mg, 100 * float(r["cap_" + w]), 100 * float(r["spare_" + w]), 100 * float(r["fixed_" + w]), int(r["Kw_" + w]) - KA, g(KA), g(KA + 1), k[5], k[6], KA != KN))
    f = lambda i, m: np.array([a[i] for a in A if m(a)], float)
    def line(t, m):
        n = len(f(4, m))
        if n: print(f"   {t:44s} n {n:5d}: limit {f(4,m).mean():.2f}% (max {f(4,m).max():.1f}; grid {f(8,m).mean():.2f}); with a spare {f(5,m).mean():.2f}% (max {f(5,m).max():.1f}; grid {f(9,m).mean():.2f}); fixed {f(6,m).mean():.2f}%; larger fleet wanted by one {100*(f(7,m)==1).mean():.1f}%, by two or more {100*(f(7,m)>1).mean():.1f}%")
    for x in ("u1", "u2"):
        for pl in t19.PLANNERS:
            print(f"== {x} {pl}"); line("all", lambda a: a[:2] == (x, pl))
            for d in sorted({a[2] for a in A if a[:2] == (x, pl)}): line(f"K_A - K_reach = {d}", lambda a: a[:2] == (x, pl) and a[2] == d)
            for ga in (1e7, 1e8, 1e9): line(f"g_a {ga:.0e}", lambda a: a[:2] == (x, pl) and a[10] == ga)
            line("K_A differs from the nominal optimum's fleet", lambda a: a[:2] == (x, pl) and a[12])
    print("== both parts, by the nominal margin of the best larger fleet")
    for lo, hi in ((-99, 2), (2, 5), (5, 10), (10, 20), (20, 999)): line(f"margin {lo if lo > -9 else '<'}-{hi}%", lambda a: lo <= a[3] < hi)


if __name__ == "__main__": main()
