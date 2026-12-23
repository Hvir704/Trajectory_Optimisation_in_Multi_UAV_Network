"""Post hoc (24 Dec 2026): the nominal margin of one UAV more as an advance test for the upper-limit rule. The 5% threshold was read off test 24 (posthoc_t24.txt);
here it is applied to tests 19-23, whose runs played no part in choosing it (but are seen data). Limit = nominal optimum's fleet K_N; upward margin = ln of the best nominal
age with K > K_N over that at K_N. Loss on the grid: best (K <= limit, split) in the channel against the channel's optimum.
Rule "spare if needed": limit K_N where the upward margin is >= 5%, else K_N + 1.
  python twc/check_upward_margin.py > twc/check_upward_margin.txt"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19, heldout24_upper as h
from check_rate_reading import SRC
LA = ("real:metr_la", 151, 3.04e6)


def main():
    print(__doc__.split("\n")[0]); A = []
    PT = [(n, dict(t19.PART[p], **({"SEEDS": [s]} if s else {})), os.path.join(HERE, f)) for n, p, f, s in SRC] + [("t23", dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))}), os.path.join(HERE, "heldout23_runs.csv"))]
    PT += [("t24 " + x, P, h.f_(x + "_runs.csv")) for x, P in h.PART.items()]
    for name, P, path in PT:
        sim, _ = t19.load_runs(P, path)
        for k, JN in sim["N"].items():
            KN = min(JN, key=lambda q: (JN[q], q))[1]; V = {K: min(v for q, v in JN.items() if q[1] == K) for K in {q[1] for q in JN}}; up = [v for K, v in V.items() if K > KN]
            if not up: continue
            mg = 100 * math.log(min(up) / V[KN])
            for w in t19.FADED:
                J = sim[w][k]; b = min(J.values()); g = lambda c: 100 * (min(v for q, v in J.items() if q[1] <= c) / b - 1); A.append(("24" if "t24" in name else "19-23", name, k[1], k[0], mg, min(J, key=lambda q: (J[q], q))[1] - KN, g(KN), g(KN + 1)))
    for T in ("19-23", "24"):
        S = [a for a in A if a[0] == T]; print(f"== tests {T}: {len(S)} pairs" + (" (the threshold was read off these)" if T == "24" else ""))
        for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 1e9)):
            q = [a for a in S if lo <= a[4] < hi]
            if q: L = np.array([a[6] for a in q]); print(f"   upward margin {lo}-{hi if hi < 1e8 else ''}%: n {len(q):5d}; larger fleet wanted {sum(a[5] > 0 for a in q)} times ({100*np.mean([a[5] > 0 for a in q]):.1f}%); loss of the limit K_N mean {L.mean():.2f}%, max {L.max():.1f}%")
        hi = [a for a in S if a[4] >= 5]; lo = [a for a in S if a[4] < 5]; r = np.array([a[6] for a in hi] + [a[7] for a in lo]); L = np.array([a[6] for a in S]); sp = np.array([a[7] for a in S])
        print(f"   margin >= 5%: larger fleet wanted {sum(a[5] > 0 for a in hi)} of {len(hi)}, loss mean {np.mean([a[6] for a in hi]):.3f}% max {max(a[6] for a in hi):.1f}%;  < 5%: {sum(a[5] > 0 for a in lo)} of {len(lo)}, loss mean {np.mean([a[6] for a in lo]):.2f}% max {max(a[6] for a in lo):.1f}%")
        print(f"   always the limit K_N {L.mean():.3f}% (max {L.max():.1f}); always one spare {sp.mean():.3f}% (max {sp.max():.1f}); spare if needed {r.mean():.3f}% (max {r.max():.1f}), spare bought in {100*len(lo)/len(S):.0f}% of the pairs")
    print("larger fleet wanted although the upward margin is >= 5%, by test and layout: " + str({(n, l, pl): sum(a[5] > 0 for a in A if a[1:4] == (n, l, pl) and a[4] >= 5) for n, l, pl in sorted({a[1:4] for a in A if a[5] > 0 and a[4] >= 5})}))


if __name__ == "__main__": main()
