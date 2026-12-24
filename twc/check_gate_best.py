"""Post hoc (24 Dec 2026), after test 25's two failures: the additional purchase judged by the BEST larger fleet instead of by K_N + 1 (the quantity in cor:upper).
Grid losses (100 ln) in the six faded channels, tests 19-25; K_N = fleet of the nominal optimum; m_best = min over K > K_N of the nominal margin, K_up its fleet.
Rules: K_N; K_N + 1; gate-1 (K_N + 1 if ITS margin < 5, registered in test 25); gate-best (K_up if m_best < 5).
  python twc/check_gate_best.py > twc/check_gate_best.txt"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19, heldout25_price as h
from check_spare_value import questions, sources, vfun

if __name__ == "__main__":
    print(__doc__.split("\n")[0]); Q = questions(sources() + [("t25" + x, P, h.f_(x + "_runs.csv")) for x, P in h.PART.items()]); A = []
    for name, k, KN, V in Q:
        N = V["N"]; big = {K: 100 * (N[K] - N[KN]) for K in N if K > KN}; Ku = min(big, key=lambda K: (big[K], K)); m1 = big[KN + 1]; mb = big[Ku]; v = lambda K: [vfun(V[w], K) for w in t19.FADED]
        lims = (KN, KN + 1, KN + 1 if m1 < 5 else KN, Ku if mb < 5 else KN); worth = np.subtract(v(KN - 1), v(KN)) if KN - 1 in N else [np.nan] * 6
        A.append((name, k, mb, Ku - KN, m1, lims, [v(K) for K in lims], worth, [min(V[w], key=lambda K: (V[w][K], K)) - KN for w in t19.FADED]))
    grp = [("tests 19-24", lambda a: not a[0].startswith("t25")), ("test 25", lambda a: a[0].startswith("t25"))] + [("test 25 " + x + " " + pl, lambda a, x=x, pl=pl: a[0] == "t25" + x and a[1][0] == pl) for x in h.PART for pl in t19.PLANNERS] + [("tests 19-25", lambda a: True)]
    for t, f in grp:
        S = [a for a in A if f(a)]; L = np.array([a[6] for a in S]); n = np.array([[x - a[5][0] for x in a[5]] for a in S])
        print(f"{t}: {len(S)} questions; loss mean (max), UAVs bought beyond K_N on average: " + "; ".join(f"{nm} {L[:,i].mean():.3f} ({L[:,i].max():.1f}), {n[:,i].mean():.2f}" for i, nm in enumerate(("K_N", "K_N + 1", "gate-1", "gate-best"))))
    for t, f in grp[:2] + grp[-1:]:
        S = [a for a in A if f(a)]; w1 = np.array([np.subtract(a[6][0], a[6][1]) for a in S]); w0 = np.array([a[7] for a in S])
        print(f"{t}: last UAV of K_N worth {np.nanmean(w0):.2f}, one more {w1.mean():.3f} (max {w1.max():.1f}); a larger fleet is best in {100*np.mean([[x > 0 for x in a[8]] for a in S]):.1f}% of the pairs, a smaller one in {100*np.mean([[x < 0 for x in a[8]] for a in S]):.1f}%")
        for lo, hi in ((0, 5), (5, 20), (20, 1e9)):
            q = [a for a in S if lo <= a[2] < hi]
            if q: u = np.array([[x > 0 for x in a[8]] for a in q]); l = np.array([a[6][0] for a in q]); print(f"   best larger fleet {lo}-{hi if hi < 1e8 else ''}% worse in the nominal channel: {len(q)} questions, {u.size} pairs; a larger fleet wanted in {u.sum()} ({100*u.mean():.1f}%); loss of K_N {l.mean():.3f} (max {l.max():.1f})")
    b = [a for a in A if a[2] < 5]; print(f"m_best < 5 in {len(b)} questions; the best larger fleet is K_N + " + str({d: sum(a[3] == d for a in b) for d in sorted({a[3] for a in b})}))
