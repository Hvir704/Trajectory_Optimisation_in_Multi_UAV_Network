"""Post hoc (24 Dec 2026): what one more purchased UAV is worth, tests 19-24 (seen data).
v_w(Kb) = ln[min_{K<=Kb} V_w(K) / min_K V_w(K)], V_w(K) = simulated GS-side age in channel w with the best split on the grid. The value of the
UAV that raises the purchased fleet from Kb-1 to Kb is s = v_w(Kb-1) - v_w(Kb) (a relative age reduction, in 100 ln). K_N = fleet of the nominal optimum.
Price rho = the relative age increase that the owner accepts to save one UAV; purchase cost of a fleet Kb: rho*Kb + mean over the six faded channels of v_w(Kb).
  python twc/check_spare_value.py > twc/check_spare_value.txt"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19, heldout24_upper as h
from check_rate_reading import SRC
LA = ("real:metr_la", 151, 3.04e6)


def sources():
    PT = [(n, dict(t19.PART[p], **({"SEEDS": [s]} if s else {})), os.path.join(HERE, f)) for n, p, f, s in SRC]
    PT += [("t23", dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))}), os.path.join(HERE, "heldout23_runs.csv"))]
    return PT + [("t24" + x, P, h.f_(x + "_runs.csv")) for x, P in h.PART.items()]


def questions(PT):
    Q = []
    for name, P, path in PT:
        sim, _ = t19.load_runs(P, path)
        for k in sorted(sim["N"]):
            V = {}
            for w in t19.WORLDS:
                J = sim[w][k]; V[w] = {K: math.log(min(v for q, v in J.items() if q[1] == K)) for K in sorted({q[1] for q in J})}
            KN = min(V["N"], key=lambda K: (V["N"][K], K)); Q.append((name, k, KN, V))
    return Q


def vfun(L, Kb):
    a = [x for K, x in L.items() if K <= Kb]
    return 100 * (min(a) - min(L.values())) if a else np.nan


def stats(Q, title):
    S = {j: np.array([[vfun(V[w], KN + j - 1) - vfun(V[w], KN + j) for w in t19.FADED] for _, _, KN, V in Q]) for j in (-1, 0, 1, 2)}
    K = np.array([q[2] for q in Q]); up = np.array([100 * (min([x for k, x in V["N"].items() if k > KN], default=np.inf) - V["N"][KN]) for _, _, KN, V in Q])
    print(f"== {title}: {len(Q)} design questions, K_N {K.min()}-{K.max()} (mean {K.mean():.2f})")
    for j, nm in ((-1, "K_N-1 (second last)"), (0, "K_N   (last)"), (1, "K_N+1 (additional)"), (2, "K_N+2")):
        s = S[j]; ok = ~np.isnan(s); t = s[ok]
        e = np.nanmean(s, axis=1) / (100 * np.log((K + j) / np.maximum(K + j - 1, 1e-9))) if (K + j - 1).min() > 0 else np.full(len(K), np.nan)
        print(f"   value of UAV {nm:20s} mean {t.mean():6.2f}  median {np.median(t):6.2f}  max {t.max():5.1f}  (100 ln age); positive in {100*np.mean(t > 0):5.1f}% of the pairs; mean where positive {t[t > 0].mean() if (t > 0).any() else 0:5.2f}; "
              f"per 1% of fleet size: {np.nanmean(e):.4f}%")
    s = S[1].mean(1); wc = S[1].max(1)
    for lo, hi in ((0, 5), (5, 20), (20, 1e9)):
        m = (up >= lo) & (up < hi)
        if m.any(): print(f"   nominal margin above K_N {lo}-{hi if hi < 1e8 else ''}%: {m.sum():4d} questions; additional UAV worth {s[m].mean():.3f} on average over the channels (largest question mean {s[m].max():.2f}, largest single channel {wc[m].max():.1f})")
    return S, up


def convex(Q):
    bad = n = 0; worst = 0
    for _, _, KN, V in Q:
        Ks = sorted(V["N"]); a = [np.mean([vfun(V[w], K) for w in t19.FADED]) for K in Ks]; d = -np.diff(a)
        for x, y in zip(d, d[1:]): n += 1; bad += y > x + 1e-9; worst = max(worst, y - x)
    print(f"   decreasing returns of the channel mean of v (each UAV worth at most the one before): violated in {bad} of {n} steps, largest violation {worst:.2f}")


def prices(Q):
    print("   price rho (100 ln age per UAV): purchased fleet that minimises rho*Kb + mean v, relative to K_N; and excess cost of rules that see only nominal runs")
    for rho in (0.1, 0.25, 0.5, 1, 2, 5, 10):
        D = defaultdict(int); ex = defaultdict(list)
        for _, _, KN, V in Q:
            Ks = sorted(V["N"]); c = {K: rho * K + np.mean([vfun(V[w], K) for w in t19.FADED]) for K in Ks}; Kb = min(c, key=lambda K: (c[K], K)); D[Kb - KN] += 1
            n = {K: 100 * V["N"][K] + rho * K for K in Ks}; Kr = min(n, key=lambda K: (n[K], K)); nx = min(KN + 1, Ks[-1])
            upm = 100 * (min([x for k, x in V["N"].items() if k > KN], default=np.inf) - V["N"][KN]); uprho = min([n[k] for k in Ks if k > Kr], default=np.inf) - n[Kr]
            for nm, b in (("K_N", KN), ("K_N+1", nx), ("K_N+1 if margin<5", nx if upm < 5 else KN), ("K_N+1 if margin<20", nx if upm < 20 else KN), ("priced K_rho", Kr), ("K_rho+1 if priced margin<5", min(Kr + 1, Ks[-1]) if uprho < 5 else Kr)): ex[nm].append(c[b] - c[Kb])
        print(f"   rho {rho:5.2f}: best purchase - K_N: " + ", ".join(f"{d:+d}: {100*D[d]/len(Q):.0f}%" for d in sorted(D)) + "; excess cost " + "; ".join(f"{nm} {np.mean(x):.2f} (max {np.max(x):.1f})" for nm, x in ex.items()))


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); Q = questions(sources())
    for t, f in (("tests 19-24, all", lambda q: True), ("paper layout", lambda q: q[1][1] == "paper"), ("Chicago", lambda q: "chicago" in q[1][1]), ("Los Angeles 3.04 MJ", lambda q: "metr" in q[1][1] and q[1][3] < 4e6), ("Los Angeles 4.39 MJ", lambda q: "metr" in q[1][1] and q[1][3] > 4e6)):
        q = [x for x in Q if f(x)]; stats(q, t); convex(q); prices(q)
