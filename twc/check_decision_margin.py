"""Post hoc (22 Dec 2026): one identity for both decisions - which of fleet and split survives a channel change (10an).
For any positive objectives J_N, J_w on a finite set X, x_N = argmin J_N, margin m(x) = ln J_N(x)/J_N(x_N) >= 0, channel
effect d(x) = ln J_w(x)/J_N(x):   ln J_w(x_N)/min J_w = max_x [d(x_N) - d(x) - m(x)]^+ <= max_x [d(x_N) - d(x)].
A channel that raises the age of every candidate by the same factor costs nothing; only the unevenness of the effect counts,
and only beyond the margin. Apply it to the GS-side age with the other decision re-optimised:
  fleet: V(K) = min_beta J(beta, K);     split: U(beta) = min_K J(beta, K).
Tests 19-21 (seen data; every grid point in every channel): level d(x_N), one-sided unevenness max_x [d(x_N) - d(x)] over the
candidates whose margin is below 50%, and over the neighbours of x_N, the neighbours' margin, and the loss, per decision.
  python twc/check_decision_margin.py > twc/check_decision_margin.txt"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
from check_fleet_margin import SOURCES


def main():
    print(__doc__.split("\n")[0]); D = defaultdict(list); err = 0; W = defaultdict(list)
    for name, part, path, seed in SOURCES:
        P = dict(t19.PART[part])
        if seed: P["SEEDS"] = [seed]
        sim, _ = t19.load_runs(P, os.path.join(HERE, path))
        for key in sorted(sim["N"]):
            if not all(key in sim[w] and len(sim[w][key]) == len(sim["N"][key]) for w in t19.WORLDS): continue
            for dec, ax in (("fleet", 1), ("split", 0)):
                X = sorted({q[ax] for q in sim["N"][key]})
                val = {w: {x: min(v for q, v in sim[w][key].items() if q[ax] == x) for x in X} for w in t19.WORLDS}
                N = val["N"]; xN = min(X, key=lambda x: (N[x], x)); i = X.index(xN); nb = [X[j] for j in (i - 1, i + 1) if 0 <= j < len(X)]
                m = {x: math.log(N[x] / N[xN]) for x in X}
                for w in t19.FADED:
                    J = val[w]; d = {x: math.log(J[x] / N[x]) for x in X}
                    loss = math.log(J[xN] / min(J.values())); err = max(err, abs(loss - max(0, max(d[xN] - d[x] - m[x] for x in X))))
                    near = [x for x in X if x != xN and m[x] < math.log(1.5)]
                    u = max([0.0] + [d[xN] - d[x] for x in near]); un = max([0.0] + [d[xN] - d[x] for x in nb])
                    # step-free version: parabola through x_N and its two neighbours (ln K, or beta), slope of d there: g^2/(2 H)
                    cont = float("nan")
                    if len(nb) == 2:
                        t = [math.log(x) if dec == "fleet" else x for x in (nb[0], xN, nb[1])]
                        c2 = np.polyfit(t, [m[nb[0]], 0.0, m[nb[1]]], 2)[0]; g = np.polyfit(t, [d[nb[0]], d[xN], d[nb[1]]], 1)[0]
                        if c2 > 0: cont = g * g / (4 * c2)
                    r = (d[xN], u, un, min(m[x] for x in nb), loss, float(min(X, key=lambda x: (J[x], x)) != xN), cont)
                    D[(part, key[0], dec)].append(r); W[(w, dec)].append(r)
    print(f"identity: max |loss - max(d(x_N) - d(x) - m(x))^+| = {err:.1e}")
    print("medians in % (log units): level = how much the channel raises the age at x_N; unevenness = max over candidates within 50% / over the")
    print("neighbours; margin = smallest neighbour margin; loss mean / 95th pct / max")
    for T, lab in ((D, "part planner decision"), (W, "channel decision")):
        print(" ", lab)
        for k in sorted(T):
            a = np.array(T[k]) * 100
            print(f"   {' '.join(k):28s} {len(a):5d}: level {np.median(a[:,0]):6.2f}; unevenness {np.median(a[:,1]):5.2f} / {np.median(a[:,2]):5.2f}; margin {np.median(a[:,3]):5.2f}; "
                  f"optimum moves {a[:,5].mean():5.1f}%; loss {a[:,4].mean():5.2f} / {np.percentile(a[:,4],95):5.2f} / {a[:,4].max():5.2f}")
    for dec in ("fleet", "split"):
        a = np.array([r for k, v in D.items() if k[2] == dec for r in v])
        print(f"  all {dec}: level median {100*np.median(a[:,0]):.2f}%, neighbour unevenness median {100*np.median(a[:,2]):.2f}%, neighbour margin median "
              f"{100*np.median(a[:,3]):.2f}%, ratio unevenness/margin median {np.median(a[:,2]/np.maximum(a[:,3],1e-9)):.2f}, loss mean {100*a[:,4].mean():.2f}%")
    rule(D)


def rule(D):
    print("\nstep-free second-order loss g^2/(2H) from a local parabola (interior optima), against the loss on the grid")
    for dec in ("fleet", "split"):
        a = np.array([r for k, v in D.items() if k[2] == dec for r in v]); c = a[~np.isnan(a[:, 6])]
        print(f"   {dec}: {len(c)} of {len(a)} pairs; step-free median {100*np.median(c[:,6]):.2f}%, mean {100*c[:,6].mean():.2f}%, 90th pct {100*np.percentile(c[:,6],90):.2f}%; "
              f"grid loss of the same pairs mean {100*c[:,4].mean():.2f}%")
    print("\nnominal margin as an advance test of a blind fleet: pairs by smallest neighbour margin (known from nominal runs only)")
    for part in ("a", "b", "ab"):
        a = np.array([r for k, v in D.items() if k[2] == "fleet" and k[0] in part for r in v])
        for lo, hi in ((0, .02), (.02, .05), (.05, .10), (.10, .20), (.20, 9)):
            q = a[(a[:, 3] >= lo) & (a[:, 3] < hi)]
            if len(q): print(f"   part {part:2s} margin {100*lo:.0f}-{100*min(hi, 1):.0f}%: {len(q):5d} pairs; fleet moves {100*q[:,5].mean():5.1f}%; loss mean {100*q[:,4].mean():.2f}%, "
                             f"95th pct {100*np.percentile(q[:,4],95):.2f}%, max {100*q[:,4].max():.2f}%")


if __name__ == "__main__":
    main()
