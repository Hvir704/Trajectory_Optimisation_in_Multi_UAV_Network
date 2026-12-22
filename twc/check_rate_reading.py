"""Post hoc (23 Dec 2026): collection age as a function of the access rate alone (DELIVERY_THEORY 10aq).
Assumption (R): at each fleet size K, J_c = J(K, u), u = 1/C_1 (hover time per bit), with J(K, .) increasing and convex. kappa0/f with a
fixed kappa0 is one case. Consequences tested here on tests 19-22 (seen data; seeds 250-261):
 1. (R) itself, on the nominal runs: does J_c collapse on u across bands and link budgets, and is it monotone and convex in u?
 2. Rate reading: J_c in channel w at (b, K) = nominal J_c(K, .) read at u_w(b) = 1/C1_eff(w, b W_t). Convex piecewise-linear fit to the
    nominal runs of the SAME question (its ten splits, "own") or of all bands and budgets of the instance ("pooled"). No new simulation.
    Design = argmin of that curve + nominal delivery penalty; regret in the channel, against the nominal design and test 22's.
 3. Direction: if u_w - u >= 0 is nonincreasing in b, access fading alone can only raise the optimal split.
  python twc/check_rate_reading.py > twc/check_rate_reading.txt"""
import math, os, sys, csv
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as t19, channel_params as cp
from check_fleet_margin import SOURCES
SRC = SOURCES + [("t22", "a", "heldout22a_runs.csv", 260), ("t22", "b", "heldout22b_runs.csv", 261)]


def convex_fit(u, y):
    """least-squares nondecreasing convex fit of ln-weighted J at the points u (nonnegative least squares on hinges); returns predictor"""
    from scipy.optimize import nnls
    o = np.argsort(u); u, y = np.asarray(u)[o], np.asarray(y)[o]; k = np.unique(u); s = k[-1] if k[-1] > 0 else 1.0
    B = lambda x: np.column_stack([np.ones(len(x)), np.asarray(x) / s] + [np.maximum(np.asarray(x) - q, 0) / s for q in k[1:-1]])
    w = 1 / y; A = B(u) * w[:, None]; c, _ = nnls(A, y * w, maxiter=20000)
    return lambda x: B(np.atleast_1d(np.asarray(x, float))) @ c


def main():
    t19._setup(); from theory_v3 import field
    print(__doc__.split("\n")[0]); CUR = defaultdict(list); RES = defaultdict(list); COR = defaultdict(list); DIR = defaultdict(list); COND = []; FC = {}; U = {}
    LOC = defaultdict(list)
    for name, part, path, seed in SRC:
        P = dict(t19.PART[part])
        if seed: P["SEEDS"] = [seed]
        sim, col = t19.load_runs(P, os.path.join(HERE, path))
        for pl in t19.PLANNERS:
            I = [i for i in col["N"] if i[0] == pl]; lay, M, E, s = I[0][1:5]
            if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, t19.side(lay), s)
            p, F = FC[(lay, M, E, s)]
            def uw(w, Wa, ga, K):
                k = (w, round(Wa, 1), ga, K if w == "IU" else 0, s, lay)
                if k not in U: U[k] = 1 / (Wa * math.log2(1 + ga / Wa) if w == "N" else cp.c1_model(t19.CH[w], Wa, ga, p, F, K))
                return U[k]
            pts = defaultdict(dict)
            for i in I:
                for (b, K), v in col["N"][i].items(): pts[K][(round(b * i[6], 1), i[5])] = (uw("N", b * i[6], i[5], K), v)
            pool = {}
            for K, d in pts.items():
                a = np.array(list(d.values())); f = convex_fit(a[:, 0], a[:, 1]); pool[K] = f; r = np.log(a[:, 1] / f(a[:, 0]))
                CUR[(part, pl)].append((r.std(), np.log(a[:, 1]).std(), np.corrcoef(np.argsort(np.argsort(a[:, 0])), np.argsort(np.argsort(a[:, 1])))[0, 1]))
            own = {}
            for i in I:
                for K in {q[1] for q in col["N"][i]}:
                    q = sorted(x for x in col["N"][i] if x[1] == K); own[(i, K)] = convex_fit([uw("N", b * i[6], i[5], K) for b, _ in q], [col["N"][i][x] for x in q])
            for w in t19.FADED:
                X = {}; pred = {}
                for i in I:
                    for (b, K), v in col["N"][i].items():
                        u1 = uw(w, b * i[6], i[5], K); u0 = uw("N", b * i[6], i[5], K)
                        po, pp = float(own[(i, K)](u1)[0]), float(pool[K](u1)[0]); so, sp = float(own[(i, K)](u0)[0]), float(pool[K](u0)[0])
                        pred[(i, b, K)] = (v * po / so, v * pp / sp); X[(round(b * i[6], 1), i[5], K)] = (math.log(col[w][i][(b, K)] / v), math.log(po / so), math.log(pp / sp))
                    bs = sorted({q[0] for q in col["N"][i]}); K = sorted({q[1] for q in col["N"][i]})[0]
                    d = [uw(w, b * i[6], i[5], K) - uw("N", b * i[6], i[5], K) for b in bs]; COND.append((w, min(d) >= 0, all(y <= x * (1 + 1e-9) for x, y in zip(d, d[1:]))))
                x = np.array(list(X.values())); COR[(part, pl, w)].append((np.corrcoef(x[:, 0], x[:, 1])[0, 1], np.corrcoef(x[:, 0], x[:, 2])[0, 1]))
                for k in (k for k in sim["N"] if k[0] == pl):
                    i = k[:7]; JN, J, cN = sim["N"][k], sim[w][k], col["N"][i]; best = min(J.values()); pick = lambda S: min(S, key=lambda q: (S[q], q)); qN, qW = pick(JN), pick(J)
                    qo = pick({q: pred[(i,) + q][0] + JN[q] - cN[q] for q in JN}); qp = pick({q: pred[(i,) + q][1] + JN[q] - cN[q] for q in JN})
                    qs = min((b for b, K in JN if K == qN[1]), key=lambda b: (pred[(i, b, qN[1])][0] + JN[(b, qN[1])] - cN[(b, qN[1])], b))
                    RES[(name == "t22", part, pl)].append((J[qN] / best - 1, J[qo] / best - 1, J[qp] / best - 1, J[(qs, qN[1])] / best - 1, w))
                    for K in {q[1] for q in JN}:
                        bs = [b for b, kk in JN if kk == K]; g = lambda S: min(bs, key=lambda b: (S[(b, K)], b)); b0, b1 = g(JN), g(J)
                        DIR[(part, pl)].append((np.sign(b1 - b0), np.sign(g({q: col[w][i][q] + JN[q] - cN[q] for q in JN}) - b0), np.sign(g({q: pred[(i,) + q][1] + JN[q] - cN[q] for q in JN}) - b0), J[(b0, K)] / J[(b1, K)] - 1))
    print("\n1. nominal J_c against u at fixed K, all bands and budgets of an instance (medians over fleet sizes and seeds): sd of ln J_c, sd left after an increasing convex fit, rank corr")
    for k, v in CUR.items(): a = np.array(v); print(f"   {k[0]} {k[1]:15s} sd {100*np.median(a[:,1]):5.1f}%, left {100*np.median(a[:,0]):.2f}% (90th pct {100*np.percentile(a[:,0],90):.2f}%), rank corr {np.median(a[:,2]):.3f}")
    print("\n2a. correlation over the grid of the channel's change of J_c with the rate reading (own / pooled), mean over seeds")
    for part in "ab":
        for pl in t19.PLANNERS: print(f"   {part} {pl:15s} " + "; ".join(f"{w} {np.mean([x[0] for x in COR[(part,pl,w)]]):.2f}/{np.mean([x[1] for x in COR[(part,pl,w)]]):.2f}" for w in t19.FADED))
    print("\n2b. mean regret in the channel (max): nominal design | rate reading, own curve | pooled curve | nominal fleet + split from own curve. No simulation beyond the nominal grid")
    for new in (False, True):
        for part in "ab":
            for pl in t19.PLANNERS:
                R = RES[(new, part, pl)]; a = 100 * np.array([r[:4] for r in R]); print(f"   {'test 22   ' if new else 'tests 19-21'} {part} {pl:15s} {len(a):4d} pairs: " + " | ".join(f"{a[:,j].mean():.2f}% ({a[:,j].max():.1f})" for j in range(4))
                      + "; own by channel " + " ".join(f"{w} {100*np.mean([r[1] for r in R if r[4]==w]):.2f}" for w in t19.FADED))
    print("\n3a. condition u_w - u >= 0 and nonincreasing in the split: " + "; ".join(f"{w} {100*np.mean([c[1] for c in COND if c[0]==w]):.0f}% / {100*np.mean([c[2] for c in COND if c[0]==w]):.0f}%" for w in t19.FADED))
    print("3b. move of the optimal split at fixed fleet size, up / none / down (%): the channel; channel's J_c with the nominal penalty (access fading alone); rate reading")
    for k, v in DIR.items(): a = np.array(v); print(f"   {k[0]} {k[1]:15s} {len(a)}: " + "; ".join(" / ".join(f"{100*np.mean(a[:,j]==q):.0f}" for q in (1, 0, -1)) for j in range(3)))


if __name__ == "__main__": main()
