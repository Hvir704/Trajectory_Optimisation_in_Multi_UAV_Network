"""Post hoc (23 Dec 2026): a lower bound on the regret of any rule that does not simulate (DELIVERY_THEORY 10aq, prop:floor).
Proposition. J(x) = S(x) exp(eps(x)) on a finite set, S fixed, E eps(x) = 0 for every x. If the choice x0 is independent of eps, then
    E ln[J(x0)/min J] >= E[ln min S - ln min J] >= E max_{x in A} (-eps(x)) - delta    for every A with S <= e^delta min S on A.
Proof: E ln J(x0) = E ln S(x0) >= ln min S; and min J <= min_A S e^eps <= e^delta min S e^{min_A eps}.
Part 1: exact check on random models. Part 2, tests 19-22 (seen data), per channel: S = increasing convex fit in u of the channel's OWN
collection curve at each fleet size, plus the channel's own delivery penalty (so the rule is granted the channel, its smooth curves and
its delay exactly); floor = mean of ln min S - ln min J; against the loss of argmin S itself, of the nominal design, of the
effective-rate runs.  A 10-point convex fit follows part of eps, so argmin S is NOT blind to eps; to impose the proposition's condition,
eps is also permuted among the splits of each curve (20 draws): then argmin S is blind, and its loss is the cost of a perfect smooth model.
A blind rule on the real data: the anchored model kappa0/f from the simulated line b = 0.9 at the channel's effective rate, given the
simulator's OWN delivery penalty (more than the paper's anchored rule has).
  python twc/check_model_floor.py > twc/check_model_floor.txt"""
import math, os, sys, csv
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as t19, channel_params as cp, heldout22_effrate as h22
from check_rate_reading import convex_fit, SRC


def part1():
    rng = np.random.default_rng(3); bad = 0; g = []
    for _ in range(400):
        n = rng.integers(5, 60); S = np.exp(rng.uniform(0, 0.4, n)); sd = rng.uniform(0.005, 0.06); e = rng.normal(0, sd, (4000, n)); L = np.log(S) + e; m = L.min(1)
        fl = np.mean(np.log(S.min()) - m); x0 = rng.integers(0, n); r = [np.mean(L[:, S.argmin()] - m), np.mean(L[:, x0] - m)]; d = 2 * sd; A = np.log(S / S.min()) <= d
        se = 3 * sd / math.sqrt(4000); bad += min(r) < fl - se or fl < np.mean((-e[:, A]).max(1)) - d - se
    print(f"1. 400 random models x 4000 draws: violations beyond 3 standard errors: {bad}")


def main():
    t19._setup(); from theory_v3 import field
    print(__doc__.split("\n")[0]); part1(); R = defaultdict(list); FC = {}; U = {}; EP = defaultdict(list)
    for name, part, path, seed in SRC:
        P = dict(t19.PART[part])
        if seed: P["SEEDS"] = [seed]
        sim, col = t19.load_runs(P, os.path.join(HERE, path)); er = h22.load(part, True)[1] if name == "t20" else col if name == "t22" else None
        for pl in t19.PLANNERS:
            I = [i for i in col["N"] if i[0] == pl]; lay, M, E, s = I[0][1:5]
            if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, t19.side(lay), s)
            p, F = FC[(lay, M, E, s)]
            def uw(w, Wa, ga, K):
                k = (w, round(Wa, 1), ga, K if w == "IU" else 0, s, lay)
                if k not in U: U[k] = 1 / (Wa * math.log2(1 + ga / Wa) if w == "N" else cp.c1_model(t19.CH[w], Wa, ga, p, F, K))
                return U[k]
            import theory_v35 as v35
            Up = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits; TC = {}
            def ff(w, Wa, ga, K):
                if K not in TC: TC[K] = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]) / p.v
                h = min(Lam * uw(w, Wa, ga, K) / K, 0.95); return max(1 - h - TC[K] * K * (p.Pf + (p.Ph - p.Pf) * h) / Up, 0.02)
            S = {}; rng = np.random.default_rng(11)
            for w in t19.WORLDS:
                for i in I:
                    for K in {q[1] for q in col[w][i]}:
                        q = sorted(x for x in col[w][i] if x[1] == K); u = [uw(w, b * i[6], i[5], K) for b, _ in q]; y = [col[w][i][x] for x in q]; v = convex_fit(u, y)(u)
                        c = math.exp(np.mean(np.log(np.array(y) / v)))                                   # centre eps on each curve
                        for x, z in zip(q, v): S[(w, i) + x] = z * c; EP[(part, pl, w == "N")].append(math.log(col[w][i][x] / (z * c)))
            for k in (k for k in sim["N"] if k[0] == pl):
                i = k[:7]; pick = lambda D: min(D, key=lambda q: (D[q], q)); JN = sim["N"][k]; qN = pick(JN)
                for w in t19.WORLDS:
                    J = sim[w][k]; b = min(J.values()); T = {q: S[(w, i) + q] + J[q] - col[w][i][q] for q in J}; l = lambda q: math.log(J[q] / b)
                    qe = pick({q: er["E:" + w][i][q] + JN[q] - col["N"][i][q] for q in J}) if er and w != "N" else None
                    qs = sorted(J); AN = {q: col[w][i][(0.9, q[1])] * ff(w, 0.9 * i[6], i[5], q[1]) / ff(w, q[0] * i[6], i[5], q[1]) + J[q] - col[w][i][q] for q in qs if (0.9, q[1]) in J}
                    s_ = np.array([S[(w, i) + q] for q in qs]); pn = np.array([J[q] - col[w][i][q] for q in qs]); ep = np.array([col[w][i][q] for q in qs]) / s_; Ks = np.array([q[1] for q in qs]); j0 = int((s_ + pn).argmin()); sh = []
                    for _ in range(20):
                        e2 = ep.copy()
                        for K in np.unique(Ks): m_ = np.where(Ks == K)[0]; e2[m_] = ep[rng.permutation(m_)]
                        y2 = s_ * e2 + pn; sh.append(math.log(y2[j0] / y2.min()))
                    R[(part, pl, w == "N")].append((math.log(min(T.values()) / b), l(pick(T)), l(qN), l(qe) if qe else np.nan, np.mean(sh), l(pick(AN))))
    print("2. mean ln-regret in % : floor for any rule blind to the fine structure | argmin of the fitted smooth surface | nominal design | effective-rate runs | smooth surface with eps permuted (blind) | anchored model, simulator's penalty (blind); sd of eps")
    for k, v in sorted(R.items(), key=lambda x: (x[0][2], x[0])):
        a = 100 * np.array(v); se = a[:, 0].std() / math.sqrt(len(a)); print(f"   {'nominal' if k[2] else 'faded  '} {k[0]} {k[1]:15s} {len(a):5d}: {a[:,0].mean():.2f} | {a[:,1].mean():.2f} | {a[:,2].mean():.2f} | "
              f"{np.nanmean(a[:,3]) if not k[2] else float('nan'):.2f} | {a[:,4].mean():.2f} | {a[:,5].mean():.2f}; sd eps {100*np.std(EP[k]):.2f}%")


if __name__ == "__main__": main()
