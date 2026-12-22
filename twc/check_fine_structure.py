"""Post hoc (23 Dec 2026): how much of the nominal design's loss in a channel is fitting the fine structure of one curve? (10aq)
J_c(K, u) = S(K, u) exp(eps(K, u)): S increasing and convex in u (fitted per question on its ten splits), eps the remainder (sd 2-3%). In the
channel the curve is read at a larger u, where eps is different. Designs (tests 19-22, seen data; penalty = nominal J_N - Jc_N throughout):
  N  argmin of the nominal ages (keeps eps);       S0 argmin of S(u) + penalty (no eps, no channel);     Sw argmin of S(u_w) + penalty;
  E  test 22's effective-rate runs (only seeds 252/253, 260/261), which contain S and eps at u_w;         M  the minimax design (needs every channel).
Also: eps of the nominal run and of the effective-rate run at the same (b, K), their correlation with the channel's eps at u_w, and the
prediction regret ~ selection: with eps independent between channel and nominal, the loss of N should fall when eps is removed.
  python twc/check_fine_structure.py > twc/check_fine_structure.txt"""
import math, os, sys, csv
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as t19, channel_params as cp, heldout22_effrate as h22
from check_rate_reading import convex_fit, SRC


def main():
    t19._setup(); from theory_v3 import field
    print(__doc__.split("\n")[0]); R = defaultdict(list); EPS = defaultdict(list); FC = {}; U = {}
    for name, part, path, seed in SRC:
        P = dict(t19.PART[part])
        if seed: P["SEEDS"] = [seed]
        sim, col = t19.load_runs(P, os.path.join(HERE, path)); er = None
        if name == "t20": er = h22.load(part, True)[1]
        if name == "t22": er = col
        for pl in t19.PLANNERS:
            I = [i for i in col["N"] if i[0] == pl]; lay, M, E, s = I[0][1:5]
            if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, t19.side(lay), s)
            p, F = FC[(lay, M, E, s)]
            def uw(w, Wa, ga, K):
                k = (w, round(Wa, 1), ga, K if w == "IU" else 0, s, lay)
                if k not in U: U[k] = 1 / (Wa * math.log2(1 + ga / Wa) if w == "N" else cp.c1_model(t19.CH[w], Wa, ga, p, F, K))
                return U[k]
            S = {}
            for i in I:
                for K in {q[1] for q in col["N"][i]}:
                    q = sorted(x for x in col["N"][i] if x[1] == K); f = convex_fit([uw("N", b * i[6], i[5], K) for b, _ in q], [col["N"][i][x] for x in q])
                    for w in t19.WORLDS:
                        for (b, _), v in zip(q, f([uw(w, b * i[6], i[5], K) for b, _ in q])): S[(w, i, b, K)] = v
                for w in t19.FADED:
                    for (b, K), v in col["N"][i].items():
                        e = [math.log(v / S[("N", i, b, K)]), math.log(col[w][i][(b, K)] / S[(w, i, b, K)]), math.log(er["E:" + w][i][(b, K)] / S[(w, i, b, K)]) if er else np.nan]
                        if S[(w, i, b, K)] < 1.5 * min(S[(w, i, b2, K)] for b2, k2 in col["N"][i] if k2 == K): EPS[(part, pl)].append(e)
            for k in (k for k in sim["N"] if k[0] == pl):
                i = k[:7]; JN, cN = sim["N"][k], col["N"][i]; pick = lambda D: min(D, key=lambda q: (D[q], q)); pen = {q: JN[q] - cN[q] for q in JN}
                best = {w: min(sim[w][k].values()) for w in t19.WORLDS}; qM = pick({q: max(sim[w][k][q] / best[w] for w in t19.WORLDS) for q in JN})
                qN, q0 = pick(JN), pick({q: S[("N", i) + q] + pen[q] for q in JN})
                for w in t19.FADED:
                    r = lambda q: sim[w][k][q] / best[w] - 1; qw = pick({q: S[(w, i) + q] + pen[q] for q in JN})
                    qe = pick({q: er["E:" + w][i][q] + pen[q] for q in JN}) if er else None
                    R[(part, pl)].append((r(qN), r(q0), r(qw), r(qe) if er else np.nan, r(qM), sim["N"][k][q0] / best["N"] - 1))
    print("mean regret in the faded channels, % (90th pct): N nominal | S0 smoothed nominal, no channel | Sw smoothed at the channel's rate | E effective-rate runs (seeds with them) | M minimax; [S0 in the nominal channel]")
    for k, v in sorted(R.items()):
        a = 100 * np.array(v); print(f"   {k[0]} {k[1]:15s} {len(a):5d}: " + " | ".join(f"{np.nanmean(a[:,j]):.2f} ({np.nanpercentile(a[:,j],90):.1f})" for j in range(5)) + f"; [{a[:,5].mean():.2f}]")
    print("fine structure near the optimum of each curve (S within 50% of its minimum): sd of eps, nominal / channel / effective-rate run; correlation with the channel's eps: nominal run, effective-rate run")
    for k, v in sorted(EPS.items()):
        a = np.array(v); m = ~np.isnan(a[:, 2]); print(f"   {k[0]} {k[1]:15s} {100*a[:,0].std():.2f}% / {100*a[:,1].std():.2f}% / {100*a[m,2].std():.2f}%; {np.corrcoef(a[:,0],a[:,1])[0,1]:.2f}, {np.corrcoef(a[m,2],a[m,1])[0,1]:.2f}")


if __name__ == "__main__": main()
