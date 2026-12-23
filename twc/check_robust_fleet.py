"""Post hoc (23 Dec 2026, after scoring test 23): one fleet chosen before the channel is known, from effective-rate runs over the possible channels.
(DELIVERY_THEORY 10ar)  Fleets, all with the split re-chosen in the actual channel (loss = min_b J_w(b, K) / min J_w - 1):
  K_N   the nominal optimum's fleet (the paper's rule);
  K_R   argmin_K max_w min_b regret, with every J_w replaced by its deterministic effective-rate estimate Jc_E:w + (J_N - Jc_N) (w = six faded, and N);
  K_A   the same with the mean over w in place of the maximum;
  K_2   the same as K_R with the channels' own ages (oracle);     K_w  the fleet of each channel's own effective-rate design (channel known).
Data: test 22 (seeds 260, 261), test 23 (seed 262), and seeds 252/253 (tests 20, runs of mean_rate_{a,b}.csv). SEEN data throughout.
Part 2: does the fixed-kappa0 model, with the simulated nominal margins (Prop. margin), predict the moves?  f_N, f_w at K_N and K_N - 1.
  python twc/check_robust_fleet.py > twc/check_robust_fleet.txt"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as t19, channel_params as cp, heldout22_effrate as t22
from check_fleet_robust import model_terms


def main():
    t19._setup(); print(__doc__.split("\n")[0]); LA = ("real:metr_la", 151, 3.04e6)
    t19.PART["c"] = dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))}); FM = {}
    print("mean loss over (question, faded channel) / mean over questions of the worst channel (max), %: K_N | K_R | K_A | K_2 oracle | K_w channel known; K_R = K_N, K_R = K_2")
    for lab, part, dev in (("252 a", "a", 1), ("253 b", "b", 1), ("260 a", "a", 0), ("261 b", "b", 0), ("262 LA", "c", 0)):
        if part == "c": sim, col = t19.load_runs(t19.PART["c"], os.path.join(HERE, "heldout23_runs.csv"))
        else: sim, col = t22.load(part, bool(dev))
        for pl in t19.PLANNERS:
            R = defaultdict(list); same = [0, 0, 0]; X = []; nm = 0
            for k in sorted(sim["N"]):
                if k[0] != pl: continue
                JN = sim["N"][k]; cN = col["N"][k[:7]]; G = sorted(JN); Ks = sorted({q[1] for q in G}); pick = lambda d: min(d, key=lambda q: (d[q], q)); KN = pick(JN)[1]
                est = {w: {q: col["E:" + w][k[:7]][q] + JN[q] - cN[q] for q in G} for w in t19.FADED}; est["N"] = JN
                rg = lambda J: {K: min(J[q] for q in G if q[1] == K) / min(J.values()) - 1 for K in Ks}
                e = {w: rg(est[w]) for w in t19.WORLDS}; t = {w: rg(sim[w][k]) for w in t19.WORLDS}
                KR = min(Ks, key=lambda K: (max(e[w][K] for w in t19.WORLDS), K)); KA = min(Ks, key=lambda K: (sum(e[w][K] for w in t19.WORLDS), K)); K2 = min(Ks, key=lambda K: (max(t[w][K] for w in t19.WORLDS), K))
                for n, K in (("N", KN), ("R", KR), ("A", KA), ("2", K2)): R[n].append([t[w][K] for w in t19.FADED])
                R["w"].append([t[w][pick(est[w])[1]] for w in t19.FADED]); same[0] += KR == KN; same[1] += KR == K2; nm += 1
                p, F = t22.fld(*k[1:5]); Wt, ga = k[6], k[5]
                def f(w, b, K):
                    kk = (part, dev, w, round(b * Wt), ga, K)
                    if kk not in FM: FM[kk] = max(model_terms(p, F, K, cp.c1_model(t19.CH[w], b * Wt, ga, p, F, K))[3], 0.02)
                    return FM[kk]
                for w in t19.FADED:
                    pr = {q: cN[q] * f("N", *q) / f(w, *q) + JN[q] - cN[q] for q in G}; b = pick(JN)[0]
                    X.append((pick(sim[w][k])[1] != KN, pick(pr)[1] != KN, pick(pr)[1] == pick(sim[w][k])[1], f("N", b, KN), f(w, b, KN), f("N", b, max(KN - 1, 1))))
            a = {n: 100 * np.array(v) for n, v in R.items()}; x = np.array(X, float); mv = x[:, 0] > 0
            print(f"   {lab:7s}{pl:15s} " + " | ".join(f"{a[n].mean():.2f} / {a[n].max(1).mean():.2f} ({a[n].max():.1f})" for n in "NRA2w") + f"; {100*same[0]/nm:.0f}%, {100*same[1]/nm:.0f}%")
            print(f"           fleet moves {100*mv.mean():.0f}%; fixed-kappa0 model predicts a move in {100*x[:,1].mean():.0f}%, right fleet in {100*x[mv,2].mean() if mv.any() else float('nan'):.0f}% of the moves; median f nominal/channel {np.median(x[:,3]):.2f}/{np.median(x[:,4]):.2f}, one UAV fewer {np.median(x[:,5]):.2f}")


if __name__ == "__main__": main()
