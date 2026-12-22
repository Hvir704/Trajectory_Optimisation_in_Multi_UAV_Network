"""Post hoc (22 Dec 2026): run-specific variation of the nominal channel, and what averaging nominal runs buys (10an).
Uses nominal_replicates_{a,b}.csv (access band x (1 +- 0.1%, 0.2%), seeds 252/253) and test 20's runs of the same seeds.
At a fixed split: (1) does the collection-optimal fleet change between the nominal run and a replicate; std of the relative
change between fleets (K against K_N, K within 50% of the optimum) nominal -> replicate and nominal -> each channel;
(2) fleet from ONE nominal run against the fleet from the MEAN of the nominal run and its replicates: how often each equals the
channel's optimal fleet, and its loss in the channel. The mean-rate model predicts at most 0.2% relative change for (1).
  python twc/check_nominal_replicates.py > twc/check_nominal_replicates.txt"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19


def main():
    print(__doc__.split("\n")[0])
    for part, seed in (("a", 252), ("b", 253)):
        path = os.path.join(HERE, f"nominal_replicates_{part}.csv")
        if not os.path.exists(path): continue
        P = dict(t19.PART[part]); P["SEEDS"] = [seed]
        _, col = t19.load_runs(P, os.path.join(HERE, f"heldout20{part}_runs.csv"))
        rep = defaultdict(dict)
        for r in csv.DictReader(open(path)): rep[(r["planner"], round(float(r["Wa"]), 1), float(r["ga"]), float(r["eps"]))][int(r["K"])] = float(r["J_c"])
        for pl in t19.PLANNERS:
            seen = set(); A = []; dR = []; dW = []; B = []
            for inst in sorted(k for k in col["N"] if k[0] == pl):
                ga, Wt = inst[5], inst[6]
                for b in t19.BETAS:
                    g = (round(b * Wt, 1), ga)
                    Ks = sorted(k for bb, k in col["N"][inst] if bb == b)
                    if g in seen or len(Ks) < 3: continue
                    N = {K: col["N"][inst][(b, K)] for K in Ks}
                    R = [v for e in sorted({k[3] for k in rep}) for v in [rep.get((pl, g[0], ga, e), {})] if all(K in v for K in Ks)]
                    if not R: continue
                    seen.add(g); o = lambda J: min(Ks, key=lambda K: (J[K], K)); kN = o(N)
                    near = [K for K in Ks if K != kN and N[K] < 1.5 * N[kN]]
                    avg = {K: math.exp(np.mean([math.log(N[K])] + [math.log(r[K]) for r in R])) for K in Ks}; kA = o(avg)
                    for r in R:
                        A.append(o(r) != kN); dR += [math.log(r[K] / N[K]) - math.log(r[kN] / N[kN]) for K in near]
                    for w in t19.FADED:
                        J = {K: col[w][inst][(b, K)] for K in Ks}; best = min(J.values()); kw = o(J)
                        dW += [math.log(J[K] / N[K]) - math.log(J[kN] / N[kN]) for K in near]
                        B.append((kN != kw, kA != kw, J[kN] / best - 1, J[kA] / best - 1, kA != kN))
            if not A: continue
            B = np.array(B, float); dR, dW = np.array(dR), np.array(dW)
            print(f"  part {part} {pl:15s}: {len(seen)} (rate, band) cases, {len(A)//len(seen)} replicates: nominal optimum changes in {100*np.mean(A):.1f}% of replicates; relative change "
                  f"between fleets std {100*dR.std():.2f}% (median |.| {100*np.median(abs(dR)):.2f}%) nominal -> replicate, {100*dW.std():.2f}% ({100*np.median(abs(dW)):.2f}%) nominal -> channel")
            print(f"       {len(B)} (case, channel) pairs: single-run fleet differs from the channel's in {100*B[:,0].mean():.1f}%, averaged fleet in {100*B[:,1].mean():.1f}%; loss mean "
                  f"{100*B[:,2].mean():.2f}% -> {100*B[:,3].mean():.2f}%, max {100*B[:,2].max():.1f}% -> {100*B[:,3].max():.1f}%; averaged != single in {100*B[:,4].mean():.1f}%")


if __name__ == "__main__":
    main()
