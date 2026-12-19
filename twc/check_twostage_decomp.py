"""Post hoc (20 Dec 2026): check of the two-stage regret decomposition (DELIVERY_THEORY 10ae, Proposition 15 draft).
For a channel change, to second order, the one-shot regret R1 of the nominal design splits as
  R1 = (R1 - R_F) + R_F,  R1 - R_F = D^2 g_b^2 / (2 J_bb)  (what re-choosing the split recovers),
and if the split and the fleet are separable (J_bK = 0) then also R1 - R_S = D^2 g_K^2 / (2 J_KK), so R_F + R_S = R1.
On the simulated grids of tests 19-21 (every point in every world), for each (design question, faded world):
  R1 = r_w(nominal optimum), R_F = min_beta r_w(beta, K_N), R_S = min_K r_w(beta_N, K), interaction I = R1 - R_F - R_S.
Reports how close R_F + R_S is to R1 (separability of the two decisions under a channel change) and how R1 divides.
  python twc/check_twostage_decomp.py > twc/check_twostage_decomp.txt"""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19


def main():
    print(__doc__.split("\n")[0])
    sources = [("t19", "a", "heldout19a_runs.csv", None), ("t19", "b", "heldout19b_runs.csv", None),
               ("t20", "a", "heldout20a_runs.csv", 252), ("t20", "b", "heldout20b_runs.csv", 253)]
    sources += [("t21", "a", f"heldout21a_s{s}_runs.csv", s) for s in (254, 255, 256)]
    sources += [("t21", "b", f"heldout21b_s{s}_runs.csv", s) for s in (257, 258, 259)]
    rows = defaultdict(list)
    for name, part, path, seed in sources:
        P = dict(t19.PART[part])
        if seed: P["SEEDS"] = [seed]
        sim, _ = t19.load_runs(P, os.path.join(HERE, path))
        for key in sorted(sim["N"]):
            if not all(key in sim[w] and len(sim[w][key]) == len(sim["N"][key]) for w in t19.WORLDS): continue
            JN = sim["N"][key]; bN, KN = min(sorted(JN), key=lambda x: (JN[x], x))
            for w in t19.FADED:
                J = sim[w][key]; best = min(J.values()); r = lambda x: J[x] / best - 1
                R1 = r((bN, KN)); RF = min(r(x) for x in J if x[1] == KN); RS = min(r(x) for x in J if x[0] == bN)
                Kw = min(sorted(J), key=lambda x: (J[x], x))[1]
                rows[(part, key[0])].append((R1, RF, RS, float(Kw != KN)))
    print("per (design question, faded world); R1 = nominal design, R_F = fleet fixed / split re-chosen, R_S = split fixed /")
    print("fleet re-chosen; shares of R1 among pairs with R1 >= 1%")
    for (part, pl), v in sorted(rows.items()):
        a = np.array(v); m = a[:, 0] >= 0.01
        R1, RF, RS = a[m, 0], a[m, 1], a[m, 2]; I = R1 - RF - RS
        print(f"  part {part} {pl:15s} {len(a)} pairs ({m.sum()} with R1 >= 1%): mean R1 {a[:,0].mean()*100:.2f}%, R_F {a[:,1].mean()*100:.2f}%, "
              f"R_S {a[:,2].mean()*100:.2f}%")
        print(f"       among R1 >= 1%: split-recoverable share (R1 - R_F)/R1 median {np.median((R1-RF)/R1):.2f}; fleet-recoverable "
              f"share (R1 - R_S)/R1 median {np.median((R1-RS)/R1):.2f}; (R_F + R_S)/R1 median {np.median((RF+RS)/R1):.2f} "
              f"(quartiles {np.percentile((RF+RS)/R1,25):.2f}-{np.percentile((RF+RS)/R1,75):.2f}); |I| <= 0.25 R1 in "
              f"{np.mean(abs(I) <= 0.25*R1)*100:.0f}%")
        mv = m & (a[:, 3] > 0)
        if mv.sum() >= 5:
            R1, RF, RS = a[mv, 0], a[mv, 1], a[mv, 2]; I = R1 - RF - RS
            print(f"       where the channel's optimal fleet differs from K_N ({mv.sum()} of {m.sum()}; {a[:,3].mean()*100:.0f}% of all pairs): "
                  f"R_F/R1 median {np.median(RF/R1):.2f}, R_S/R1 median {np.median(RS/R1):.2f}, (R_F + R_S)/R1 median "
                  f"{np.median((RF+RS)/R1):.2f} (quartiles {np.percentile((RF+RS)/R1,25):.2f}-{np.percentile((RF+RS)/R1,75):.2f}), "
                  f"R_F < R_S in {np.mean(RF < RS)*100:.0f}%")


if __name__ == "__main__":
    main()
