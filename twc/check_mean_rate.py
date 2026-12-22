"""Post hoc (22 Dec 2026): does the mean rate, passed through the real planner, explain the fleet moves? (DELIVERY_THEORY 10an)
N -> M:w (mean_rate_{a,b}.csv: deterministic simulator at channel w's effective rate) against N -> w (test 20, seeds 252/253),
collection age at fixed split. Relative change between fleets d(K) = ln J'(K)/J_N(K) - ln J'(K_N)/J_N(K_N) (K within 50%).
Reports: share of the variance of d under w explained by d under M:w (R^2 of d_w = d_M, no fit; and of the closed-form f model),
moves of the optimum predicted by M:w, and the loss in w of the fleet chosen at the nominal rate and at the effective rate.
  python twc/check_mean_rate.py > twc/check_mean_rate.txt"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
import channel_params as cp
from check_fleet_robust import model_terms


def main():
    t19._setup()
    from theory_v3 import field
    print(__doc__.split("\n")[0])
    for part, seed in (("a", 252), ("b", 253)):
        path = os.path.join(HERE, f"mean_rate_{part}.csv")
        if not os.path.exists(path): continue
        P = dict(t19.PART[part]); P["SEEDS"] = [seed]; lay, M, E = P["CELLS"][0]
        p, F = field(lay, M, E, t19.side(lay), seed)
        _, col = t19.load_runs(P, os.path.join(HERE, f"heldout20{part}_runs.csv")); MR = defaultdict(dict)
        for r in csv.DictReader(open(path)): MR[(r["world"], r["planner"], round(float(r["Wa"]), 1), float(r["ga"]))][int(r["K"])] = float(r["J_c"])
        for pl in t19.PLANNERS:
            tot = defaultdict(list)
            for w in t19.FADED:
                seen = set(); A = []; X = []
                for inst in sorted(k for k in col["N"] if k[0] == pl):
                    ga, Wt = inst[5], inst[6]
                    for b in t19.BETAS:
                        g = (round(b * Wt, 1), ga); Ks = sorted(k for bb, k in col["N"][inst] if bb == b); R = MR.get((w, pl) + g, {})
                        if g in seen or len(Ks) < 3 or not all(K in R for K in Ks): continue
                        seen.add(g); o = lambda J: min(Ks, key=lambda K: (J[K], K))
                        N = {K: col["N"][inst][(b, K)] for K in Ks}; W = {K: col[w][inst][(b, K)] for K in Ks}
                        kN, kM, kW = o(N), o(R), o(W); best = W[kW]
                        fr = {K: max(model_terms(p, F, K, cp.c1_model(None, b * Wt, ga, p, F, K))[3], 0.02) / max(model_terms(p, F, K, cp.c1_model(t19.CH[w], b * Wt, ga, p, F, K))[3], 0.02) for K in Ks}
                        d = lambda J, K: math.log(J[K] / N[K]) - math.log(J[kN] / N[kN])
                        X += [(d(W, K), d(R, K), math.log(fr[K] / fr[kN])) for K in Ks if K != kN and N[K] < 1.5 * N[kN]]
                        A.append((kW != kN, kM != kN, kM == kW, W[kN] / best - 1, W[kM] / best - 1, math.log(R[kN] / N[kN]), math.log(W[kN] / N[kN]), kW < kN))
                if not A: continue
                tot[w] = (A, X)
            if not tot: continue
            print(f"  part {part}, {pl}")
            allA = [r for v in tot.values() for r in v[0]]; allX = [r for v in tot.values() for r in v[1]]
            for w, (A, X) in list(tot.items()) + [("all", (allA, allX))]:
                a, x = np.array(A, float), np.array(X); r2 = lambda j: 1 - ((x[:, 0] - x[:, j]) ** 2).sum() / (x[:, 0] ** 2).sum(); mv = a[:, 0] > 0
                print(f"     {w:4s} {len(a):4d} cases: fleet moves {100*mv.mean():4.1f}% ({100*a[mv,7].mean() if mv.any() else 0:.0f}% down), mean-rate run moves {100*a[:,1].mean():4.1f}%, same fleet as the channel "
                      f"{100*a[:,2].mean():4.1f}%, moves reproduced exactly {100*a[mv,2].mean() if mv.any() else 0:.0f}%; variance explained: mean-rate run {r2(1):+.2f} (corr {np.corrcoef(x[:,0],x[:,1])[0,1]:.2f}), f model {r2(2):+.2f}; "
                      f"loss of nominal fleet {100*a[:,3].mean():.2f}% (max {100*a[:,3].max():.1f}), of mean-rate fleet {100*a[:,4].mean():.2f}% (max {100*a[:,4].max():.1f}); level {100*np.median(a[:,6]):.1f}% vs {100*np.median(a[:,5]):.1f}%")


def joint():
    """The whole design (split and fleet, GS-side age). The collection age over the grid: how much of ln(Jc_w/Jc_N) does the
    mean-rate run reproduce? And the choice: minimise [collection age surface] + [the channel's own delivery penalty
    J_w - Jc_w], with the collection age from the nominal run, the f model, the mean-rate run, or the channel itself (regret 0).
    "+ nominal penalty" uses J_N - Jc_N instead: no fading simulation at all."""
    from theory_v3 import field
    print("\njoint design: collection-age change over the (split, fleet) grid, and regret in the channel of the design chosen with each surface")
    for part, seed in (("a", 252), ("b", 253)):
        path = os.path.join(HERE, f"mean_rate_{part}.csv")
        if not os.path.exists(path): continue
        P = dict(t19.PART[part]); P["SEEDS"] = [seed]; lay, M, E = P["CELLS"][0]; p, F = field(lay, M, E, t19.side(lay), seed)
        sim, col = t19.load_runs(P, os.path.join(HERE, f"heldout20{part}_runs.csv")); MR = {}
        for r in csv.DictReader(open(path)): MR[(r["world"], r["planner"], round(float(r["Wa"]), 1), float(r["ga"]), int(r["K"]))] = float(r["J_c"])
        fm = {}
        def f_(w, b, Wt, ga, K):
            k = (w, round(b * Wt, 1), ga, K)
            if k not in fm: fm[k] = max(model_terms(p, F, K, cp.c1_model(t19.CH[w], b * Wt, ga, p, F, K))[3], 0.02)
            return fm[k]
        for pl in t19.PLANNERS:
            allR = []
            for w in t19.FADED:
                X = {}; R = []
                for key in sorted(k for k in sim["N"] if k[0] == pl):
                    ga, Wt, gb, env = key[5:]; i7 = key[:7]; G = sorted(sim["N"][key])
                    g = lambda q: (w, pl, round(q[0] * Wt, 1), ga, q[1])
                    if not all(g(q) in MR for q in G): continue
                    cN, cW, JW, JN = col["N"][i7], col[w][i7], sim[w][key], sim["N"][key]; best = min(JW.values())
                    for q in G: X[g(q)] = (math.log(cW[q] / cN[q]), math.log(MR[g(q)] / cN[q]), math.log(f_("N", q[0], Wt, ga, q[1]) / f_(w, q[0], Wt, ga, q[1])))
                    pen = {q: JW[q] - cW[q] for q in G}; pick = lambda S: JW[min(G, key=lambda q: (S[q], q))] / best - 1
                    R.append((pick(JN), pick({q: cN[q] + pen[q] for q in G}),
                              pick({q: cN[q] * f_("N", q[0], Wt, ga, q[1]) / f_(w, q[0], Wt, ga, q[1]) + pen[q] for q in G}),
                              pick({q: MR[g(q)] + pen[q] for q in G}), pick({q: MR[g(q)] + JN[q] - cN[q] for q in G})))
                if not R: continue
                x = np.array(list(X.values())); a = 100 * np.array(R); allR += R; sd = (x[:, 0] - x[:, 1]).std()
                print(f"   part {part} {pl:15s} {w:4s}: {len(x)} grid points, sd of ln(Jc_w/Jc_N) {100*x[:,0].std():.2f}%, corr with mean-rate run {np.corrcoef(x[:,0],x[:,1])[0,1]:.2f}, with f model "
                      f"{np.corrcoef(x[:,0],x[:,2])[0,1]:.2f}; sd left after the mean-rate run {100*sd:.2f}%; {len(a)} questions, mean regret: nominal design {a[:,0].mean():.2f}%, nominal Jc "
                      f"{a[:,1].mean():.2f}%, f model {a[:,2].mean():.2f}%, mean-rate run {a[:,3].mean():.2f}%, mean-rate run + nominal penalty {a[:,4].mean():.2f}%")
            if allR:
                a = 100 * np.array(allR); print(f"   part {part} {pl:15s} all : {len(a)} pairs, mean regret (max): nominal design {a[:,0].mean():.2f}% ({a[:,0].max():.1f}), nominal Jc {a[:,1].mean():.2f}% ({a[:,1].max():.1f}), f model "
                                                 f"{a[:,2].mean():.2f}% ({a[:,2].max():.1f}), mean-rate run {a[:,3].mean():.2f}% ({a[:,3].max():.1f}), mean-rate run + nominal penalty {a[:,4].mean():.2f}% ({a[:,4].max():.1f})")


if __name__ == "__main__":
    main(); joint()
