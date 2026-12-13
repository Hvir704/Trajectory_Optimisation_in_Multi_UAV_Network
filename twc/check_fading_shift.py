"""Post hoc (test-18 data; no new simulation): where does the cost of the nominal-channel optimum under fading come from?
 1. Decompose its regret in world F (FI) into the collection-age part and the delivery-penalty part:
    J_W(q_N) - J_W(q_W) = [Jc_W(q_N) - Jc_W(q_W)] + [R_W(q_N) - R_W(q_W)],  R = J - Jc (relay minus collection age).
 2. Does the effective-rate model explain the change of the collection age from N to F at each grid point? Predicted
    ratio f(C1)/f(C1_eff) (fluid model, prop:fade) against the simulated Jc_F/Jc_N.
 3. How much of that change is reproducible? A second shadowing realisation (heldout18{a,b}_runs_{F,FI}rep2.csv, where run)
    gives the realisation-to-realisation spread of log Jc; the reproducible spread of log(Jc_F/Jc_N) across grid points is
    sqrt(Var log(F1/N) - Var log(F2/F1)/2).
Usage: python twc/check_fading_shift.py   -> twc/check_fading_shift.txt"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import heldout18_fading as h18
import channel_fade as cf
import theory_v35 as v35
from theory_v3 import field

L = ["Post hoc: source of the cost of the nominal-channel optimum under fading (check_fading_shift.py)."]
for part, seed in (("a", 248), ("b", 249)):
    P = h18.PART[part]; sim, col = h18.load_runs(P, h18.files(part)[0])
    for W in ("F", "FI"):
        v = []
        for key in sim["N"]:
            cu = sim[W][key]; c = col[W][key[:7]]; cuN = sim["N"][key]
            qN = min(cuN, key=lambda x: (cuN[x], x)); qW = min(cu, key=lambda x: (cu[x], x)); J = cu[qW]
            dC = (c[qN] - c[qW]) / J; dR = ((cu[qN] - c[qN]) - (cu[qW] - c[qW])) / J
            v.append((dC + dR, dC, dR))
        v = np.array(v); m = v[:, 0] > 0.005
        L.append(f"1. part {part}, world {W}: {len(v)} questions; mean regret of the N optimum {100 * v[:, 0].mean():.2f}% = collection "
                 f"{100 * v[:, 1].mean():.2f} + penalty {100 * v[:, 2].mean():+.2f} points; where regret > 0.5% ({m.sum()}), collection "
                 f"share median {np.median(v[m, 1] / v[m, 0]):.2f}")
    fc = {}; tcs = {}; pr = []; sm = []
    for inst, c in col["N"].items():
        pl, lay, M, E, s, ga, Wt = inst
        if (lay, M, E) not in fc: fc[(lay, M, E)] = field(lay, M, E, h18.side(lay), s)
        p, F = fc[(lay, M, E)]; U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
        for (b, K), JN in c.items():
            if (lay, K) not in tcs:
                parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
                tcs[(lay, K)] = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
            tc = tcs[(lay, K)]; Wa = b * Wt

            def f(C):
                h = min(Lam / (K * C), 0.95); return max(1 - tc * K * p.Pf / U - (1 + tc * K * (p.Ph - p.Pf) / U) * h, 0.02)
            pr.append(f(Wa * math.log2(1 + ga / Wa)) / f(cf.c1_eff_F(Wa, ga))); sm.append(col["F"][inst][(b, K)] / JN)
    pr = np.array(pr); sm = np.array(sm); res = np.log(sm) - np.log(pr)
    L.append(f"2. part {part}: {len(pr)} grid points; Jc_F/Jc_N predicted median {np.median(pr):.4f} (5-95% {np.quantile(pr, .05):.3f}-"
             f"{np.quantile(pr, .95):.3f}), simulated median {np.median(sm):.4f} ({np.quantile(sm, .05):.3f}-{np.quantile(sm, .95):.3f}); "
             f"correlation of logs {np.corrcoef(np.log(pr), np.log(sm))[0, 1]:.3f}; sd of log simulated {np.log(sm).std():.4f}, "
             f"of the residual {res.std():.4f}, of the residual where the predicted change < 1% {res[pr < 1.01].std():.4f}")


def load(path, W):
    d = {}
    for r in csv.DictReader(open(path, newline="")):
        if r["mode"] == "collect" and r["world"] == W: d[(r["planner"], r["layout"], r["K"], r["Wa"], r["ga"])] = float(r["J_del"])
    return d
for part, W in (("b", "F"), ("a", "F"), ("a", "FI")):
    rp = os.path.join(HERE, f"heldout18{part}_runs_{W}rep2.csv")
    if not os.path.exists(rp): continue
    F1 = load(os.path.join(HERE, f"heldout18{part}_runs.csv"), W); N = load(os.path.join(HERE, f"heldout18{part}_runs.csv"), "N")
    F2 = load(rp, W); k = [x for x in F1 if x in F2]
    a = np.log([F2[x] / F1[x] for x in k]); b = np.log([F1[x] / N[x] for x in k])
    L.append(f"3. part {part}, world {W}, {len(k)} grid points: sd log(Jc rep2/rep1) {a.std():.4f} (so one realisation's noise sd "
             f"{a.std() / math.sqrt(2):.4f}); sd log(Jc_{W}/Jc_N) {b.std():.4f}; reproducible part "
             f"{math.sqrt(max(b.var() - a.var() / 2, 0)):.4f}")
out = os.path.join(HERE, "check_fading_shift.txt"); open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
