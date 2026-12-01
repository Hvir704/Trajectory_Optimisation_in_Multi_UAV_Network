"""Analysis of probe 9 (link-budget sweep, seen seeds 1-2). For each instance-config: beta*, and the regret of
fixed splits (each grid value, and the single best fixed value chosen over the whole probe), the TVT-style 0.9, the
closed-form rule (split_rule.py's formula with the sensor link budget g_a as a parameter) and the two literature
balance rules. K = collection-age optimum at each rule's beta. Output analyse_probe9.txt."""
import math, os, sys
from collections import Counter, defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import probe9_linkbudget as p9
import theory_v35 as v35, delivery as dv
from surrogate_delivery import relay_term
from delay_rbm import relay_term_rbm
from theory_v3 import field
B = p9.BETAS; EM = {(l, M): e for l, M, e in p9.CELLS}


def beta_A(p, F, Wt, ga, gb, K0, J0, fn=relay_term):
    c1 = lambda b: p9.c1_of(Wt, b, ga)
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(b)), 0.95)
        return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    tot = {b: J0 * f(0.9) / f(b) + fn(p, F, K0, c1(b), 1.0, J0 * f(0.9) / f(b), (1 - b) * Wt, gb, p9.ENV) for b in B}
    return min(tot, key=tot.get)


def main():
    sim, col = p9.load_runs(); fc = {}; R = []
    for key, cu in sorted(sim.items()):
        if len({b for b, _ in cu}) < len(B): continue
        pl, lay, M, s, ga, Wt, gb = key; c = col[key[:6]]; best = min(cu.values())
        kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
        if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
        p, F = fc[(lay, M, s)]; d = np.linalg.norm(F.pos - p.home, axis=1); K0 = kc(0.9)
        snr = lambda b, dd: dv.snr_b(dd, 10 * math.log10(gb / ((1 - b) * Wt)), p9.ENV)
        cbl = lambda b: (1 - b) * Wt * math.log2(1 + float(snr(b, d.mean())))
        cbs = lambda b: float(np.mean((1 - b) * Wt * np.log2(1 + K0 * snr(b, d))))
        r = {f"fixed {b}": cu[(b, kc(b))] / best - 1 for b in B}
        bA = beta_A(p, F, Wt, ga, gb, K0, c[(0.9, K0)])
        r["analytic"] = cu[(bA, kc(bA))] / best - 1
        bR = beta_A(p, F, Wt, ga, gb, K0, c[(0.9, K0)], relay_term_rbm); r["analytic_rbm"] = cu[(bR, kc(bR))] / best - 1
        r["rate_eq"] = (lambda b: cu[(b, kc(b))] / best - 1)(min(B, key=lambda b: abs(math.log(p9.c1_of(Wt, b, ga) / cbl(b)))))
        r["thr_bal"] = (lambda b: cu[(b, kc(b))] / best - 1)(max(B, key=lambda b: (min(K0 * p9.c1_of(Wt, b, ga), cbs(b)), b)))
        r["sep"] = cu[(min(cu, key=cu.get)[0], kc(min(cu, key=cu.get)[0]))] / best - 1
        R.append((key, min(cu, key=cu.get), bA, r))
    out = [f"probe 9: {len(R)} instance-configs (planners {sorted({k[0] for k, *_ in R})}, seeds {p9.SEEDS})"]
    out.append("beta* by (g_a, g_b): " + "; ".join(
        f"ga {ga:.0e} gb {gb:.0e}: " + ",".join(f"{b}x{n}" for b, n in sorted(Counter(q[0] for k, q, _, _ in R if k[4] == ga and k[6] == gb).items()))
        for ga in p9.GAS for gb in p9.GBS))
    rules = [f"fixed {b}" for b in B] + ["analytic", "analytic_rbm", "rate_eq", "thr_bal", "sep"]
    out.append("mean regret % (max) over all: " + "  ".join(f"{x} {np.mean([r[x] for *_, r in R]) * 100:+.1f} ({np.max([r[x] for *_, r in R]) * 100:+.0f})" for x in rules))
    bf = min(B, key=lambda b: np.mean([r[f"fixed {b}"] for *_, r in R]))
    out.append(f"best single fixed split over the probe: {bf}")
    for ga in p9.GAS:
        for gb in p9.GBS:
            S = [r for k, _, _, r in R if k[4] == ga and k[6] == gb]
            if S: out.append(f"  ga {ga:.0e} gb {gb:.0e} (n {len(S)}): analytic {np.mean([r['analytic'] for r in S]) * 100:+.1f}%, "
                             f"best fixed ({bf}) {np.mean([r[f'fixed {bf}'] for r in S]) * 100:+.1f}%, fixed 0.5 {np.mean([r['fixed 0.5'] for r in S]) * 100:+.1f}%, "
                             f"TVT 0.9 {np.mean([r['fixed 0.9'] for r in S]) * 100:+.1f}%, sep {np.mean([r['sep'] for r in S]) * 100:+.1f}%")
    open(os.path.join(HERE, "analyse_probe9.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
