"""Certified screening (corollary of Proposition prop:screen), post hoc on a random quarter of test 16 (seed 16).
With e = J_hat - J on the grid X, the optimum x* satisfies J_hat(x*) <= min_X J_hat + osc(e), osc(e) = max e - min e:
  J_hat(x*) = J(x*) + e(x*) <= J(x_hat) + e(x*) = J_hat(x_hat) - e(x_hat) + e(x*).
So simulating every point with J_hat <= min J_hat + osc(e) finds the exact optimum. osc(e) is unknown before the
simulations; on the anchor line beta = 0.9 both J_hat and J are known, which gives an estimate osc_A.
Reported per part and planner:
  the true osc(e) (relative to the optimum) and its anchor-line estimate osc_A;
  the local version: x* and x_hat = argmin J_hat both lie in L = {x: J(x) <= J(x_hat)}, so the bound holds with the
  oscillation of e over L, osc_L(e) <= osc(e); local oracle set {J_hat <= min J_hat + osc_L} (regret must be 0);
  oracle set {J_hat <= min J_hat + osc(e)}: size and regret (must be 0);
  adaptive set {J_hat <= min J_hat + c osc_A}, c = 1, 2, 3, plus the anchor line: runs and regret;
  screen-10 on the same questions.
Usage: python twc/certified_screen.py a|b"""
import math, os, sys, csv
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import heldout16_baselines as h
part = sys.argv[1]; P = h.PART[part]


def main():
    h._setup()
    import theory_v35 as v35, split_rule_v5 as r5
    from theory_v3 import field
    runs, _, cho = h.files(part)
    sim, col = h.load_runs(P, runs)
    keys = sorted(k for k in sim if len({b for b, _ in sim[k]}) == len(h.BETAS))
    keys = [keys[i] for i in sorted(np.random.default_rng(16).choice(len(keys), size=len(keys) // 4, replace=False))]
    fc = {}; res = defaultdict(lambda: defaultdict(list))
    for key in keys:
        cu = sim[key]; c = col[key[:7]]; pl, lay, M, E, s, ga, Wt, gb, env = key
        if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, h.side(lay), s)
        p, F = fc[(lay, M, E, s)]
        best = min(cu.values()); reg = lambda q: cu[q] / best - 1
        U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits; Jh = {}
        k09 = sorted(k for b, k in cu if b == 0.9)
        for K in k09:
            parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
            tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
            hh = lambda b: min(Lam / (K * h.c1_of(Wt, b, ga)), 0.95)
            f = lambda b: max(1 - hh(b) - tc * K * (p.Pf + (p.Ph - p.Pf) * hh(b)) / U, 0.02)
            for b in h.BETAS:
                if (b, K) not in cu: continue
                Jc = c[(0.9, K)] * f(0.9) / f(b)
                Jh[(b, K)] = Jc + r5.penalty(p, F, K, h.c1_of(Wt, b, ga), Jc, (1 - b) * Wt, gb, env)
        e = {x: Jh[x] - cu[x] for x in Jh}; osc = max(e.values()) - min(e.values())
        A = {(0.9, k) for k in k09}; eA = [e[x] for x in A]; oscA = max(eA) - min(eA)
        m0 = min(Jh.values())
        orc = {x for x in Jh if Jh[x] <= m0 + osc}
        xh = min(Jh, key=lambda x: (Jh[x], x)); Lset = [x for x in Jh if cu[x] <= cu[xh]]
        eL = [e[x] for x in Lset]; oscL = max(eL) - min(eL)
        orcL = {x for x in Jh if Jh[x] <= m0 + oscL}
        res[pl]["oscL"].append(oscL / best); res[pl]["oracleL_size"].append(len(orcL | A))
        res[pl]["oracleL_reg"].append(reg(min(orcL | A, key=cu.get)))
        res[pl]["osc"].append(osc / best); res[pl]["oscA"].append(oscA / best)
        res[pl]["oracle_size"].append(len(orc | A)); res[pl]["oracle_reg"].append(reg(min(orc, key=cu.get)))
        for cc in (1, 2, 3):
            S = {x for x in Jh if Jh[x] <= m0 + cc * oscA} | A
            res[pl][f"adapt{cc}_runs"].append(len(S)); res[pl][f"adapt{cc}_reg"].append(reg(min(S, key=cu.get)))
        rank = [x for x in sorted(Jh, key=lambda x: (Jh[x], x)) if x not in A]
        S = A | set(rank[:10]); res[pl]["s10_runs"].append(len(S)); res[pl]["s10_reg"].append(reg(min(S, key=cu.get)))
        res[pl]["grid"].append(len(cu))
    L = [f"Certified screening, test 16{part}, random quarter of the design questions (seed 16), post hoc"]
    for pl, R in sorted(res.items()):
        A_ = {k: np.array(v) for k, v in R.items()}; n = len(A_["osc"])
        L.append(f"== {pl}: {n} questions, grid {A_['grid'].mean():.1f} points")
        L.append(f"   osc(e)/J*: median {np.median(A_['osc']):.3f}, 90th pct {np.quantile(A_['osc'], .9):.3f}; anchor-line "
                 f"estimate osc_A/J*: median {np.median(A_['oscA']):.3f}; osc_A >= osc in {100*np.mean(A_['oscA'] >= A_['osc']):.1f}%")
        L.append(f"   oracle set (J_hat <= min + osc): runs {A_['oracle_size'].mean():.1f} (median {np.median(A_['oracle_size']):.0f}), "
                 f"regret max {100*A_['oracle_reg'].max():.3f}% (theorem: 0)")
        L.append(f"   local oscillation osc_L(e)/J* over {{J <= J(x_hat)}}: median {np.median(A_['oscL']):.3f}, 90th pct "
                 f"{np.quantile(A_['oscL'], .9):.3f}; local oracle set (J_hat <= min + osc_L, plus A): runs {A_['oracleL_size'].mean():.1f} "
                 f"(median {np.median(A_['oracleL_size']):.0f}), regret max {100*A_['oracleL_reg'].max():.3f}% (theorem: 0)")
        for cc in (1, 2, 3):
            r = A_[f"adapt{cc}_reg"]; u = A_[f"adapt{cc}_runs"]
            L.append(f"   adaptive c={cc}: runs {u.mean():.1f} (median {np.median(u):.0f}, max {u.max():.0f}); regret mean {100*r.mean():.3f}%, "
                     f"max {100*r.max():.2f}%, exact optimum {100*np.mean(r == 0):.1f}%")
        r = A_["s10_reg"]; L.append(f"   screen-10: runs {A_['s10_runs'].mean():.1f}; regret mean {100*r.mean():.3f}%, max {100*r.max():.2f}%, "
                                     f"exact optimum {100*np.mean(r == 0):.1f}%")
    out = os.path.join(HERE, f"certified_screen_t16{part}.txt"); open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
