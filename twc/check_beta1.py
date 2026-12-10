"""Where does the simulated optimal split sit relative to the first-saturation point beta_1? (Corollary cor:sat says
beta* >= beta_1 under the fluid backhaul.) For each configuration of tests 14 and 15 (post hoc, scored data):
rho(beta) = max_k rho_k at (beta, K_c(beta)) from the corrected model's per-territory rates at the transmitter count n_k
(check_joint_optimum.maxrho); beta_1 = first grid split with rho > 1 (none if rho <= 1 up to 0.9).
Reports the grid-step offset of beta* from beta_1, rho at beta*, and the simulated cost of the grid split just below
beta_1 and of beta_1 itself (not a rule; a description of where the optimum sits).
Usage: python twc/check_beta1.py 14|15"""
import os, sys
from collections import Counter, defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import check_joint_optimum as C
from theory_v3 import field
T = sys.argv[1]; H = C.H


def main():
    sim, col = H.load_runs("relay") if T == "14" else H.load_runs()
    L = 12600.0
    if T == "15":
        import json; L = float(json.load(open(os.path.join(C.ROOT, "layouts", "chicago_aot.json")))["L"])
    B = H.BETAS; fc = {}; out = defaultdict(list)
    for key, cu in sorted(sim.items()):
        if T == "15": pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]
        else: pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]; E = {(l, m): e for l, m, e in H.CELLS}[(lay, M)]
        if len({b for b, _ in cu}) < len(B): continue
        if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, L, s)
        p, F = fc[(lay, M, E, s)]
        kc = {b: min(sorted(k for bb, k in c if bb == b and (b, k) in cu), key=lambda k: (c[(b, k)], k)) for b in B}
        rho = {b: C.maxrho(p, F, (lay, M, E, s), kc[b], (1 - b) * Wt, gb, env) for b in B}
        bs = min(cu, key=lambda q: (cu[q], q[1]))[0]; best = min(cu.values())
        jb = {b: min(v for (bb, k), v in cu.items() if bb == b) for b in B}
        sat = [b for b in B if rho[b] > 1]; b1 = sat[0] if sat else None
        i1 = B.index(b1) if b1 is not None else None
        h1 = None
        if b1 is not None:
            C1 = H.c1_of(Wt, b1, ga); h1 = len(F.wi_base) * p.lam_bits / (kc[b1] * C1)
        r = dict(h1=h1, gb=gb, bs=bs, rho_s=rho[bs], b1=b1, off=(B.index(bs) - i1) if b1 is not None else None,
                 below=(jb[B[i1 - 1]] / best - 1) if (b1 is not None and i1 > 0) else None,
                 at=(jb[b1] / best - 1) if b1 is not None else None, nosat_cost=(jb[0.9] / best - 1) if b1 is None else None)
        out[pl].append(r)
    print(f"Test {T} (post hoc): simulated optimal split beta* against the model's first-saturation split beta_1")
    for pl, R in out.items():
        S = [r for r in R if r["b1"] is not None]; N = [r for r in R if r["b1"] is None]
        off = Counter(r["off"] for r in S)
        print(f"== {pl}: {len(R)} configurations; beta_1 on the grid in {len(S)}, backhaul never saturated up to 0.9 in {len(N)}")
        print("   offset of beta* from beta_1 in grid steps: " + ", ".join(f"{k:+d}: {v}" for k, v in sorted(off.items())))
        print(f"   beta* >= beta_1 (Corollary cor:sat) in {sum(r['off'] >= 0 for r in S)} ({100*np.mean([r['off'] >= 0 for r in S]):.1f}%); "
              f"beta* = step below beta_1 in {off.get(-1, 0)} ({100*off.get(-1, 0)/max(len(S),1):.1f}%)")
        rs = np.array([r["rho_s"] for r in S])
        print(f"   rho at beta* (beta_1 on grid): median {np.median(rs):.2f}, quartiles {np.quantile(rs, .25):.2f} / {np.quantile(rs, .75):.2f}")
        bl = np.array([r["below"] for r in S if r["below"] is not None]); at = np.array([r["at"] for r in S])
        print(f"   simulated cost (best fleet at that split): split just below beta_1 mean {100*bl.mean():.2f}% (max {100*bl.max():.1f}%, "
              f"n {len(bl)}); beta_1 itself mean {100*at.mean():.2f}% (max {100*at.max():.1f}%)")
        if N:
            nc = np.array([r["nosat_cost"] for r in N])
            print(f"   never saturated: split 0.9 costs mean {100*nc.mean():.2f}% (max {100*nc.max():.1f}%); beta* mean "
                  f"{np.mean([r['bs'] for r in N]):.2f}")
        hs = np.array([r["h1"] for r in S]); qs = np.quantile(hs, [0, .25, .5, .75, 1])
        for lo, hi in zip(qs[:-1], qs[1:]):
            Q = [r for r in S if lo <= r["h1"] <= hi]
            print(f"   hover share h at (beta_1, K_c) in [{lo:.3f}, {hi:.3f}]: {len(Q)} configs, beta* >= beta_1 "
                  f"{100*np.mean([r['off'] >= 0 for r in Q]):.0f}%")
        for g in sorted({r["gb"] for r in R}):
            Q = [r for r in S if r["gb"] == g]
            if Q: print(f"   g_b {g:.0e}: beta_1 on grid {len(Q)}, beta* >= beta_1 {100*np.mean([r['off'] >= 0 for r in Q]):.0f}%, "
                        f"one step below {100*np.mean([r['off'] == -1 for r in Q]):.0f}%, mean beta_1 {np.mean([r['b1'] for r in Q]):.2f}")


if __name__ == "__main__":
    main()
