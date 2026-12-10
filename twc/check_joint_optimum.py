"""Corollary 2 (beta* >= beta_1: the optimal split keeps the backhaul at least just saturated) and Proposition 4
(the fleet moves off K_c only where the backhaul is saturated at K_c) read together say that at the joint optimum
the fleet should sit above the collection optimum K_c(beta*). Separability (Fig. F5) says K* = K_c(beta*) in most
configurations. This script measures, at the simulated joint optimum of tests 14 and 15 (post hoc, scored data):
  - how often K* = K_c(beta*), > and <;
  - the model's saturation (per-territory fluid load ratios at the transmitter count n_k, as in
    check_fleet_backhaul.py P2) at (beta*, K_c(beta*)) and at (beta*, K*);
  - the margin: the largest load ratio max_k rho_k at (beta*, K_c(beta*));
  - the simulated cost of K_c(beta*) at beta*.
Usage: python twc/check_joint_optimum.py 14|15"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from theory_v3 import field
import theory_v35 as v35
import delivery as dv

T = sys.argv[1]
H = __import__(f"heldout{T}_delivery")
PC = {}


def maxrho(p, F, key, K, Wb, gb, env):
    if key + (K,) not in PC: PC[key + (K,)] = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
    terr = PC[key + (K,)]; a = np.array([p.lam_bits * len(o) for o in terr])
    snr = 10 * math.log10(gb / Wb)
    d = [np.linalg.norm(F.pos[o] - p.home, axis=1) for o in terr]
    rates = lambda nk: np.array([float(np.mean((Wb / x) * np.log2(1 + x * dv.snr_b(dd, snr, env)))) for dd, x in zip(d, nk)])
    nk = np.ones(len(terr))
    for _ in range(80):
        rho = np.minimum(1.0, a / rates(nk)); new = 1.0 + rho.sum() - rho
        if np.max(np.abs(new - nk)) < 1e-3: break
        nk = 0.5 * (new + nk)
    return float(np.max(a / rates(nk)))


def main():
    sim, col = H.load_runs("relay") if T == "14" else H.load_runs()
    real = T == "15"
    L = 12600.0
    if real:
        import json
        L = float(json.load(open(os.path.join(ROOT, "layouts", "chicago_aot.json")))["L"])
    fc = {}; out = defaultdict(list)
    for key, cu in sorted(sim.items()):
        if real: pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]
        else: pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]; E = {(l, MM): e for l, MM, e in H.CELLS}[(lay, M)]
        if len({b for b, _ in cu}) < len(H.BETAS): continue
        bs, ks = min(cu, key=lambda q: (cu[q], q[1]))
        kc = min(sorted(k for b, k in c if b == bs and (b, k) in cu), key=lambda k: (c[(bs, k)], k))
        if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, L, s)
        p, F = fc[(lay, M, E, s)]; Wb = (1 - bs) * Wt
        r_c = maxrho(p, F, (lay, M, E, s), kc, Wb, gb, env)
        r_s = r_c if ks == kc else maxrho(p, F, (lay, M, E, s), ks, Wb, gb, env)
        out[pl].append(dict(gb=gb, kc=kc, ks=ks, rc=r_c, rs=r_s, cost=cu[(bs, kc)] / cu[(bs, ks)] - 1, bs=bs))
    print(f"Joint optimum of test {T} (post hoc): K* against K_c(beta*), model saturation at the optimum")
    for pl, R in out.items():
        n = len(R); eq = sum(r["ks"] == r["kc"] for r in R); up = sum(r["ks"] > r["kc"] for r in R); dn = n - eq - up
        sc = [r for r in R if r["rc"] > 1]; uc = [r for r in R if r["rc"] <= 1]
        rc = np.array([r["rc"] for r in R]); cost = np.array([r["cost"] for r in R])
        print(f"== {pl}: {n} configurations; K* = K_c(beta*) {eq} ({100*eq/n:.1f}%), above {up}, below {dn}")
        print(f"   saturated at (beta*, K_c(beta*)) (max rho_k > 1): {len(sc)} ({100*len(sc)/n:.1f}%); of these K* > K_c in "
              f"{sum(r['ks'] > r['kc'] for r in sc)}; unsaturated: {len(uc)}, K* > K_c in {sum(r['ks'] > r['kc'] for r in uc)}")
        print(f"   max rho_k at (beta*, K_c(beta*)): median {np.median(rc):.2f}, quartiles {np.quantile(rc, .25):.2f} / "
              f"{np.quantile(rc, .75):.2f}, 90th pct {np.quantile(rc, .9):.2f}")
        print(f"   saturated at (beta*, K*): {sum(r['rs'] > 1 for r in R)} ({100*sum(r['rs'] > 1 for r in R)/n:.1f}%)")
        print(f"   cost of K_c(beta*) at beta*: mean {100*cost.mean():.2f}%, > 1% in {np.sum(cost > 0.01)}, max {100*cost.max():.1f}%")
        for g in sorted({r["gb"] for r in R}):
            Q = [r for r in R if r["gb"] == g]; rq = np.array([r["rc"] for r in Q])
            print(f"   g_b {g:.0e} ({len(Q)}): K* = K_c {100*np.mean([r['ks'] == r['kc'] for r in Q]):.0f}%, saturated "
                  f"{100*np.mean(rq > 1):.0f}%, median max rho_k {np.median(rq):.2f}, mean beta* {np.mean([r['bs'] for r in Q]):.2f}")


if __name__ == "__main__":
    main()
