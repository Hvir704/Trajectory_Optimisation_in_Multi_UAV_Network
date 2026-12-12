"""Split error against fleet error for the literature rules of lit_baselines.py, post hoc on tests 14, 15 and 16.
For each literature split rule r (split beta_r):
  r+Kc      fleet = collection-age optimum at beta_r (as in lit_baselines.txt; the procedure of the companion paper)
  r+K*      fleet = best simulated fleet at beta_r (oracle fleet: what is left is the split error alone)
Two references that do not depend on a split rule:
  best+Kc   min over beta of the GS-side age with the collection fleet K_c(beta): the floor of every split rule that
            keeps the collection fleet (what is left is the fleet error alone)
  b*+Kc     the optimal split beta* with the collection fleet K_c(beta*)
Regret = GS-side age / grid optimum - 1. No parameter is fitted to any test. Usage: python twc/lit_decomp.py"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import delivery as dv
from theory_v3 import field
from lit_baselines import B, c1, L_of, datasets

RULES = ["aoi_line", "aoi_line1", "iab_load", "rate_eq", "thr_bal", "load_bal", "tvt"]


def main():
    fc = {}; res = defaultdict(lambda: defaultdict(list))
    for name, sim, col, ref in datasets():
        for key, cu in sorted(sim.items()):
            if len({b for b, _ in cu}) < len(B) or key not in ref: continue
            pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]; best = min(cu.values())
            kc = lambda b: min(sorted(k for bb, k in c if bb == b and (bb, k) in cu), key=lambda k: (c[(b, k)], k))
            ks = lambda b: min(sorted(k for bb, k in cu if bb == b), key=lambda k: (cu[(b, k)], k))
            if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, L_of(lay), s)
            p, F = fc[(lay, M, E, s)]; d = np.linalg.norm(F.pos - p.home, axis=1); K0 = kc(0.9)
            snr = lambda b, dd: dv.snr_b(dd, 10 * math.log10(gb / ((1 - b) * Wt)), env)
            cb_link = lambda b: (1 - b) * Wt * math.log2(1 + float(snr(b, np.array([d.mean()]))[0]))
            cb_sum = lambda b: float(np.mean((1 - b) * Wt * np.log2(1 + K0 * snr(b, d))))
            per_uav = lambda b: cb_sum(b) / K0
            ch = {"aoi_line": min(B, key=lambda b: (1 / c1(Wt, b, ga) + 1 / per_uav(b), b)),
                  "aoi_line1": min(B, key=lambda b: (1 / c1(Wt, b, ga) + 1 / float(np.mean((1 - b) * Wt * np.log2(1 + snr(b, d)))), b)),
                  "iab_load": 0.5,
                  "rate_eq": min(B, key=lambda b: (abs(math.log(c1(Wt, b, ga) / cb_link(b))), b)),
                  "thr_bal": max(B, key=lambda b: (min(K0 * c1(Wt, b, ga), cb_sum(b)), b)),
                  "load_bal": max([b for b in B if cb_sum(b) >= M * p.lam_bits] or [B[0]]),
                  "tvt": 0.9}
            R = res[(name, pl)]
            for r, b in ch.items():
                R[r + "+Kc"].append(cu[(b, kc(b))] / best - 1); R[r + "+K*"].append(cu[(b, ks(b))] / best - 1)
            fl = {b: cu[(b, kc(b))] for b in B}
            R["best+Kc"].append(min(fl.values()) / best - 1)
            bh = min(B, key=lambda b: (fl[b], b))
            R["fail_small"].append((fl[bh] / best - 1 > .02, kc(bh) < ks(bh), kc(bh) > ks(bh)))
            bstar = min(cu, key=cu.get)[0]; R["b*+Kc"].append(fl[bstar] / best - 1)
            R["Kc<K*"].append(float(kc(bstar) < min(cu, key=cu.get)[1]))
    L = ["Literature split rules: split error against fleet error, post hoc. Mean regret % (max, share > 2%)."]
    for (name, pl), R in sorted(res.items()):
        L.append(f"== {name} {pl}: {len(R['best+Kc'])} configurations; collection fleet below the optimal fleet at "
                 f"beta* in {100*np.mean(R['Kc<K*']):.1f}%")
        for r in RULES:
            a, o = np.array(R[r + "+Kc"]), np.array(R[r + "+K*"])
            L.append(f"   {r:9s} +Kc mean {100*a.mean():7.2f}% max {100*a.max():6.1f}% >2% {100*np.mean(a > .02):5.1f}% | "
                     f"+K* mean {100*o.mean():7.2f}% max {100*o.max():6.1f}% >2% {100*np.mean(o > .02):5.1f}%")
        for r in ("best+Kc", "b*+Kc"):
            a = np.array(R[r]); L.append(f"   {r:9s}     mean {100*a.mean():7.2f}% max {100*a.max():6.1f}% >2% {100*np.mean(a > .02):5.1f}%")
        fs = np.array(R["fail_small"], dtype=bool); nf = int(fs[:, 0].sum())
        if nf: L.append(f"   best+Kc > 2% in {nf} configurations: collection fleet below the best fleet at that split in "
                        f"{100*fs[fs[:, 0], 1].mean():.1f}%, above in {100*fs[fs[:, 0], 2].mean():.1f}%")
    open(os.path.join(HERE, "lit_decomp.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
