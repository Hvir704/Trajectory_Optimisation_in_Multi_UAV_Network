"""Additive separability of the reciprocal collection age in (split, fleet), post hoc on tests 14, 15, 16a, 16b.
The collection law of the companion paper (theory_v3.surrogate_rule, stranding-free) is
   J_c(beta, K) = kappa / (Phi(K) - Lambda / C_1(beta)),  Phi(K) = K (U - K P_f t_c) / (U + K t_c (P_h - P_f)),
so 1/J_c(beta, K) = u(K) + v(beta). Consequences checked here on the simulated collection ages:
  (i)  K_c(beta) = argmin_K J_c(beta, K) does not depend on beta;
  (ii) the cross prediction 1/J_c(b, K) = 1/J_c(b0, K) + 1/J_c(b, K0) - 1/J_c(b0, K0) from the row b0 = 0.9 and the
       column K0 = K_c(0.9) reproduces the whole grid.
Reported per test and planner: spread of K_c over the splits; collection-age cost of using K_c(0.9) at every split;
relative error of the cross prediction over all grid points and over the near-optimal points (J_c <= 1.2 min at
that split); the same for the ratio prediction J_c(b, K) = J_c(b0, K) J_c(b, K0) / J_c(b0, K0) (multiplicative
separability) as a comparison. No parameter is fitted. Usage: python twc/check_additive.py"""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from lit_baselines import B, datasets


def main():
    res = defaultdict(lambda: defaultdict(list)); seen = set()
    for name, sim, col, ref in datasets():
        for key in sorted(sim):
            inst = key[:7]
            if (name, inst) in seen or inst not in col: continue
            seen.add((name, inst)); c = col[inst]; pl = key[0]
            Ks = sorted(set.intersection(*[{k for bb, k in c if bb == b} for b in B])) if all(any(bb == b for bb, _ in c) for b in B) else []
            if len(Ks) < 4: continue
            Kc = {b: min(Ks, key=lambda k: (c[(b, k)], k)) for b in B}; K0 = Kc[0.9]
            R = res[(name, pl)]
            R["spread"].append(max(Kc.values()) - min(Kc.values()))
            R["const"].append(len(set(Kc.values())) == 1)
            R["cost"].append(max(c[(b, K0)] / c[(b, Kc[b])] - 1 for b in B))
            R["cost_mean"].append(np.mean([c[(b, K0)] / c[(b, Kc[b])] - 1 for b in B]))
            ea, em, na, nm = [], [], [], []
            for b in B:
                mn = min(c[(b, k)] for k in Ks)
                for k in Ks:
                    if b == 0.9 or k == K0: continue
                    inv = 1 / c[(0.9, k)] + 1 / c[(b, K0)] - 1 / c[(0.9, K0)]
                    pa = 1 / inv if inv > 0 else np.inf
                    pm = c[(0.9, k)] * c[(b, K0)] / c[(0.9, K0)]
                    e1, e2 = abs(pa / c[(b, k)] - 1), abs(pm / c[(b, k)] - 1)
                    ea.append(e1); em.append(e2)
                    if c[(b, k)] <= 1.2 * mn: na.append(e1); nm.append(e2)
            R["add_all"] += ea; R["mul_all"] += em; R["add_near"] += na; R["mul_near"] += nm
            # does the cross prediction pick the right fleet at each split?
            for b in B:
                if b == 0.9: continue
                pred = {k: 1 / c[(0.9, k)] + 1 / c[(b, K0)] - 1 / c[(0.9, K0)] for k in Ks}
                kp = max(pred, key=lambda k: (pred[k], -k))
                R["kpick_cost"].append(c[(b, kp)] / c[(b, Kc[b])] - 1)
    L = ["Additive separability of 1/J_c in (split, fleet), post hoc on the simulated collection ages."]
    for (name, pl), R in sorted(res.items()):
        X = {k: np.array(v, dtype=float) for k, v in R.items()}; n = len(X["spread"])
        q = lambda v: f"median {100*np.median(v):.2f}%, 90th {100*np.quantile(v, .9):.2f}%, max {100*np.max(v):.1f}%"
        L.append(f"== {name} {pl}: {n} instances")
        L.append(f"   K_c over the splits: constant in {100*X['const'].mean():.1f}%; spread median {np.median(X['spread']):.0f}, "
                 f"90th {np.quantile(X['spread'], .9):.0f}, max {X['spread'].max():.0f}")
        L.append(f"   cost of K_c(0.9) at every split (collection age): mean over splits {100*X['cost_mean'].mean():.2f}%; "
                 f"worst split per instance {q(X['cost'])}")
        L.append(f"   cross prediction 1/J_c additive: all points {q(X['add_all'])}; near-optimal {q(X['add_near'])}")
        L.append(f"   ratio prediction (multiplicative): all points {q(X['mul_all'])}; near-optimal {q(X['mul_near'])}")
        L.append(f"   fleet picked from the additive prediction at each split: cost {q(X['kpick_cost'])}")
    open(os.path.join(HERE, "check_additive.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
