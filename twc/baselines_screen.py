"""Model-screened simulation (post hoc, tests 14 and 15; a random quarter of the design questions, seed 16, for run
time; a first run took every fourth question in sorted order, which picks one backhaul budget only, and was discarded). Does the delay model cut the number of simulator runs a designer needs?
  screen-m: simulate the collection curve at split 0.9 (its runs also give GS-side age there); build the model surface
            J_hat(beta, K) = J_c(0.9, K) f_K(0.9)/f_K(beta) + R_hat(beta, K)  (the anchored variant's collection scaling
            at every K, with t_c from the k-means territories at K, and the corrected delay model with n_k);
            simulate the m best grid points by J_hat not yet simulated; return the best simulated point.
  cost = runs at 0.9 + m.  Compared on the same questions with Algorithm 1, the anchored variant, coordinate descent
  from 0.7 (baselines_budget.py) and exhaustive search.
Usage: python twc/baselines_screen.py 14|15"""
import math, os, sys, csv
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import theory_v35 as v35
_orig = v35.partition; _C = {}


def _part(pos, home, K, kind, key=None):
    kk = (id(pos), K, kind)
    if kk not in _C: _C[kk] = _orig(pos, home, K, kind, key)
    return _C[kk]


v35.partition = _part
import delay_rbm3; delay_rbm3.v35.partition = _part
import split_rule_v5 as r5
from split_rule_v2 import c1_of
from theory_v3 import field

T = sys.argv[1]; H = __import__(f"heldout{T}_delivery")
MS = (1, 3, 5, 10, 20)


def main():
    sim, col = H.load_runs("relay") if T == "14" else H.load_runs()
    L = 12600.0
    if T == "15":
        import json; L = float(json.load(open(os.path.join(ROOT, "layouts", "chicago_aot.json")))["L"])
    rule = {}
    for r in csv.DictReader(open(H.RULE, newline="")):
        k = (r["planner"], r["layout"], int(r["M"])) + ((float(r["Emax"]),) if T == "15" else ()) + (int(r["seed"]), float(r["ga"]), float(r["Wt"]), float(r["gb"]), r["env"])
        rule[k] = r
    B = H.BETAS; res = defaultdict(lambda: defaultdict(list)); fc = {}
    allk = [k for k in sorted(sim) if len({b for b, _ in sim[k]}) == len(B) and k in rule]
    keys = [allk[i] for i in sorted(np.random.default_rng(16).choice(len(allk), size=len(allk) // 4, replace=False))]
    for key in keys:
        cu = sim[key]; r = rule[key]
        if T == "15": pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]
        else: pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]; E = {(l, m): e for l, m, e in H.CELLS}[(lay, M)]
        if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, L, s)
        p, F = fc[(lay, M, E, s)]
        best = min(cu.values()); reg = lambda q: cu[q] / best - 1
        U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
        k09 = sorted(k for b, k in cu if b == 0.9); sim09 = {(0.9, k) for k in k09}
        Jh = {}
        for K in k09:
            parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
            tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
            h = lambda b: min(Lam / (K * c1_of(Wt, b, ga)), 0.95)
            f = lambda b: max(1 - h(b) - tc * K * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
            for b in B:
                if (b, K) not in cu: continue
                Jc = c[(0.9, K)] * f(0.9) / f(b)
                Jh[(b, K)] = Jc + r5.penalty(p, F, K, c1_of(Wt, b, ga), Jc, (1 - b) * Wt, gb, env)
        rank = [q for q in sorted(Jh, key=Jh.get) if q not in sim09]
        for m in MS:
            chosen = sim09 | set(rank[:m])
            res[pl][f"screen-{m}"].append((reg(min(chosen, key=cu.get)), len(chosen)))
        res[pl]["model-only"].append((reg(min(Jh, key=Jh.get)), len(k09)))
        res[pl]["alg1"].append((reg((float(r["beta_v6"]), int(r["K_v6"]))), len(cu)))
        res[pl]["anchored"].append((reg((float(r["beta_v5"]), int(r["K_v5"]))), len(k09)))
        # coordinate descent from 0.7 (as baselines_budget.py)
        kline = lambda b: sorted(k for bb, k in cu if bb == b); bline = lambda k: sorted(b for b, kk in cu if kk == k)
        seen = set(); b = 0.7; k = None
        for _ in range(20):
            ks = kline(b); seen.update((b, x) for x in ks); k2 = min(ks, key=lambda x: cu[(b, x)])
            bs = bline(k2); seen.update((x, k2) for x in bs); b2 = min(bs, key=lambda x: cu[(x, k2)])
            if (b2, k2) == (b, k): break
            b, k = b2, k2
        res[pl]["coord"].append((reg((b, k)), len(seen)))
    print(f"Test {T} (post hoc, random quarter of the design questions, seed 16): model-screened simulation")
    for pl in sorted(res):
        print(f"== {pl}: {len(res[pl]['alg1'])} design questions")
        for m in ["alg1", "anchored", "model-only", "coord"] + [f"screen-{x}" for x in MS]:
            v = np.array(res[pl][m])
            print(f"   {m:12s} mean {100*v[:,0].mean():6.2f}%  max {100*v[:,0].max():6.1f}%  >2% {100*np.mean(v[:,0] > 0.02):5.1f}%  runs {v[:,1].mean():6.1f}")


if __name__ == "__main__":
    main()
