"""Baselines at a matched simulation budget (post hoc on the scored data of tests 14 and 15).

Question a reviewer will ask: if a designer can run the simulator, how does Algorithm 1 compare with searching the
(split, fleet size) grid directly on simulated GS-side age? One simulator run at (split, fleet size) gives both the
collection age and, by replaying its trace through the backhaul model, the GS-side age; so the cost of a method is the
number of distinct grid points it simulates for one design question (instance, g_a, W_t, g_b, path loss). Every value
a search method "simulates" is looked up in the test's runs file, which is exactly what the simulator returns there.

Methods (cost = distinct grid points simulated):
  exhaustive        all points; regret 0 by definition (the reference of every regret here)
  alg1              Algorithm 1 (rule v6): collection age at all points + corrected delay model
  anchored          rule v5: collection curve at 0.9 and at its chosen split
  basic             rule v2: collection curve at 0.9 and at its chosen split
  tvt               split 0.9, fleet by collection age
  fixed-b+simK      fixed split b in {0.5, 0.7}, fleet by simulated GS-side age along that split
  basic-b+simK      basic rule's split, fleet by simulated GS-side age (+ the 0.9 anchor curve)
  anchored-b+simK   anchored variant's split, fleet by simulated GS-side age (+ the 0.9 anchor curve)
  coord             coordinate descent on simulated GS-side age from split 0.7: fleet line, split line, ... to a fixed point
  hill              steepest descent over the 4-neighbourhood on the grid from (0.7, median fleet size)
  random-N          N distinct grid points uniformly at random (mean over 20 draws)
  bo-N              Gaussian-process Bayesian optimisation, 5 random starts + expected improvement to N points
                    (ARD squared-exponential kernel on (split, log fleet size) scaled to [0,1], length-scales by
                    marginal likelihood over {0.1, 0.2, 0.4, 0.8}^2, log age standardised; mean over 5 draws)
Usage: python twc/baselines_budget.py 14|15"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import csv

T = sys.argv[1]; BO = "nobo" not in sys.argv
H = __import__(f"heldout{T}_delivery")


def gp_bo(pts, f, budget, rng, n0=5):
    X = np.array([[b, math.log(k)] for b, k in pts], float)
    X = (X - X.min(0)) / np.maximum(X.max(0) - X.min(0), 1e-9)
    idx = list(rng.choice(len(pts), size=min(n0, len(pts)), replace=False))
    y = {i: math.log(f(pts[i])) for i in idx}
    from scipy.stats import norm
    while len(idx) < min(budget, len(pts)):
        Xi = X[idx]; yi = np.array([y[i] for i in idx]); mu0, sd0 = yi.mean(), max(yi.std(), 1e-9); z = (yi - mu0) / sd0
        best = None
        for l1 in (0.1, 0.2, 0.4, 0.8):
            for l2 in (0.1, 0.2, 0.4, 0.8):
                d = ((Xi[:, None, :] - Xi[None, :, :]) / np.array([l1, l2])) ** 2
                Kxx = np.exp(-0.5 * d.sum(-1)) + 1e-4 * np.eye(len(idx))
                try: L = np.linalg.cholesky(Kxx)
                except np.linalg.LinAlgError: continue
                al = np.linalg.solve(L.T, np.linalg.solve(L, z))
                ll = -0.5 * z @ al - np.log(np.diag(L)).sum()
                if best is None or ll > best[0]: best = (ll, l1, l2, L, al)
        _, l1, l2, L, al = best
        rest = [i for i in range(len(pts)) if i not in y]
        Xr = X[rest]; d = ((Xr[:, None, :] - Xi[None, :, :]) / np.array([l1, l2])) ** 2; Ks = np.exp(-0.5 * d.sum(-1))
        m = Ks @ al; v = np.linalg.solve(L, Ks.T); s = np.sqrt(np.maximum(1 - (v * v).sum(0), 1e-12))
        g = (z.min() - m) / s; ei = s * (g * norm.cdf(g) + norm.pdf(g))
        j = rest[int(np.argmax(ei))]; idx.append(j); y[j] = math.log(f(pts[j]))
    jb = min(idx, key=lambda i: y[i]); return pts[jb], len(idx)


def main():
    if T == "14": sim, col = H.load_runs("relay")
    else: sim, col = H.load_runs()
    rule = {}
    for r in csv.DictReader(open(H.RULE, newline="")):
        if T == "14": key = (r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]), float(r["gb"]), r["env"])
        else: key = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]), float(r["gb"]), r["env"])
        rule[key] = r
    B = H.BETAS; res = defaultdict(lambda: defaultdict(list)); rng = np.random.default_rng(2026)
    for key, cu in sorted(sim.items()):
        if len({b for b, _ in cu}) < len(B) or key not in rule: continue
        pl = key[0]; c = col[key[:6] if T == "14" else key[:7]]; r = rule[key]; best = min(cu.values())
        reg = lambda q: cu[q] / best - 1
        kline = lambda b: sorted(k for bb, k in cu if bb == b)
        bline = lambda k: sorted(b for b, kk in cu if kk == k)
        pts = sorted(cu)
        def add(name, q, cost): res[pl][name].append((reg(q), cost))
        n = len(pts); add("exhaustive", min(cu, key=cu.get), n)
        add("alg1", (float(r["beta_v6"]), int(r["K_v6"])), n)
        n09 = len(kline(0.9))
        for nm, bk, kk in (("anchored", "beta_v5", "K_v5"), ("basic", "beta_v2", "K_v2")):
            b = float(r[bk]); add(nm, (b, int(r[kk])), n09 + (len(kline(b)) if b != 0.9 else 0))
            q = min(((b, k) for k in kline(b)), key=cu.get)
            add(nm + "-b+simK", q, n09 + (len(kline(b)) if b != 0.9 else 0))
        add("tvt", (0.9, int(r["K0"])), n09)
        for b0 in (0.5, 0.7):
            add(f"fixed{b0}+simK", min(((b0, k) for k in kline(b0)), key=cu.get), len(kline(b0)))
        def coord(b, k=None, seen=None):
            seen = set() if seen is None else set(seen)
            for _ in range(20):
                ks = kline(b); seen.update((b, x) for x in ks); k2 = min(ks, key=lambda x: cu[(b, x)])
                bs = bline(k2); seen.update((x, k2) for x in bs); b2 = min(bs, key=lambda x: cu[(x, k2)])
                if (b2, k2) == (b, k): break
                b, k = b2, k2
            return (b, k), len(seen)
        add("coord", *coord(0.7))
        add("coord-0.5", *coord(0.5))
        a09 = {(0.9, x) for x in kline(0.9)}
        add("tvt+coord", *coord(0.9, None, a09))
        for nm, bk in (("anchored+coord", "beta_v5"), ("basic+coord", "beta_v2")):
            b = float(r[bk]); add(nm, *coord(b, None, a09))
        # hill climbing over the 4-neighbourhood
        ks7 = kline(0.7); q = (0.7, ks7[len(ks7) // 2]); seen = {q}
        while True:
            bi = B.index(q[0]); kl = kline(q[0]); ki = kl.index(q[1]); nb = []
            for db in (-1, 1):
                if 0 <= bi + db < len(B) and (B[bi + db], q[1]) in cu: nb.append((B[bi + db], q[1]))
            for dk in (-1, 1):
                if 0 <= ki + dk < len(kl): nb.append((q[0], kl[ki + dk]))
            seen.update(nb); q2 = min(nb + [q], key=cu.get)
            if q2 == q: break
            q = q2
        add("hill", q, len(seen))
        for N in (10, 20, 40):
            rr = []
            for _ in range(20):
                sel = rng.choice(len(pts), size=min(N, len(pts)), replace=False)
                rr.append(reg(min((pts[i] for i in sel), key=cu.get)))
            res[pl][f"random-{N}"].append((float(np.mean(rr)), min(N, len(pts))))
        for N in ((10, 20, 40) if BO else ()):
            rr = []; cc = []
            for _ in range(5):
                q, used = gp_bo(pts, lambda p: cu[p], N, rng); rr.append(reg(q)); cc.append(used)
            res[pl][f"bo-{N}"].append((float(np.mean(rr)), float(np.mean(cc))))
    order = ["exhaustive", "alg1", "anchored", "basic", "tvt", "fixed0.5+simK", "fixed0.7+simK", "basic-b+simK",
             "anchored-b+simK", "coord", "coord-0.5", "tvt+coord", "anchored+coord", "basic+coord", "hill", "random-10", "random-20", "random-40", "bo-10", "bo-20", "bo-40"]
    print(f"Test {T} (post hoc): regret against the grid optimum vs simulator runs per design question")
    print(f"{'method':18s} " + " | ".join(f"{pl:>34s}" for pl in sorted(res)))
    print(f"{'':18s} " + " | ".join(f"{'mean %':>8s} {'max %':>7s} {'runs':>7s} {'>2% (%)':>8s}" for _ in res))
    for m in order:
        if not res[next(iter(res))][m]: continue
        cells = []
        for pl in sorted(res):
            v = np.array(res[pl][m]); cells.append(f"{100*v[:,0].mean():8.2f} {100*v[:,0].max():7.1f} {v[:,1].mean():7.1f} {100*np.mean(v[:,0] > 0.02):8.1f}")
        print(f"{m:18s} " + " | ".join(cells))
    for pl in sorted(res):
        print(f"{pl}: {len(res[pl]['alg1'])} design questions; grid points per question mean {np.mean([c for _, c in res[pl]['exhaustive']]):.1f}")


if __name__ == "__main__":
    main()
