"""A stopping rule with a certificate for the screened search (post hoc, 20 Dec 2026; DELIVERY_THEORY 10ai).
Proposition prop:screen bounds the screened search by the model's error near the optimum, but that error is unknown
before the runs, so m (the number of screened points) has no principled value. Here the search is made sequential and
stops when every unsimulated point is certified no better than the best simulated one.
Let eps(x) = ln J_hat_s(x) - ln J(x) (log error of the anchored model surface of Algorithm 2) and suppose it varies
slowly over the grid: |eps(x) - eps(y)| <= L_b |i_b(x) - i_b(y)| + L_k |i_k(x) - i_k(y)|, with i_b, i_k the grid
indices of the split and the fleet size. For a simulated set S, every x not in S then has
    ln J(x) >= LB(x) = ln J_hat_s(x) - min_{s in S} [eps(s) + L_b |di_b| + L_k |di_k|].
Sequential certified search: start with the anchor line beta = 0.9 (as Algorithm 2); while min_{x not in S} LB(x) <
min_S ln J, simulate argmin LB; return argmin_S J. If the assumption holds, the result is the exact grid optimum (every
unsimulated x has J(x) >= e^{LB(x)} >= min_S J). L_b, L_k are calibrated on part of test 16 (seeds 236, 237, 241, 242)
as a quantile q of the neighbour differences of eps over the points within a factor 2 of the optimum, then the rule is
run on the other test-16 seeds and on test 17 (the second, independently written simulator, seeds 246, 247).
Test 16b was built for cluster patrol only (the build was stopped for time; certified_stop_data_16b_partial.csv).
All of these data were seen before (tests 16-17 scored in Nov/Dec); this is a post hoc analysis, not a held-out test.
  python twc/certified_stop.py build 16a   (and 16b,17a,17b; writes certified_stop_data_<which>.csv, a row per grid point)
  python twc/certified_stop.py > twc/certified_stop.txt"""
import math, os, sys, csv
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
DATA = os.path.join(HERE, "certified_stop_data.csv")
CAL_SEEDS = {236, 237, 241, 242}


def build(which):
    import heldout16_baselines as h, heldout17_sim2 as s17
    h._setup()
    import theory_v35 as v35, split_rule_v5 as r5
    from theory_v3 import field
    out = open(DATA.replace(".csv", f"_{which}.csv"), "w", newline=""); wr = csv.writer(out)
    wr.writerow(["test", "part", "planner", "layout", "M", "E", "seed", "ga", "Wt", "gb", "env", "beta", "K", "ib", "ik", "Jhat", "J"])
    for test, part in [(w[:2], w[2]) for w in which.split(",")]:
        if test == "16": P = h.PART[part]; runs = h.files(part)[0]
        else: P = s17.PART[part]; runs = s17.files(part)[1]
        sim, col = h.load_runs(P, runs)
        keys = sorted(k for k in sim if len({b for b, _ in sim[k]}) == len(h.BETAS))
        fc = {}; n = 0; tcc = {}
        for key in keys:
            cu = sim[key]; c = col[key[:7]]; pl, lay, M, E, s, ga, Wt, gb, env = key
            if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, h.side(lay), s)
            p, F = fc[(lay, M, E, s)]
            U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
            kg = sorted({k for _, k in cu}); k09 = sorted(k for b, k in cu if b == 0.9)
            for K in k09:
                if (lay, M, E, s, K) not in tcc:
                    parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
                    tcc[(lay, M, E, s, K)] = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
                tc = tcc[(lay, M, E, s, K)]
                hh = lambda b: min(Lam / (K * h.c1_of(Wt, b, ga)), 0.95)
                f = lambda b: max(1 - hh(b) - tc * K * (p.Pf + (p.Ph - p.Pf) * hh(b)) / U, 0.02)
                for ib, b in enumerate(h.BETAS):
                    if (b, K) not in cu: continue
                    Jc = c[(0.9, K)] * f(0.9) / f(b)
                    Jh = Jc + r5.penalty(p, F, K, h.c1_of(Wt, b, ga), Jc, (1 - b) * Wt, gb, env)
                    wr.writerow([test, part, pl, lay, M, E, s, ga, Wt, gb, env, b, K, ib, kg.index(K), Jh, cu[(b, K)]])
            n += 1
        print(test, part, n, "questions", flush=True)
    out.close()


def load():
    Q = defaultdict(dict)
    import glob
    for r in (r for fn in sorted(glob.glob(DATA.replace(".csv", "_*.csv"))) for r in csv.DictReader(open(fn))):
        key = tuple(r[c] for c in ("test", "part", "planner", "layout", "M", "E", "seed", "ga", "Wt", "gb", "env"))
        Q[key][(int(r["ib"]), int(r["ik"]))] = (float(r["Jhat"]), float(r["J"]), float(r["beta"]))
    # keep complete grids only (a build stopped early leaves its last question partial)
    full = lambda g: all(sum(1 for x in g if x[1] == ik) == 10 for ik in {x[1] for x in g})
    return {k: g for k, g in Q.items() if full(g)}


def calibrate(Q, q):
    """quantile q of |eps(x) - eps(y)| for grid neighbours at distance d = 1..4 along each axis, over points within a
    factor 2 of the optimum, calibration seeds only. Returns (c, L_b, L_k) of the bound c + L_b |di_b| + L_k |di_k|:
    slopes from the d = 1 and d = 4 quantiles, offset c the larger of the two intercepts (c = 0 gives the pure
    Lipschitz form with L = the d = 1 quantile)."""
    qs = {}
    for axis in ("b", "k"):
        D = defaultdict(list)
        for key, g in Q.items():
            if int(key[6]) not in CAL_SEEDS: continue
            Js = min(v[1] for v in g.values())
            eps = {x: math.log(v[0]) - math.log(v[1]) for x, v in g.items() if v[1] <= 2 * Js}
            for (ib, ik), e in eps.items():
                for d in (1, 2, 3, 4):
                    y = (ib + d, ik) if axis == "b" else (ib, ik + d)
                    if y in eps: D[d].append(abs(eps[y] - e))
        qs[axis] = {d: float(np.quantile(v, q)) for d, v in D.items()}
    Lb = max((qs["b"][4] - qs["b"][1]) / 3, 0.0); Lk = max((qs["k"][4] - qs["k"][1]) / 3, 0.0)
    return (max(qs["b"][1] - Lb, qs["k"][1] - Lk), Lb, Lk), (0.0, qs["b"][1], qs["k"][1])


def run_rule(g, c, Lb, Lk):
    X = list(g); lJh = {x: math.log(g[x][0]) for x in X}; lJ = {x: math.log(g[x][1]) for x in X}
    S = {x for x in X if g[x][2] == 0.9}
    ib = np.array([x[0] for x in X]); ik = np.array([x[1] for x in X]); lh = np.array([lJh[x] for x in X])
    while True:
        Sl = list(S); sb = np.array([x[0] for x in Sl]); sk = np.array([x[1] for x in Sl])
        es = np.array([lJh[x] - lJ[x] for x in Sl])
        bound = (es[None, :] + c + Lb * np.abs(ib[:, None] - sb[None, :]) + Lk * np.abs(ik[:, None] - sk[None, :])).min(axis=1)
        LB = lh - bound
        best = min(lJ[x] for x in S)
        cand = [(LB[n], X[n]) for n in range(len(X)) if X[n] not in S]
        if not cand: break
        lb, x = min(cand)
        if lb >= best: break
        S.add(x)
    xb = min(S, key=lambda x: lJ[x]); Js = min(lJ.values())
    return len(S), math.exp(lJ[xb] - Js) - 1


def screen(g, m):
    X = list(g); A = {x for x in X if g[x][2] == 0.9}
    rank = sorted((x for x in X if x not in A), key=lambda x: (g[x][0], x))
    S = A | set(rank[:m]); Js = min(v[1] for v in g.values())
    return len(S), min(g[x][1] for x in S) / Js - 1


def assumption_holds(g, c, Lb, Lk):
    """does the bound on eps differences hold between all pairs of points within a factor 2 of the optimum?"""
    Js = min(v[1] for v in g.values()); X = [x for x in g if g[x][1] <= 2 * Js]; e = np.array([math.log(g[x][0]) - math.log(g[x][1]) for x in X])
    ib = np.array([x[0] for x in X]); ik = np.array([x[1] for x in X])
    D = c * ((ib[:, None] != ib[None, :]) | (ik[:, None] != ik[None, :])) + Lb * np.abs(ib[:, None] - ib[None, :]) + Lk * np.abs(ik[:, None] - ik[None, :])
    return bool((np.abs(e[:, None] - e[None, :]) <= D + 1e-12).all())


def main():
    Q = load()
    print(__doc__.split("\n")[0])
    print(f"{len(Q)} design questions; calibration seeds {sorted(CAL_SEEDS)} "
          f"({sum(int(k[6]) in CAL_SEEDS for k in Q)} questions)")
    groups = [("test 16, other seeds", lambda k: k[0] == "16" and int(k[6]) not in CAL_SEEDS),
              ("test 17 (simulator 2)", lambda k: k[0] == "17")]
    for q in (0.9, 0.95, 0.99):
        for form, (c, Lb, Lk) in zip(("offset + slope", "Lipschitz"), calibrate(Q, q)):
            print(f"\nquantile {q}, {form}: c = {c:.4f}, L_b = {Lb:.4f}, L_k = {Lk:.4f} (log units; per grid step)")
            for name, sel in groups:
                for pl in ("cluster_patrol", "cyc"):
                    ks = [k for k in Q if sel(k) and k[2] == pl]
                    if not ks: continue
                    R = np.array([run_rule(Q[k], c, Lb, Lk) for k in ks]); S10 = np.array([screen(Q[k], 10) for k in ks])
                    hold = np.mean([assumption_holds(Q[k], c, Lb, Lk) for k in ks]); grid = np.mean([len(Q[k]) for k in ks])
                    print(f"   {name:22s} {pl:14s} {len(ks):4d} q, grid {grid:5.1f}: certified stop runs mean {R[:,0].mean():5.1f} "
                          f"(median {np.median(R[:,0]):.0f}, max {R[:,0].max():.0f}), regret mean {100*R[:,1].mean():.3f}% max "
                          f"{100*R[:,1].max():.2f}%, exact {100*np.mean(R[:,1]==0):.1f}% | screen-10 runs {S10[:,0].mean():.1f}, "
                          f"regret mean {100*S10[:,1].mean():.3f}% max {100*S10[:,1].max():.2f}%, exact {100*np.mean(S10[:,1]==0):.1f}% "
                          f"| assumption holds within 2J* {100*hold:.1f}%", flush=True)


if __name__ == "__main__":
    build(sys.argv[2]) if sys.argv[1:2] == ["build"] else main()
