"""Third version of the log-priced design (new code, 25 Dec 2026). Runs 1-n1: as ours2 (light: the planner alone). After that the error of the log-priced prediction is LEARNED: for station g
     ln J_g(d) = ln p_g(d; log of the best design) + e_g(d),   e_g a Gaussian process over the station's inputs (bo_stations.feats), trained on the errors of that prediction at ALL designs run so far.
When the best design changes, the predictions and errors are recomputed from its log. Candidates: plans of the planner (allowances 0, 1, 2, two shaken restarts) and random changes of the five best designs, then local ascent of the expected improvement
of sum_g J_g, as in bo_stations.bo. A Gaussian process with a prior mean is standard; what is ours is the mean, the prediction read from one run's log. With the prediction replaced by a constant this is the grey-box competitor with a better first phase."""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from check_log_design import valid, mutate
from bo_stations import GP, feats


def ours3(n, d0, buds, n1=10, seed=0, prior=True, run=None, ncand=800, nloc=80):
    """run(design) -> (ages per station, result for nw.log_of); default: dyn/network.c, tour start 0"""
    if run is None: run = lambda d: (lambda r: (r[0][:, 0], r))(n.run(d, 0, ns=24))
    rng = np.random.default_rng(2000 + seed); G = n.G; D = []; Y = []; seen = set(); res = {}; t0 = time.time(); cap = max(buds); Z = rng.standard_normal((128, G)); L = nw.Logs(n, 2); one = {}
    def go(d):
        y, r = run(d); D.append(d); Y.append(np.asarray(y).copy()); seen.add(nw.hashd(n, d))
        if len(L.h) < 64: L.add(d, r)
        if Y[-1].sum() <= min(y.sum() for y in Y): one["L"] and one["L"].close() if "L" in one else None; one["L"] = nw.Logs(n, 1); one["L"].add(d, r)
        if len(D) in buds: i = int(np.argmin([y.sum() for y in Y])); res[len(D)] = (D[i], Y[i].sum(), time.time() - t0)
    best = lambda: D[int(np.argmin([y.sum() for y in Y]))]
    def near(d, a, b):
        while True:
            q = mutate(rng, d, int(rng.integers(a, b + 1)))
            if valid(n, q): return q
    go(d0); i = fail = 0
    while len(D) < min(n1, cap):
        q, _, _ = L.plan(best(), 40, .5 * fail, seed=i + 1); i += 1
        if nw.hashd(n, q) in seen or not valid(n, q):
            fail += 1
            if fail > 12: q = near(best(), 1, 3)
            else: continue
        fail = 0; go(q)
    M = [GP() for _ in range(G)]; top = np.log(Y[0]) + 1.5
    while len(D) < cap:
        def mean(Q): return np.minimum(np.log(np.maximum(np.array([one["L"].predict(q) for q in Q]), 1e-9)), top) if prior else np.zeros((len(Q), G))
        F = feats(D, G); Y1 = np.minimum(np.log(np.array(Y)), top); E = Y1 - mean(D); b = min(y.sum() for y in Y); [M[g].fit(F[:, g], E[:, g]) for g in range(G)]
        def ei(Q):
            f = feats(Q, G); m = mean(Q); p = [M[g](f[:, g]) for g in range(G)]; return np.maximum(b - sum(np.exp(m[:, g] + p[g][0])[:, None] * np.exp(p[g][1][:, None] * Z[None, :, g]) for g in range(G)), 0).mean(1)
        o = np.argsort([y.sum() for y in Y])[:5]; Q = [near(D[o[int(rng.integers(len(o)))]], 1, 8) for _ in range(ncand)]
        for k in (0., 1., 2.): q, _, _ = L.plan(D[o[0]], 40, k, rst=2, seed=len(D) * 3 + int(k)); valid(n, q) and Q.append(q)
        e = ei(Q); P = [(e[j], Q[j]) for j in np.argsort(-e)[:5]]
        for _ in range(3):
            R = [near(q, 1, 2) for _, q in P for _ in range(nloc)]; e = ei(R); P = [max([P[k]] + [(e[k * nloc + j], R[k * nloc + j]) for j in range(nloc)], key=lambda t: t[0]) for k in range(len(P))]
        P.sort(key=lambda t: -t[0]); q = next((q for _, q in P if nw.hashd(n, q) not in seen), None)
        while q is None or nw.hashd(n, q) in seen: q = near(D[o[0]], 1, 3)
        go(q)
    L.close(); one["L"].close(); return res
