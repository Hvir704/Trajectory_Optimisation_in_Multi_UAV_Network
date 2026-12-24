"""Several ground stations: is there anything to gain from HOW band and energy are shared between them? (25 Dec 2026, exploratory, seen layouts and seeds, probe simulator dyn/coupled.c, fixed split per cell.)
G ground stations at the k-means centres of the sensors, each sensor served by its nearest one. Cell g gets a share u_g of the usable energy and w_g of the band (orthogonal bands; multiples of 1/12),
and its own split beta_g and fleet K_g: 4G - 2 decisions. J = sum_g J_g(u_g, w_g, beta_g, K_g). Table of J_g per cell; every rule below then uses the best beta_g, K_g of its cell for its shares.
Replicates = different starting points of the tours: choices are made on replicates 1-2 and scored on 3-4, so that picking the luckiest run does not count as a gain.
  python twc/check_multicell_headroom.py > twc/check_multicell_headroom.txt"""
import itertools, json, math, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np
from coupled import L, setting, tour_order, v35
N = 12; SH = range(1, 10); BE = (.2, .35, .5, .65, .8, .9); KS = range(1, 6); REP = 4; OUT = "/home/claude/out/multicell.jsonl"


def cells(lay, M, E, seed, G):
    p, F, _ = setting(lay, M, E, seed); X = np.asarray(F.pos, float); rng = np.random.default_rng(0); best = None
    for _ in range(20):
        c = X[rng.choice(len(X), G, replace=False)]
        for _ in range(100): a = np.argmin(((X[:, None] - c[None]) ** 2).sum(2), 1); c = np.array([X[a == g].mean(0) if (a == g).any() else c[g] for g in range(G)])
        s = ((X - c[a]) ** 2).sum()
        if best is None or s < best[0]: best = (s, a, c)
    return p, F, best[1], best[2]


def table(job):
    (lay, M, E, seed, G, W, ga, gb), g = job; p, F, a, c = cells(lay, M, E, seed, G); o = np.where(a == g)[0]; X = np.asarray(F.pos, float)[o]; w = np.asarray(F.wi_base, float)[o]; h = c[g]; T = np.full((len(SH), len(SH), REP, len(BE), len(KS)), np.inf); out = np.zeros(9)
    for ik, K in enumerate(KS):
        if K > len(o): continue
        parts = [np.asarray(q) for q in v35.partition(X, h, K, "kmeans")]; parts = [q[np.asarray(tour_order(X[q], h))] if len(q) else q for q in parts]
        for r in range(REP):
            s = [0]; t = []
            for q in parts: t += list(np.roll(q, -(r * len(q)) // REP)) if len(q) else []; s.append(len(t))
            s, t = np.array(s, np.int32), np.array(t, np.int32)
            for iu, u in enumerate(SH):
                U = (1 - p.rho) * p.Emax * u / N
                for iw, ws in enumerate(SH):
                    for ib, b in enumerate(BE):
                        par = np.array([p.v, p.Pf, p.Ph, p.lam_bits, p.B_bits, U, p.T_horizon, p.T_burnin, W * ws / N, ga, gb, 8100., 2., 0., 1.])
                        assert L.coupled(len(o), K, X[:, 0].copy(), X[:, 1].copy(), w.copy(), s, t, float(h[0]), float(h[1]), par, 0, b, 1.0, out) == 0; T[iu, iw, r, ib, ik] = out[0]
    return job, len(o), float(w.sum()), float(np.mean(np.hypot(*(X - h).T))), T.tolist()


def score(Ts):
    """Ts: per cell table; returns out-of-sample J for share vectors: choose beta, K on replicates 0-1, score on 2-3"""
    A = []; B = []
    for T in Ts:
        a = T[:, :, :2].mean(2); b = T[:, :, 2:].mean(2); n = a.shape[0]; i = a.reshape(n, n, -1).argmin(2); A.append(a.reshape(n, n, -1).min(2)); B.append(np.take_along_axis(b.reshape(n, n, -1), i[..., None], 2)[..., 0])
    return A, B


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); S = [(l, M, E, s, G, W, 1e8, 1e8) for l, M, E, s in (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262)) for G in (3, 4) for W in (2e5, 1e6)]
    jobs = [(x, g) for x in S for g in range(x[4])]; D = {}
    if os.path.exists(OUT):
        for l in open(OUT): j, *r = json.loads(l); D[(tuple(j[0]), j[1])] = r
    with Pool(2) as p, open(OUT, "a") as fh:
        for j, *r in p.imap_unordered(table, [j for j in jobs if j not in D], chunksize=1): D[j] = r; fh.write(json.dumps([j, *r]) + "\n"); fh.flush()
    rel = lambda a, b: 100 * math.log(a / b); allr = []
    for x in S:
        G = x[4]; R = [D[(x, g)] for g in range(G)]; A, B = score([np.array(r[3]) for r in R]); C = [c for c in itertools.product(SH, repeat=G) if sum(c) == N]; m = np.array([r[0] for r in R], float); sw = np.array([r[1] for r in R])
        near = lambda v: min(C, key=lambda c: sum((ci / N - vi) ** 2 for ci, vi in zip(c, v / v.sum()))); J = lambda T, cu, cw: sum(T[g][cu[g] - 1, cw[g] - 1] for g in range(G))
        eq, ld = near(np.ones(G)), near(m); bst = lambda T: min(((J(T, cu, cw), cu, cw) for cu in C for cw in C)); _, bu, bw = bst(A)
        ou = min(C, key=lambda c: J(A, c, ld)); ow = min(C, key=lambda c: J(A, ld, c)); r0 = J(B, ld, ld); r = [rel(J(B, a, b), r0) for a, b in ((eq, eq), (ou, ld), (ld, ow), (bu, bw))]; allr.append(r)
        print(f"{x[0]:17s} G {G} W {x[5]/1e3:4.0f} kHz sensors {[int(v) for v in m]} mean radius km {[round(q[2]/1e3,1) for q in R]}: against load-proportional shares (100 ln): equal {r[0]:+6.1f}, energy optimised {r[1]:+6.1f}, band optimised {r[2]:+6.1f}, both {r[3]:+6.1f}; load {ld}, best energy {bu}, best band {bw}", flush=True)
    print("mean over the settings: equal %+.1f, energy optimised %+.1f, band optimised %+.1f, both %+.1f" % tuple(np.mean(allr, 0)))
