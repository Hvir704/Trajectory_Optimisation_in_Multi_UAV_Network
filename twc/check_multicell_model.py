"""Can the paper's age formulas choose the shares of band and energy between ground stations without a simulation? (25 Dec 2026, exploratory, tables of check_multicell_headroom.)
Model of a cell: J_g = sum_k W_k D_k / (2 v f_k) + RBM delivery penalty (delay_rbm.relay_term_rbm); D_k = tour length of territory k, f_k = 1 - h_k - a_k - b'_k h_k; no simulation, nothing fitted;
a fleet that cannot reach the farthest sensor with a full buffer is excluded. Rules scored on replicates 3-4: model-all (shares, splits, fleets by the model); model-shares (shares by the model, split and
fleet of each cell by its table on replicates 1-2); search (everything by the table on replicates 1-2); two-rule (better of equal and load-proportional shares, by the table).
  python twc/check_multicell_model.py > twc/check_multicell_model.txt"""
import itertools, json, math, os, sys
from multiprocessing import Pool
from types import SimpleNamespace as NS
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np
from check_multicell_headroom import cells, score, N, SH, BE, KS, OUT, L
from coupled import v35
from theory_v3 import tour_len
import delay_rbm as dr


def model(job):
    (lay, M, E, seed, G, W, ga, gb), g = job; p0, F0, a, c = cells(lay, M, E, seed, G); o = np.where(a == g)[0]; X = np.asarray(F0.pos, float)[o]; w = np.asarray(F0.wi_base, float)[o]; h0 = c[g]; r = np.hypot(*(X - h0).T).max()
    H = np.full((len(SH), len(SH), len(BE), len(KS)), np.inf); F = NS(pos=X, wi_base=w)
    for ik, K in enumerate(KS):
        if K > len(o): continue
        P = [np.asarray(q) for q in v35.partition(X, h0, K, "kmeans") if len(q)]; D = [tour_len(X[q], h0) for q in P]; Wk = [w[q].sum() for q in P]; n = [len(q) for q in P]; tc = [2 * np.hypot(*(X[q].mean(0) - h0)) / p0.v for q in P]
        for iu, u in enumerate(SH):
            U = (1 - p0.rho) * p0.Emax * u / N; p = NS(rho=p0.rho, Emax=p0.Emax * u / N, lam_bits=p0.lam_bits, B_bits=p0.B_bits, Pf=p0.Pf, Ph=p0.Ph, v=p0.v, home=h0)
            for iw, ws in enumerate(SH):
                Wc = W * ws / N
                for ib, b in enumerate(BE):
                    C = b * Wc * math.log2(1 + ga / (b * Wc))
                    if U / K < 2 * p.Pf * r / p.v + p.Ph * p.B_bits / C: continue
                    J = 0
                    for Dk, Wt, nk, t in zip(D, Wk, n, tc): h = p.lam_bits * nk / C; ak = t * K * p.Pf / U; f = 1 - h - ak - ak * (p.Ph - p.Pf) / p.Pf * h; J += Wt * max(Dk, 1.0) / (2 * p.v * f) if f > .02 else np.inf
                    if np.isfinite(J): H[iu, iw, ib, ik] = J + dr.relay_term_rbm(p, F, K, C, 1.0, J, (1 - b) * Wc, gb)
    return job, H


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); T = {}
    for l in open(OUT): j, *r = json.loads(l); T[(tuple(j[0]), j[1])] = r
    with Pool(2) as p: HM = dict(p.imap_unordered(model, list(T), chunksize=1))
    np.save("/home/claude/out/multicell_model.npy", {k: v for k, v in HM.items()}, allow_pickle=True)
    rel = lambda a, b: 100 * math.log(a / b); out = []
    for x in dict.fromkeys(k[0] for k in T):
        G = x[4]; Ts = [np.array(T[(x, g)][3]) for g in range(G)]; A, B = score(Ts); H = [HM[(x, g)] for g in range(G)]; n = len(SH); C = [c for c in itertools.product(SH, repeat=G) if sum(c) == N]; m = np.array([T[(x, g)][0] for g in range(G)], float)
        near = lambda v: min(C, key=lambda c: sum((ci / N - vi) ** 2 for ci, vi in zip(c, v / v.sum()))); J = lambda Q, cu, cw: sum(Q[g][cu[g] - 1, cw[g] - 1] for g in range(G)); eq, ld = near(np.ones(G)), near(m); ref = J(B, ld, ld)
        Hm = [h.reshape(n, n, -1).min(2) for h in H]; Bm = [np.take_along_axis(t[:, :, 2:].mean(2).reshape(n, n, -1), h.reshape(n, n, -1).argmin(2)[..., None], 2)[..., 0] for t, h in zip(Ts, H)]
        _, su, sw = min((J(A, a, b), a, b) for a in C for b in C); _, mu, mw = min((J(Hm, a, b), a, b) for a in C for b in C); tw = min((eq, ld), key=lambda c: J(A, c, c))
        corr = np.corrcoef(np.concatenate([np.log(a[np.isfinite(h)]) - np.log(a[np.isfinite(h)]).mean() for a, h in zip(A, Hm)]), np.concatenate([np.log(h[np.isfinite(h)]) - np.log(h[np.isfinite(h)]).mean() for h in Hm]))[0, 1]
        r = [rel(J(B, tw, tw), ref), rel(J(Bm, mu, mw), ref), rel(J(B, mu, mw), ref), rel(J(B, su, sw), ref)]; out.append(r)
        print(f"{x[0]:17s} G {G} W {x[5]/1e3:4.0f} kHz, against load-proportional: two-rule {r[0]:+6.1f}; model-all {r[1]:+6.1f}; model-shares {r[2]:+6.1f}; search {r[3]:+6.1f} | energy model {mu} search {su}; band model {mw} search {sw}; corr of ln J over shares {corr:.2f}", flush=True)
    print("mean: two-rule %+.1f; model-all %+.1f; model-shares %+.1f; search %+.1f" % tuple(np.mean(out, 0)))
