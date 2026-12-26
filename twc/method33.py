"""Constrained per-station Bayesian optimisation (26 Dec 2026): the fair competitor when a reach margin is required. As bo_warm.warm ("sk"), but the ages stay as simulated and the reach margin of every station gets a Gaussian process of its own (log margin, same inputs); candidates are ranked by expected improvement over the best design
that keeps the margin, times the probability that all stations keep it (the usual constrained expected improvement, Gardner et al. 2014); while no design keeps the margin, by that probability alone. Start: the staggered runs of ours, filled up to six runs, as method32.stat."""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw, bo_warm as w, stag
from scipy.stats import norm
from bo_stations import GP, feats
from method31 import best
OK = 1 - 1e-9
def margins(n, d, out, q):
    """per station: sortie energy over the need of the farthest sensor with uploads q times as long; its minimum is method31.margin unless a sensor is unserved"""
    p = n.p; rm = np.array([np.hypot(*(n.X[n.a == g] - n.c[g]).T).max() for g in range(n.G)]); r = n.U * np.asarray(d[1]) / np.asarray(d[2]) / (2 * rm * p.Pf / p.v + q * p.Ph * p.B_bits / out[:, 8]); return np.where(out[:, 12] > 0, np.minimum(r, .5), r)
def watch(n, q):
    """every run at tour start 0 also stores the reach margins of the stations in n.R (by design)"""
    c = type(n)
    class W(c):
        def run(s, d, rep=0, **kw):
            r = c.run(s, d, rep, **kw)
            if rep == 0: s.R.setdefault(nw.hashd(s, d), margins(s, d, r[0], q))
            return r
    n.__class__ = W; n.R = {}; return n
def cont(n, buds, seed=0):
    """constrained Bayesian optimisation from the runs in n.D, n.Y, n.R (see bo_warm.record and watch) up to max(buds)"""
    t0 = time.time(); G = n.G; D, Y = n.D, n.Y; rng = np.random.default_rng(3000 + seed); Z = rng.standard_normal((128, G)); top = np.log(Y[0]) + 1.5; M = [GP() for _ in range(G)]; C = [GP() for _ in range(G)]; res = {}; mar = lambda: np.array([n.R[nw.hashd(n, d)] for d in D])
    def near(d, a, b):
        while True:
            z = w.mutate(rng, d, int(rng.integers(a, b + 1)))
            if w.valid(n, z): return z
    while len(D) < max(buds):
        F = feats(D, G); L = np.minimum(np.log(np.array(Y)), top); m = mar(); ok = m.min(1) >= OK; J = np.array([y.sum() for y in Y]); inc = J[ok].min() if ok.any() else None
        [M[g].fit(F[:, g], L[:, g]) for g in range(G)]; [C[g].fit(F[:, g], np.log(np.clip(m[:, g], .3, 3))) for g in range(G)]
        def ei(Q):
            f = feats(Q, G); c = [C[g](f[:, g]) for g in range(G)]; pf = np.prod([norm.cdf(a / np.maximum(b, 1e-6)) for a, b in c], 0)
            if inc is None: return pf
            p = [M[g](f[:, g]) for g in range(G)]; return pf * np.maximum(inc - sum(np.exp(p[g][0][:, None] + p[g][1][:, None] * Z[None, :, g]) for g in range(G)), 0).mean(1)
        o = np.argsort(np.where(ok, J, J + 1e12))[:5]; Q = [near(D[o[int(rng.integers(len(o)))]], 1, 8) for _ in range(1500)]; e = ei(Q); P = [(e[i], Q[i]) for i in np.argsort(-e)[:5]]
        for _ in range(3):
            X = [near(z, 1, 2) for _, z in P for _ in range(120)]; e = ei(X); P = [max([P[k]] + [(e[k * 120 + i], X[k * 120 + i]) for i in range(120)], key=lambda t: t[0]) for k in range(len(P))]
        P.sort(key=lambda t: -t[0]); z = next((z for _, z in P if nw.hashd(n, z) not in n.H), None)
        while z is None or nw.hashd(n, z) in n.H: z = near(D[o[0]], 1, 3)
        n.run(z, 0)
        if len(D) in buds: i = best(Y, mar().min(1)); res[len(D)] = (D[i], Y[i].sum(), time.time() - t0)
    return res
def stat(n, buds, q=1.4, seed=0):
    """the competitor: from the staggered runs, filled up to six"""
    n = w.record(watch(n, q)); t = time.time(); [n.run(d, 0) for d in stag.first(n)]; rng = np.random.default_rng(7)
    while len(n.D) < 6:
        z = w.mutate(rng, n.D[0], int(rng.integers(3, 11))); w.valid(n, z) and n.run(z, 0)
    t = time.time() - t; return {b: (d, J, s + t) for b, (d, J, s) in cont(n, buds, seed).items()}
def ours(n, buds, q=1.4, n2=40, seed=0):
    """OUR METHOD, final form with the margin: staggered start and prices to run n2 (method31.run), then the constrained statistical phase on all runs"""
    import method31; n = watch(n, q); r = method31.run(n, [b for b in buds if b <= n2] + ([n2] if n2 not in buds else []), n2=n2, seed=seed, q=q); t = max(x[2] for x in r.values())
    r = {b: v for b, v in r.items() if b in buds}; m = [b for b in buds if b not in r]
    if m: r.update({b: (d, J, s + t) for b, (d, J, s) in cont(n, m, seed).items()})
    return r
