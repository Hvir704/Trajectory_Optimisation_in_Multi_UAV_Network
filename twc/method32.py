"""Everything test 31 needs WITH THE SAME REACH MARGIN q on every side (26 Dec 2026). A design keeps the margin if every sensor can be reached when uploads take q times as long as in its own run (method31.margin).
ours(n, buds)  : method31.run, unchanged: staggered start, prices to run 40, per-station statistics after; designs without the margin cannot be returned.
stat(n, buds)  : the competitor. Per-station Bayesian optimisation (bo_warm.warm, "sk") from the same staggered runs, filled up to six runs as in test 29, with exactly the margin rule of our statistical phase: a run without the margin enters with three times its age, and is never returned.
refs(n)        : the five references of test 29 (C, C2, workload rule, staggered T and X), tuned on designs that keep the margin: a run without it counts three times its age."""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, bo_warm as w, stag
from method31 import margin, best, run as ours
OK = 1 - 1e-9
def stat(n, buds, q=1.4, seed=0):
    n = w.record(n); n.M = []; keep = []; base = n.run; t = time.time()
    def rec(d, rep=0, **kw):
        k = len(n.D); r = base(d, rep, **kw)
        if len(n.D) > k: n.M.append(margin(n, d, r[0], q)); keep.append(n.Y[-1].copy()); n.Y[-1] = n.Y[-1] * (1 if n.M[-1] >= OK else 3)
        return r
    n.run = rec; [n.run(d, 0) for d in stag.first(n)]; rng = np.random.default_rng(7)
    while len(n.D) < 6:
        z = w.mutate(rng, n.D[0], int(rng.integers(3, 11))); w.valid(n, z) and n.run(z, 0)
    w.warm(n, buds, "sk", seed); r = {}; t = time.time() - t
    for b in buds: j = best(keep[:b], n.M[:b]); r[b] = (n.D[j], keep[j].sum(), t)
    return r
def refs(n, q=1.4):
    from heldout29_final import refs as R; base = n.run
    def run(d, rep=0, **kw):
        r = base(d, rep, **kw); o = r[0]
        if margin(n, d, o, q) < OK: o = o.copy(); o[:, 0] *= 3
        return (o, *r[1:])
    n.run = run; out = R(n); n.run = base; return out
