"""method29 with a REACH MARGIN (26 Dec 2026). Finding of test 29: the search ends at designs whose sortie energy is only 1-9% above what the farthest sensor needs; in another simulator with slower uploads such a sensor is lost. Now every station must be able to reach its farthest sensor when uploads take q times as long as in the run
(q = 1.25 by default): the planner's reach test uses q times the buffer and no longer relaxes itself by what a run has served, and only designs that keep the margin, judged by the upload rate of their own run, can become the best one or be returned (if there is none yet, the one with the largest margin)."""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from check_log_design import valid
from stag import first
import bo_warm
def margin(n, d, out, q):
    """smallest ratio of sortie energy to the need of the farthest sensor with uploads q times as long; out: result of the run"""
    p = n.p; rm = np.array([np.hypot(*(n.X[n.a == g] - n.c[g]).T).max() for g in range(n.G)]); return float(np.min(n.U * np.asarray(d[1]) / np.asarray(d[2]) / (2 * rm * p.Pf / p.v + q * p.Ph * p.B_bits / out[:, 8]))) if not out[:, 12].any() else 0.
class LogsM(nw.Logs):
    q = 1.25
    def add(s, d, res): a = nw.log_of(s.n, res); a[-1][9] *= s.q; a[-1][11:11 + s.n.G] = 0; s.h.append(nw.P.run_new(*a, *nw.ar(d), res[0][:, 0].copy()))
def best(Y, M):
    Y, M = np.array([y.sum() for y in Y]), np.array(M); ok = M >= 1 - 1e-9; return int(np.argmin(np.where(ok, Y, np.inf))) if ok.any() else int(np.argmax(M))
def run(n, buds, n1=10, n2=40, bmax=4, seed=0, q=1.25):
    n = bo_warm.record(n); t0 = time.time(); L = LogsM(n, 1); L.q = q; seen = set(); res = {}; cap = min(max(buds), n2); i = fail = 0; n.M = []; base = n.run
    def rec(d, rep=0, **kw):
        k = len(n.D); r = base(d, rep, **kw)
        if len(n.D) > k: n.M.append(margin(n, d, r[0], q))
        return r
    n.run = rec
    def go(d):
        L.add(d, n.run(d, 0, ns=24)); seen.add(nw.hashd(n, d)); b = best(n.Y, n.M)
        if len(n.D) in buds: res[len(n.D)] = (n.D[b], n.Y[b].sum(), time.time() - t0)
    for d in first(n, bmax):
        if valid(n, d) and nw.hashd(n, d) not in seen: go(d)
    while len(n.D) < cap:
        e = len(n.D) >= n1; p, _, _ = L.plan(n.D[best(n.Y, n.M)], 40, ((0., 1., 2.)[i % 3] if e else 0.) + .5 * fail, rst=2 if e else 0, seed=i + 1 + 1000 * seed); i += 1
        if nw.hashd(n, p) in seen or not valid(n, p):
            fail += 1
            if fail > 12: break
            continue
        fail = 0; go(p)
    L.close(); t1 = time.time() - t0; todo = [b for b in buds if b not in res]
    if todo:
        """statistical phase: designs without the margin enter with a penalty on every station, so that expected improvement leaves them"""
        keep = [y.copy() for y in n.Y]; worst = max(y.sum() for y, m in zip(n.Y, n.M)); inner = n.run
        n.Y = [y * (1 if m >= 1 - 1e-9 else 3) for y, m in zip(keep, n.M)]
        def pen(d, rep=0, **kw):
            k = len(n.D); r = inner(d, rep, **kw)
            if len(n.D) > k: keep.append(n.Y[-1].copy()); n.Y[-1] = n.Y[-1] * (1 if n.M[-1] >= 1 - 1e-9 else 3)
            return r
        n.run = pen; bo_warm.warm(n, todo, "sk", seed); n.Y = keep
        for b in todo: j = best(keep[:b], n.M[:b]); res[b] = (n.D[j], keep[j].sum(), time.time() - t0)
    return res
