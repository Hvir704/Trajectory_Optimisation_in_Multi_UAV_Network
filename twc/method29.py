"""THE METHOD AS THE PAPER WOULD DESCRIBE IT (26 Dec 2026), in three stages on one list of runs.
1 pattern    : staggered band maps with b = 1 .. min(4, S // G) backhaul slices per station, energy and fleets from the collection model (stag.first): 3 or 4 runs.
2 prices     : log-priced plans, every station from its nearest log; up to run 10 plain greedy plans, then also plans that prefer little-known designs and plans from two shaken copies; up to run 40.
3 statistics : per-station Gaussian processes on all runs (bo_warm.warm), from run 41 on.
run(n, buds): n any object with the interface of network.Net; returns {b: (design, age at tour start 0, seconds)}."""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from check_log_design import valid
from stag import first
import bo_warm
def run(n, buds, n1=10, n2=40, bmax=4, seed=0):
    n = bo_warm.record(n); t0 = time.time(); L = nw.Logs(n, 1); seen = set(); res = {}; cap = min(max(buds), n2); B = lambda: int(np.argmin([y.sum() for y in n.Y])); i = fail = 0
    def go(d):
        L.add(d, n.run(d, 0, ns=24)); seen.add(nw.hashd(n, d))
        if len(n.D) in buds: res[len(n.D)] = (n.D[B()], n.Y[B()].sum(), time.time() - t0)
    for d in first(n, bmax):
        if valid(n, d) and nw.hashd(n, d) not in seen: go(d)
    while len(n.D) < cap:
        e = len(n.D) >= n1; q, _, _ = L.plan(n.D[B()], 40, ((0., 1., 2.)[i % 3] if e else 0.) + .5 * fail, rst=2 if e else 0, seed=i + 1 + 1000 * seed); i += 1
        if nw.hashd(n, q) in seen or not valid(n, q):
            fail += 1
            if fail > 12: break
            continue
        fail = 0; go(q)
    L.close(); t1 = time.time() - t0
    if max(buds) > len(n.D): res.update({b: (d, J, s + t1) for b, (d, J, s) in bo_warm.warm(n, [b for b in buds if b not in res], "sk", seed).items()})
    return res
