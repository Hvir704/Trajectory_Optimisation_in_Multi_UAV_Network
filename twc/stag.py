"""Log-priced design started from staggered band maps (26 Dec 2026). The first runs are the staggered maps with b = 1 .. min(bmax, S // G) backhaul slices per station (each used for uploads by all other stations), energy and fleets from the collection model alone
(check_log_design.start); all logs are kept, then the planner goes on from the best, as ours2 with the nearest log. No tuning of the staggered maps."""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from check_log_design import start, valid
def smap(G, S, b):
    U = np.ones((G, S), np.int32)
    for g in range(G): U[g, g * b:(g + 1) * b] = 2
    return U
def first(n, bmax=4): return [(smap(n.G, n.S, b), *start(n, n.S - b, b)[0][1:]) for b in range(1, min(bmax, n.S // n.G) + 1)]
def ours_s(n, buds, bmax=4, kaps=(0., 1., 2.), near=1, rst=2, ns=24, shake=6, init=None):
    t0 = time.time(); L = nw.Logs(n, near); seen = set(); res = {}; cnt = 0; best = (np.inf, None); i = fail = 0; cap = max(buds)
    def go(d):
        nonlocal cnt, best
        r = n.run(d, 0, ns=ns); cnt += 1; L.add(d, r); seen.add(nw.hashd(n, d)); J = r[0][:, 0].sum(); best = min(best, (J, d), key=lambda z: z[0])
        if cnt in buds: res[cnt] = (best[1], best[0], time.time() - t0)
    for d in (init or first(n, bmax)):
        if valid(n, d) and nw.hashd(n, d) not in seen and cnt < cap: go(d)
    while cnt < cap and len(L.h) < 64:
        q, _, _ = L.plan(best[1], 40, kaps[i % len(kaps)] + .5 * fail, rst=rst, shake=shake, seed=i + 1); i += 1
        if nw.hashd(n, q) in seen or not valid(n, q):
            fail += 1
            if fail > 12: break
            continue
        fail = 0; go(q)
    L.close(); [res.setdefault(b, (best[1], best[0], time.time() - t0)) for b in buds]; return res
