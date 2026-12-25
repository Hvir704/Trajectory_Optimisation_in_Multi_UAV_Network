"""method29 with replayed penalty curves instead of the queue price (26 Dec 2026, development): after every run the queues of the log are served again with all backhaul rates times exp(-2 + 0.5 i), i = 0..11, and the planner reads the penalty of a station from that curve (dyn/planner_r.c). The replays are NOT new design runs.
replay "sim": curve from runs of the same design with the rate multiplier mb (exact where no slice carries uploads at one station and backhaul at another; elsewhere the changed activity also touches flights a little)."""
import ctypes, os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from check_log_design import valid
from stag import first
import bo_warm
PR = ctypes.CDLL(os.path.join(HERE, "dyn", "libplanner_r.so"))
for f in ("run_new", "run_free", "predict2", "plan2"): getattr(PR, f).argtypes = getattr(nw.P, f).argtypes; getattr(PR, f).restype = getattr(nw.P, f).restype
PR.run_tab.argtypes = [nw.VP, nw.D]; GRID = np.exp(-2 + .5 * np.arange(12))
class LogsR(nw.Logs):
    def add(s, d, res):
        s.h.append(PR.run_new(*nw.log_of(s.n, res), *nw.ar(d), res[0][:, 0].copy())); o = res[0]; R0 = np.maximum(o[:, 0] - o[:, 1], 1e-9); t = np.ones((8, 12))
        for i, x in enumerate(GRID):
            if i != 4: q = type(s.n).run(s.n, d, 0, mb=x)[0]; t[:s.n.G, i] = np.clip((q[:, 0] - q[:, 1]) / R0, 1e-4, 1e4)
        t = np.minimum.accumulate(t, 1); t[:, 4] = 1; PR.run_tab(s.h[-1], np.ascontiguousarray(t))
    def swap(s, f, *a, **k):
        old = nw.P
        try: nw.P = type("X", (), {"plan2": PR.plan2, "predict2": PR.predict2, "run_free": PR.run_free, "hashd": old.hashd}); return f(*a, **k)
        finally: nw.P = old
    def plan(s, *a, **k): return s.swap(super().plan, *a, **k)
    def predict(s, d): return s.swap(super().predict, d)
    def close(s): return s.swap(super().close)
def run(n, buds, n1=10, n2=40, bmax=4, seed=0):
    n = bo_warm.record(n); t0 = time.time(); L = LogsR(n, 1); seen = set(); res = {}; cap = min(max(buds), n2); B = lambda: int(np.argmin([y.sum() for y in n.Y])); i = fail = 0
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
