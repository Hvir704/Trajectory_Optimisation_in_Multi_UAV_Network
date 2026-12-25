"""TWC held-out test 26: log-priced design of several ground stations that reuse one band and share one energy inventory (HELDOUT26_STATIONS.md).
  python twc/heldout26_stations.py dev        development replay on seen seeds (bars were set on it)
  python twc/heldout26_stations.py run        the registered runs: writes heldout26_runs.csv, no verdicts printed
  python twc/heldout26_stations.py score      verdicts from heldout26_runs.csv"""
import csv, json, os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from check_log_design import start, ours2, evo, conventional, enc
from check_log_links import full
from check_log_reference import ref2
LIGHT, MID = dict(kaps=(0.,), near=2, ns=24), dict(near=2, ns=24, rst=2); CE = (10, 40, 80, 320, 640); P8 = (1e8, 1e8)
X = lambda part, lays, Gs, gains: [(part, l, G, W, *g) for l in lays for G in Gs for W in (2e5, 1e6) for g in gains]
REG = X("a", [("paper", 200, 3.0e6, s) for s in range(272, 278)], (3, 4), (P8,)) + X("b", [("ring", 200, 3.0e6, s) for s in (278, 279)] + [("core", 200, 3.0e6, s) for s in (280, 281)], (3, 4), (P8,)) \
    + X("c", [("paper", 200, 3.0e6, s) for s in (282, 283)], (5,), (P8, (1e7, 1e9))) + X("d", [("real:chicago_aot", 93, 3.46e6, 284), ("real:metr_la", 151, 3.04e6, 285)], (3, 4), (P8, (1e7, 1e9)))
DEV = X("a", [("paper", 200, 3.0e6, s) for s in (2, 3)], (3, 4), (P8,)) + X("b", [("ring", 200, 3.0e6, 1), ("core", 200, 3.0e6, 1)], (3, 4), (P8,)) + X("c", [("paper", 200, 3.0e6, 1)], (5,), (P8, (1e7, 1e9))) \
    + X("d", [("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262)], (3, 4), ((1e7, 1e9),))
COL = "part layout M E seed G W ga gb method runs J served seconds design".split()
def job(a):
    part, lay, G, W, ga, gb = a; n = nw.Net(*lay, G, W, ga, gb); d0, ok = start(n); R = []
    def add(m, k, d, t=0.): J, s = full(n, d); R.append([part, *lay, G, W, ga, gb, m, k, repr(J), int(s), round(t, 3), json.dumps(enc(d))])
    add("start", 1, d0)
    for nm, kw, b in (("light", LIGHT, 10), ("mid", MID, 40)): t = time.time(); o, _ = ours2(n, d0, b, **kw); t = time.time() - t; add(nm, b, o[b][0], t)
    for s in (0, 1):
        d, J, p = d0, None, 0
        for i, c in enumerate(CE): t = time.time(); d, J = evo(n, d, c - p, 100 * s + i, J=J)[c - p]; add(f"evo{s}", c, d, time.time() - t); p = c
    D, C = conventional(n); add("D", 0, D); add("C", 0, C); add("C2", 0, ref2(n)); return R
def load(f): return [r for r in csv.DictReader(open(f))]
def verdicts(rows):
    S = {}
    for r in rows: S.setdefault((r["part"], r["layout"], int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"])), {})[r["method"], int(r["runs"])] = (float(r["J"]), int(r["served"]), float(r["seconds"]))
    out = []; ln = lambda s, x: 100 * np.log(s[x][0]); ev = lambda s, c: (ln(s, ("evo0", c)) + ln(s, ("evo1", c))) / 2; ref = lambda s: min(ln(s, ("C", 0)), ln(s, ("C2", 0)))
    for p in "abcd":
        Z = [s for k, s in sorted(S.items()) if k[0] == p]; m, l = np.array([ln(s, ("mid", 40)) for s in Z]), np.array([ln(s, ("light", 10)) for s in Z]); B = np.array([ref(s) for s in Z]); E = {c: np.array([ev(s, c) for s in Z]) for c in CE}; k = len(Z)
        V = [("P1", (m - B).mean(), -4.0), ("P2", float((m - B > 1).sum()) / k, 0.25), ("P3", (m - E[40]).mean(), -4.0), ("P4", (m - E[320]).mean(), 0.0), ("P5", (l - E[80]).mean(), 0.0), ("P6", float(sum(s["mid", 40][1] == 0 for s in Z)), 0.0)]
        for nm, v, b in V: out.append((p, nm, v, b, v <= b + 1e-9))
        sv = {x: sum(s[x][1] for s in Z) for x in (("mid", 40), ("light", 10), ("evo0", 640), ("evo1", 640), ("C", 0), ("C2", 0), ("D", 0))}; D = np.array([ln(s, ("D", 0)) for s in Z])
        print(f"part {p}: {k} settings; " + ", ".join(f"{nm} {v:+.2f} (<= {b:g}) {'pass' if v <= b + 1e-9 else 'FAIL'}" for nm, v, b in V))
        print(f"   against the better of C and C2: mid 40 mean {(m-B).mean():+.1f}, median {np.median(m-B):+.1f}, range {(m-B).min():+.1f} to {(m-B).max():+.1f}; light 10 {(l-B).mean():+.1f}; evo " + "/".join(f"{(E[c]-B).mean():+.1f}" for c in CE) + f" at {CE} runs; D {(D-B).mean():+.1f}")
        print("   settings with every sensor served: " + ", ".join(f"{x[0]} {x[1]}: {v}" for x, v in sv.items()) + "; seconds, mean: " + ", ".join(f"{x[0]} {x[1]} {np.mean([s[x][2] for s in Z]):.1f}" for x in (("light", 10), ("mid", 40))) + f", evo 640 {np.mean([sum(s['evo0', c][2] for c in CE) for s in Z]):.1f}")
    print(f"verdicts: {sum(o[4] for o in out)} of {len(out)} passed"); return out
if __name__ == "__main__":
    m = sys.argv[1]; f = os.path.join(HERE, "dev_t26_runs.csv" if m == "dev" else "heldout26_runs.csv")
    if m in ("dev", "run"):
        t = time.time(); J = DEV if m == "dev" else REG
        with Pool(2) as P: R = P.map(job, J, chunksize=1)
        with open(f, "w", newline="") as fh: w = csv.writer(fh); w.writerow(COL); [w.writerow(r) for z in R for r in z]
        print(f"{m}: {len(J)} settings, {sum(len(z) for z in R)} rows, {time.time()-t:.0f} s")
    if m in ("dev", "score"): verdicts(load(f))
