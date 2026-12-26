"""TWC held-out test 30: does the reach margin repair the transfer to other simulators? (HELDOUT30_MARGIN.md) method31.run with the registered q against method29.run (no margin) and the aligned and full references of test 29.   python twc/heldout30_margin.py run | score"""
import csv, json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np
from multiprocessing import Pool
from heldout28_fading import X, pap, CHI, LA, P8, PX
from heldout29_final import refs, OT, COL, OLD, NEW, load, NR
Q = 1.4
REG = X("a", pap(315, 316) + [OT("ring", 317), OT("core", 318)], (3, 4), (2e5, 1e6), P8) + X("c", [LA(319)], (3, 4), (2e5, 1e6), PX) + X("c", pap(320), (5,), (2e5, 1e6), P8)
def job(k):
    import network_f as nf, method29 as m0, method31 as m1, event_stations_f as ef, stations_ns3 as sn; from check_log_links import full
    n = nf.NetF(*k[1:]); s = sn.NetNS(*k[1:], chan=1); D = {(f, 0): (d, 0.) for f, d in refs(n).items()}; R = []; enc = lambda d: json.dumps([np.asarray(x).tolist() for x in d])
    for nm, m, a in (("plain", m0, {}), ("margin", m1, {"q": Q})):
        for b, (d, _, t) in m.run(nf.NetF(*k[1:]), (10, 40), **a).items(): D[nm, b] = (d, t)
    for (nm, b), (d, t) in D.items():
        J, ok = full(n, d); R.append([*k, "network", nm, b, repr(float(J)), int(ok), round(t, 2), enc(d)]); o = [s.run(d, r)[0] for r in NR]; R.append([*k, "ns3_1", nm, b, repr(float(np.mean([x[:, 0].sum() for x in o]))), int(not any(x[:, 12].any() for x in o)), 0, enc(d)])
        for pl in ("cluster_patrol", "cyc"): J, _, ch, un = ef.simulate(n, d, pl); R.append([*k, pl, nm, b, repr(float(J.sum())), int(un == 0), 0, enc(d)])
    return R
key = lambda r: tuple(str(x) for x in r[:9])
def score(S):
    ks = sorted(S); W = np.array([float(k[6]) for k in ks]); g = lambda s, m: np.array([min(S[k][s, x][0] for x in {"OLD": OLD, "NEW": NEW}.get(m, (m,))) for k in ks]); sv = lambda s, m: sum(S[k][s, m][1] for k in ks)
    for s in ("network", "ns3_1", "cluster_patrol", "cyc"):
        print(f"{s}, {len(ks)} settings: staggered minus OLD {(g(s, 'NEW') - g(s, 'OLD')).mean():+.1f}")
        for m in ("plain 10", "plain 40", "margin 10", "margin 40"): x = g(s, m) - g(s, "NEW"); print(f"  {m:9s} minus NEW: mean {x.mean():+5.1f}, median {np.median(x):+5.1f} (200 kHz {x[W == 2e5].mean():+.1f}, 1 MHz {x[W == 1e6].mean():+.1f}); worse by more than 1 in {int((x > 1).sum())}; all sensors served in {sv(s, m)}; minus OLD {(g(s, m) - g(s, 'OLD')).mean():+.1f}")
    V = [("ns-3: settings in which margin 40 leaves a sensor unserved", len(ks) - sv("ns3_1", "margin 40"), 1), ("ns-3: margin 40 minus NEW", (g("ns3_1", "margin 40") - g("ns3_1", "NEW")).mean(), -1), ("ns-3: margin 40 minus OLD", (g("ns3_1", "margin 40") - g("ns3_1", "OLD")).mean(), -6), ("C4: margin 40 minus NEW", (g("cyc", "margin 40") - g("cyc", "NEW")).mean(), 0),
         ("cluster patrol: margin 40 minus NEW", (g("cluster_patrol", "margin 40") - g("cluster_patrol", "NEW")).mean(), -1), ("network: margin 40 minus NEW", (g("network", "margin 40") - g("network", "NEW")).mean(), -1.5), ("network: margin 40 minus plain 40 (price of the margin)", (g("network", "margin 40") - g("network", "plain 40")).mean(), 2.5), ("ns-3: share in which margin 40 is worse than NEW by more than 1", np.mean(g("ns3_1", "margin 40") - g("ns3_1", "NEW") > 1), .35)]
    for i, (n, v, b) in enumerate(V): print(f"V{i+1} {n}: {v:+.2f} (bar {b:+g}) {'pass' if v <= b else 'FAIL'}")
    print(f"{sum(v <= b for _, v, b in V)} of {len(V)} pass")
if __name__ == "__main__":
    f = os.path.join(HERE, "heldout30_runs.csv")
    if sys.argv[1] == "run":
        t = time.time(); done = {key(r) for r in list(csv.reader(open(f)))[1:]} if os.path.exists(f) else set(); J = [k for k in REG if key(k) not in done]; print(f"{len(done)} done before, {len(J)} to do", flush=True)
        if not done: csv.writer(open(f, "w", newline="")).writerow(COL)
        with Pool(2) as p:
            for R in p.imap_unordered(job, J, chunksize=1):
                with open(f, "a", newline="") as fh: csv.writer(fh).writerows(R)
        print(f"finished, {time.time() - t:.0f} s")
    else: score(load(f))
