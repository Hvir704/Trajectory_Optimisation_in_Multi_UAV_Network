"""TWC held-out test 31: the whole run-number curve with the reach margin q = 1.4, for our method AND for Bayesian optimisation from the same start, against references with and without the margin (HELDOUT31_CURVE.md).   python twc/heldout31_curve.py run | score"""
import csv, json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np
from multiprocessing import Pool
from heldout28_fading import X, pap, CHI, LA, P8, PX
from heldout29_final import OT, COL, NR, load, refs as free
Q = 1.4; B = (10, 20, 40, 80, 160); FINAL = True   # False: the forms of method32, used for dev_t31_runs.csv only
REG = X("a", pap(321, 322, 323) + [OT("ring", 324), OT("core", 325)], (3, 4), (2e5, 1e6), P8) + X("b", pap(326, 327), (3,), (1e5, 5e5, 2e6), P8) + X("c", [LA(328), CHI(329)], (3, 4), (2e5, 1e6), PX) + X("c", pap(330), (5,), (2e5, 1e6), P8)
def job(z):
    k, ev = z; import network_f as nf, method32 as m, method33 as mc, event_stations_f as ef, stations_ns3 as sn; from check_log_links import full
    N = lambda: nf.NetF(*k[1:]); n = N(); s = sn.NetNS(*k[1:], chan=1); D = {(f, 0): (d, 0.) for f, d in free(N()).items()}; D.update({(f + "m", 0): (d, 0.) for f, d in m.refs(N(), Q).items()}); R = []; enc = lambda d: json.dumps([np.asarray(x).tolist() for x in d])
    for nm, r in ((("ours", mc.ours(N(), B, Q)), ("bo", mc.stat(N(), B, Q))) if FINAL else (("ours", m.ours(N(), B, q=Q)), ("sg", m.stat(N(), B, Q)))): D.update({(nm, b): (d, t) for b, (d, _, t) in r.items()})
    for (nm, b), (d, t) in D.items():
        J, ok = full(n, d); R.append([*k, "network", nm, b, repr(float(J)), int(ok), round(t, 2), enc(d)])
        if b not in (0, 40, 160): continue
        o = [s.run(d, r)[0] for r in NR]; R.append([*k, "ns3_1", nm, b, repr(float(np.mean([x[:, 0].sum() for x in o]))), int(not any(x[:, 12].any() for x in o)), 0, enc(d)])
        if nm.endswith("m"): continue
        for pl in ev: J, _, ch, un = ef.simulate(n, d, pl); R.append([*k, pl, nm, b, repr(float(J.sum())), int(un == 0), 0, enc(d)])
    return R
key = lambda r: tuple(str(x) for x in r[:9])
def go(f, S, ev):
    t = time.time(); done = {key(r) for r in list(csv.reader(open(f)))[1:]} if os.path.exists(f) else set(); J = [(k, ev) for k in S if key(k) not in done]; print(f"{len(done)} done before, {len(J)} to do", flush=True)
    if not done: csv.writer(open(f, "w", newline="")).writerow(COL)
    with Pool(2) as p:
        for i, R in enumerate(p.imap_unordered(job, J, chunksize=1)):
            with open(f, "a", newline="") as fh: csv.writer(fh).writerows(R)
            print(i + 1, "of", len(J), f"{time.time() - t:.0f} s", flush=True)
OLD = ("C 0", "C2 0", "rule 0"); NEW = OLD + ("T 0", "X 0"); GR = {"OLD": OLD, "NEW": NEW, "NEWm": tuple(x[:-2] + "m 0" for x in NEW)}; GR["ALL"] = GR["NEW"] + GR["NEWm"]
def val(S, ks, s, m): return np.array([min(S[k][s, x][0] for x in GR.get(m, (m,))) for k in ks])
se = lambda x: x.std(ddof=1) / len(x) ** .5
def tables(S):
    ks = sorted(S); W = np.array([float(k[6]) for k in ks]); L = [f"{a} {b}" for a in ("ours", "bo", "sg") for b in B]; c = "bo" if any(("network", "bo 10") in S[k] for k in ks) else "sg"
    for s in dict.fromkeys(s for k in ks for s, _ in S[k]):
        has = [m for m in L if (s, m) in S[ks[0]]]; g = lambda m: val(S, ks, s, m); rf = ["NEW"] + (["NEWm", "ALL"] if (s, "Tm 0") in S[ks[0]] else []); print(f"{s}, {len(ks)} settings: NEW minus OLD {(g('NEW') - g('OLD')).mean():+.1f}")
        for m in rf[1:2] + has: print(f"  {m:8s} served {sum(all(S[k][s, x][1] for x in [min(GR.get(m, (m,)), key=lambda x: S[k][s, x][0])]) for k in ks)}; " + "; ".join(f"minus {r}: {(x := g(m) - g(r)).mean():+.1f} (median {np.median(x):+.1f}, se {se(x):.1f}; " + " ".join(f"{int(w/1e3)}: {x[W == w].mean():+.1f}" for w in sorted(set(W))) + f"; worse by > 1 in {int((x > 1).sum())})" for r in rf if r != m))
        for b in B:
            if f"ours {b}" in has: x = g(f"ours {b}") - g(f"{c} {b}"); print(f"  ours minus Bayesian optimisation, {b} runs: {x.mean():+.1f} (median {np.median(x):+.1f}, se {se(x):.1f}), better in {int((x < 0).sum())}")
BARS = [("ns3_1", "ours 40", "unserved", 1), ("ns3_1", "ours 160", "unserved", 1), ("network", "ours 10", "ALL", 0), ("network", "ours 40", "ALL", -2.5), ("network", "ours 160", "ALL", -5), ("network", "ours 10", "bo 10", -4), ("network", "ours 40", "bo 40", -2), ("network", "ours 160", "bo 160", -.5),
        ("ns3_1", "ours 40", "ALL", -1), ("ns3_1", "ours 160", "ALL", -2), ("ns3_1", "ours 40", "bo 40", -1), ("cyc", "ours 40", "NEW", -.5), ("cyc", "ours 160", "NEW", -1), ("cyc", "ours 160", "bo 160", .5)]
def verdicts(S, strict=True):
    ks = sorted(S); P = []; have = {s for k in ks for s, _ in S[k]}
    for i, (s, a, b, bar) in enumerate(BARS):
        if s not in have: print(f"V{i+1} {s}: not run"); continue
        v = len(ks) - sum(S[k][s, a][1] for k in ks) if b == "unserved" else (val(S, ks, s, a) - val(S, ks, s, b)).mean(); P.append(v <= bar); print(f"V{i+1} {s}: {a} {'leaves a sensor unserved, settings' if b == 'unserved' else 'minus ' + b}: {v:+.2f} (bar {bar:+g}) {'pass' if P[-1] else 'FAIL'}")
    print(f"{sum(P)} of {len(P)} pass, {len(ks)} settings")
if __name__ == "__main__":
    f = os.path.join(HERE, "heldout31_runs.csv")
    if sys.argv[1] == "run": go(f, REG, ("cyc",))
    else: S = load(f); tables(S); verdicts(S)
