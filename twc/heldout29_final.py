"""TWC held-out test 29: the method in its final form (method29.py: staggered maps, prices, statistics) against references that INCLUDE the tuned staggered split, a published Bayesian optimisation package from the same start, and on ns-3 (HELDOUT29_FINAL.md).
  python twc/heldout29_final.py dev | run | score [dev]     appends each finished setting to a CSV and resumes"""
import csv, json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from heldout28_fading import X, pap, CHI, LA, P8, PX
OT = lambda l, s: (l, 200, 3.0e6, s)
REG = X("a", pap(304, 305) + [OT("ring", 306), OT("core", 307)], (3, 4), (2e5, 1e6), P8) + X("b", pap(308) + [CHI(309)], (4,), (1e5, 2e5, 5e5, 2e6), P8) + X("c", [LA(310)], (3, 4), (2e5, 1e6), PX) + X("c", pap(311), (5,), (2e5, 1e6), P8) + X("n", pap(312) + [CHI(313), LA(314)], (3,), (2e5, 1e6), P8)
DEV = X("a", pap(1) + [CHI(253)], (3,), (2e5, 1e6), P8) + X("c", [LA(262)], (4,), (2e5,), PX) + X("n", pap(2), (3,), (2e5,), P8)
COL = "part layout M E seed G W ga gb sim method runs J served seconds design".split(); NR = (1, 2, 3); PL = ("cluster_patrol", "cyc")
def refs(n):
    """C, C2, workload rule and the two staggered forms, each tuned on tour start and channel 0"""
    from check_log_design import start, grid, J1; from check_log_reference import tune, ref2; from check_workload_rule import divide; from check_staggered import staggered
    u = grid(n.m / n.m.sum()); al = lambda a: np.tile([1] * a + [2] * (n.S - a), (n.G, 1)); R = {"C": min((tune(n, al(a), u) for a in range(1, n.S)), key=lambda z: z[0])[1], "C2": ref2(n)}; best = (np.inf, None)
    for N in range(n.G, 6 * n.G + 1):
        K = np.minimum(divide(n.m.astype(float), N), 8)
        for a in range(1, n.S): d = (al(a), K / K.sum(), K); best = min(best, (J1(n, d), d), key=lambda z: z[0])
    R["rule"] = best[1]; s = staggered(n); R["T"], R["X"] = s["T"], s["X"]; return R
def stat(n, buds, model):
    """per-station Bayesian optimisation from the same staggered runs as ours, filled up to six runs"""
    import bo_warm as w, stag; n = w.record(n); t = time.time(); [n.run(d, 0) for d in stag.first(n)]; rng = np.random.default_rng(7)
    while len(n.D) < 6:
        q = w.mutate(rng, n.D[0], int(rng.integers(3, 11))); w.valid(n, q) and n.run(q, 0)
    t = time.time() - t; return {b: (d, J, s + t) for b, (d, J, s) in w.warm(n, buds, model).items()}
def job(k):
    import network_f as nf, method29 as m, event_stations_f as ef, stations_ns3 as sn; from check_log_links import full
    n = nf.NetF(*k[1:]); D = {}; R = []; enc = lambda d: json.dumps([np.asarray(x).tolist() for x in d])
    def add(m_, b, d, t=0.): J, s = full(n, d); D[f"{m_} {b}"] = d; R.append([*k, "network", m_, b, repr(float(J)), int(s), round(t, 2), enc(d)])
    for f, d in refs(n).items(): add(f, 0, d)
    def ns(c, d, m_, b): q = sn.NetNS(*k[1:], chan=c); t = time.time(); o = [q.run(d, r)[0] for r in NR]; R.append([*k, f"ns3_{c}", m_, b, repr(float(np.mean([x[:, 0].sum() for x in o]))), int(not any(x[:, 12].any() for x in o)), round(time.time() - t, 2), enc(d)])
    if k[0] == "n":
        for f in ("C", "C2", "rule", "T", "X"): ns(1, D[f + " 0"], f, 0)
        for nm, z in (("ours", m.run(sn.NetNS(*k[1:], chan=1), (4, 10, 20, 40))), ("sg", stat(sn.NetNS(*k[1:], chan=1), (10, 20, 40), "sk"))):
            for b, (d, _, t) in z.items(): ns(1, d, nm, b)
        return R
    for b, (d, _, t) in m.run(nf.NetF(*k[1:]), (4, 10, 20, 40, 80, 160)).items(): add("ours", b, d, t)
    for b, (d, _, t) in stat(nf.NetF(*k[1:]), (10, 20, 40, 80, 160), "sk").items(): add("sg", b, d, t)
    if k[0] == "a":
        for b, (d, _, t) in stat(nf.NetF(*k[1:]), (40, 80), "bt").items(): add("bt", b, d, t)
    if k[0] in "ac":
        for f in ("C", "C2", "rule", "T", "X"): ns(1, D[f + " 0"], f, 0)
        for x, b in (("ours", 10), ("ours", 40), ("ours", 160)): ns(1, D[f"{x} {b}"], x, b)
        for pl in PL:
            for x, b in (("C", 0), ("C2", 0), ("rule", 0), ("T", 0), ("X", 0), ("ours", 40), ("ours", 160)): t = time.time(); J, _, ch, un = ef.simulate(n, D[f"{x} {b}"], pl); R.append([*k, pl, x, b, repr(float(J.sum())), int(un == 0), round(time.time() - t, 2), json.dumps([ch])])
    return R
key = lambda r: tuple(str(x) for x in r[:9])
def load(f):
    S = {}
    for r in csv.DictReader(open(f)): S.setdefault(tuple(r[c] for c in COL[:9]), {})[r["sim"], r["method"] + " " + r["runs"]] = (100 * np.log(float(r["J"])), int(r["served"]), float(r["seconds"]))
    return S
OLD, NEW = ("C 0", "C2 0", "rule 0"), ("C 0", "C2 0", "rule 0", "T 0", "X 0")
def tables(S):
    ks = sorted(S)
    for s, pt in (("network", "abc"), *((p, "ac") for p in PL), ("ns3_1", "ac"), ("ns3_1", "n")):
        q = [k for k in ks if k[0] in pt]
        if not q: continue
        g = lambda m: np.array([S[k][s, m][0] for k in q if (s, m) in S[k]]); i = lambda m: [j for j, k in enumerate(q) if (s, m) in S[k]]; w = np.array([float(k[6]) for k in q]); o, r = (np.min([g(m) for m in z], 0) for z in (OLD, NEW)); ms = dict.fromkeys(m for k in q for (z, m) in S[k] if z == s and m not in NEW)
        print(f"{s}, parts {pt}, {len(q)} settings; staggered minus old reference {(r - o).mean():+.1f}, better in {int((r < o).sum())}\n  against the new reference: mean, median | by band in kHz | worse by more than 1 | all served | s | mean against the old reference")
        for m in ms: j = i(m); x = g(m) - r[j]; v = w[j]; print(f"  {m:9s} {x.mean():+6.1f} {np.median(x):+6.1f} | " + " ".join(f"{int(b/1e3)}: {x[v == b].mean():+.1f}" for b in sorted(set(v))) + f" | {int((x > 1).sum())} of {len(x)} | {sum(S[q[a]][s, m][1] for a in j)} | {np.mean([S[q[a]][s, m][2] for a in j]):.1f} | {(g(m) - o[j]).mean():+.1f}")
BARS = (("network", "abc", "NEW", "OLD", -4), ("network", "abc", "ours 4", "NEW", 5), ("network", "abc", "ours 10", "NEW", -1), ("network", "abc", "ours 40", "NEW", -2), ("network", "abc", "ours 160", "NEW", -3), ("network", "abc", "ours 10", "sg 10", -2), ("network", "abc", "ours 40", "sg 40", -1), ("network", "abc", "ours 160", "sg 160", .5),
        ("network", "a", "ours 40", "bt 40", -2), ("network", "a", "ours 80", "bt 80", -2), ("ns3_1", "ac", "NEW", "OLD", -3), ("ns3_1", "ac", "ours 40", "OLD", -5), ("ns3_1", "ac", "ours 40", "NEW", 0), ("cluster_patrol", "ac", "ours 40", "NEW", -2), ("cyc", "ac", "NEW", "OLD", -2), ("cyc", "ac", "ours 40", "OLD", -3), ("cyc", "ac", "ours 40", "NEW", 0),
        ("ns3_1", "n", "ours 40", "OLD", -8), ("ns3_1", "n", "ours 40", "NEW", 1), ("ns3_1", "n", "ours 10", "sg 10", 0))
def verdicts(S):
    P = []
    for s, pt, a, b, bar in BARS:
        q = [S[k] for k in sorted(S) if k[0] in pt]; g = lambda m: np.array([min(t[s, x][0] for x in {"OLD": OLD, "NEW": NEW}.get(m, (m,))) for t in q]); v = (g(a) - g(b)).mean(); P.append(v <= bar); print(f"V{len(P)} {s}, parts {pt}: {a} minus {b}: {v:+.2f} (bar {bar:+g}) {'pass' if P[-1] else 'FAIL'}")
    q = [t for k, t in S.items() if k[0] in "abc"]; r = np.array([min(t["network", x][0] for x in NEW) for t in q]); o = np.array([t["network", "ours 40"][0] for t in q]); m = np.array([min(t["network", x][0] for x in OLD) for t in q])
    for nm, v, bar in (("share of settings in which ours 40 is worse than NEW by more than 1", np.mean(o - r > 1), .2), ("share in which the staggered split does not improve OLD", np.mean(r >= m), .2), ("settings in which ours 40 leaves a sensor unserved, network", sum(not t["network", "ours 40"][1] for t in q), 0)): P.append(v <= bar); print(f"V{len(P)} {nm}: {v:.2f} (bar {bar:g}) {'pass' if P[-1] else 'FAIL'}")
    print(f"{sum(P)} of {len(P)} pass, {len(S)} settings")
if __name__ == "__main__":
    md = sys.argv[1]; f = os.path.join(HERE, "dev_t29_runs.csv" if "dev" in sys.argv else "heldout29_runs.csv")
    if md != "score":
        t = time.time(); done = {key(r) for r in list(csv.reader(open(f)))[1:]} if os.path.exists(f) else set(); J = [k for k in {"dev": DEV, "run": REG}[md] if key(k) not in done]; print(f"{len(done)} settings done before, {len(J)} to do", flush=True)
        if not done: csv.writer(open(f, "w", newline="")).writerow(COL)
        with Pool(2) as p:
            for R in p.imap_unordered(job, J, chunksize=1):
                with open(f, "a", newline="") as fh: csv.writer(fh).writerows(R)
        print(f"{md}: finished, {time.time() - t:.0f} s")
    if "dev" in sys.argv: tables(load(f))
    elif md == "score": tables(load(f)); verdicts(load(f))
