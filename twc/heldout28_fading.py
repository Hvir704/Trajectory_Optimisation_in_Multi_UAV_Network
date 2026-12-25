"""TWC held-out test 28: several stations WITH FADING, bandwidth sweep, workload rule in the reference, two published optimisers, nearest-run form of the method, and the fading event simulator (HELDOUT28_FADING.md).
  python twc/heldout28_fading.py smoke | dev | run | score [dev]      dev and run append each finished setting to a CSV and resume after an interruption"""
import csv, json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
P8, PX = (1e8, 1e8), (1e7, 1e9); SW = (1e5, 2e5, 5e5, 1e6, 2e6)
X = lambda part, lays, Gs, Ws, g: [(part, *l, G, W, *g) for l in lays for G in Gs for W in Ws]; pap = lambda *s: [("paper", 200, 3.0e6, q) for q in s]
CHI, LA = lambda s: ("real:chicago_aot", 93, 3.46e6, s), lambda s: ("real:metr_la", 151, 3.04e6, s)
REG = X("a", pap(294, 295, 296) + [("ring", 200, 3.0e6, 297), ("core", 200, 3.0e6, 298)], (3, 4), (2e5, 1e6), P8) + X("b", pap(299, 300) + [CHI(301)], (4,), SW, P8) + X("c", [LA(302)], (3, 4), (2e5, 1e6), PX) + X("c", pap(303), (5,), (2e5, 1e6), P8)
DEV = X("a", pap(1) + [CHI(253)], (3, 4), (2e5, 1e6), P8) + X("b", pap(2) + [LA(262)], (4,), SW, P8)
SMOKE = X("a", [CHI(253)], (3,), (2e5,), P8)
COL = "part layout M E seed G W ga gb sim method runs J served seconds design".split(); PL = ("cluster_patrol", "cyc"); LIGHT, MID = dict(kaps=(0.,), near=2, ns=24), dict(near=2, ns=24, rst=2); BUD = (40, 80, 160); EV = ("one 40", "mid 40", "C 0", "C2 0", "rule 0")
def job(k):
    import network_f as nf, event_stations_f as ef, pub_opt as po
    from check_log_design import start, ours2, grid, enc
    from check_log_links import full
    from check_log_reference import tune, ref2
    from check_log_ablation import ablate
    from check_workload_rule import divide
    from check_log_design import J1
    from bo_stations import bo
    n = nf.NetF(*k[1:]); d0, _ = start(n); D = {}; R = []
    def add(m, d, t=0.): J, s = full(n, d); D[m] = d; R.append([*k, "network", *m.split(), repr(J), int(s), round(t, 2), json.dumps(enc(d))])
    for nm, kw, b in (("light", LIGHT, 10), ("mid", MID, 40), ("one", {**MID, "near": 1}, 40)): t = time.time(); o, _ = ours2(n, d0, b, **kw); add(f"{nm} {b}", o[b][0], time.time() - t)
    t = time.time(); d, _ = ablate(n, d0, 40, t=0, q=0, i=0, **MID); add("noP 40", d, time.time() - t)
    for nm, f in (("grey", lambda: bo(n, d0, BUD, "grey")), ("tpe", lambda: po.tpe(n, d0, BUD)), ("smac", lambda: po.smac3(n, d0, BUD))):
        for b, (d, _, t) in f().items(): add(f"{nm} {b}", d, t)
    u = grid(n.m / n.m.sum()); add("C 0", min((tune(n, np.tile([1] * a + [2] * (n.S - a), (n.G, 1)), u) for a in range(1, n.S)), key=lambda z: z[0])[1]); add("C2 0", ref2(n)); best = (np.inf, None)
    for N in range(n.G, 6 * n.G + 1):
        K = np.minimum(divide(n.m.astype(float), N), 8)
        for a in range(1, n.S): d = (np.tile([1] * a + [2] * (n.S - a), (n.G, 1)), K / K.sum(), K); best = min(best, (J1(n, d), d), key=lambda z: z[0])
    d = best[1]; J, s = full(n, d); D["rule 0"] = d; R.append([*k, "network", "rule", 0, repr(J), int(s), 0., json.dumps([d[0].tolist(), d[1].tolist(), d[2].tolist()])])
    if k[0] != "b" or k[6] in (2e5, 1e6):
        for pl in PL:
            for m in EV: t = time.time(); J, _, ch, un = ef.simulate(n, D[m], pl); R.append([*k, pl, *m.split(), repr(float(J.sum())), int(un == 0), round(time.time() - t, 2), json.dumps([ch])])
    return R
key = lambda r: tuple(str(x) for x in r[:9])
def load(f):
    S = {}
    for r in csv.DictReader(open(f)): S.setdefault(tuple(r[c] for c in COL[:9]), {})[r["sim"], r["method"] + " " + r["runs"]] = (100 * np.log(float(r["J"])), int(r["served"]), float(r["seconds"]))
    return S
def tables(S):
    ks = sorted(S); parts = np.array([k[0] for k in ks]); W = np.array([float(k[6]) for k in ks])
    for s in ("network",) + PL:
        q = [k for k in ks if (s, "mid 40") in S[k]]; g = lambda m: np.array([S[k][s, m][0] for k in q]); ref = np.min([g("C 0"), g("C2 0"), g("rule 0")], 0); ms = [m for (z, m) in S[q[0]] if z == s and m not in ("C 0", "C2 0", "rule 0")]; w = np.array([float(k[6]) for k in q])
        print(f"{s}, {len(q)} settings, against the best of C, C2 and the rule: mean, median | by band in kHz | worse by more than 1 | all sensors served | s")
        for m in ms: x = g(m) - ref; print(f"  {m:9s} {x.mean():+6.1f} {np.median(x):+6.1f} | " + " ".join(f"{int(v/1e3)}: {x[w == v].mean():+.1f}" for v in sorted(set(w))) + f" | {int((x > 1).sum())} | {sum(S[k][s, m][1] for k in q)} | {np.mean([S[k][s, m][2] for k in q]):.1f}")
    q = [k for k in ks if k[0] == "b"]; g = lambda m: np.array([S[k]["network", m][0] for k in q]); ref = np.min([g("C 0"), g("C2 0"), g("rule 0")], 0); w = np.array([float(k[6]) for k in q])
    print("part b (same fields at every width), mid 40:", " ".join(f"{int(v/1e3)} kHz {(g('mid 40')-ref)[w == v].mean():+.1f}" for v in sorted(set(w))))
def verdicts(S):
    ks = sorted(S); a = lambda s, m: np.array([S[k][s, m][0] for k in ks if (s, m) in S[k]]); W = np.array([float(k[6]) for k in ks]); o = a("network", "one 40"); R = lambda s: np.min([a(s, m) for m in ("C 0", "C2 0", "rule 0")], 0); x = o - R("network"); V = []
    def v(n, val, bar): V.append(val <= bar); print(f"V{len(V)} {n}: {val:+.2f} (bar {bar:+g}) {'pass' if V[-1] else 'FAIL'}")
    v("one 40 minus reference, mean", x.mean(), -5); v("share worse than the reference by more than 1", np.mean(x > 1), .15); v("one 40 minus reference at 200 kHz", x[W == 2e5].mean(), -9); v("light 10 minus reference", (a("network", "light 10") - R("network")).mean(), -3)
    for m, b in (("mid 40", 1), ("noP 40", -4), ("grey 40", -2), ("grey 160", 1.5), ("tpe 160", -5), ("smac 160", -4)): v(f"one 40 minus {m}", (o - a("network", m)).mean(), b)
    for s, b in zip(PL, (-5, -3.5)): y = a(s, "one 40") - R(s); v(f"{s}: one 40 minus reference", y.mean(), b); v(f"{s}: share worse by more than 1", np.mean(y > 1), .25)
    v("settings with an unserved sensor (one 40, any simulator)", sum(any(not S[k][s, "one 40"][1] for s in ("network",) + PL if (s, "one 40") in S[k]) for k in ks), 0); print(f"{sum(V)} of {len(V)} pass, {len(ks)} settings")
if __name__ == "__main__":
    md = sys.argv[1]; f = {"smoke": "/home/claude/out/t28_smoke.csv", "dev": os.path.join(HERE, "dev_t28_runs.csv")}.get("dev" if "dev" in sys.argv else md, os.path.join(HERE, "heldout28_runs.csv"))
    if md != "score":
        t = time.time(); done = {key(r) for r in list(csv.reader(open(f)))[1:]} if os.path.exists(f) and md != "smoke" else set(); J = [k for k in {"smoke": SMOKE, "dev": DEV, "run": REG}[md] if key(k) not in done]; print(f"{len(done)} settings done before, {len(J)} to do", flush=True)
        if not done: csv.writer(open(f, "w", newline="")).writerow(COL)
        with Pool(2) as p:
            for R in p.imap_unordered(job, J, chunksize=1):
                with open(f, "a", newline="") as fh: csv.writer(fh).writerows(R)
        print(f"{md}: finished, {time.time() - t:.0f} s")
    if md in ("smoke", "dev") or "dev" in sys.argv: (tables(load(f)), verdicts(load(f))) if md != "smoke" else print(*(r[8:15] for r in list(csv.reader(open(f)))), sep="\n")
    elif md == "score": verdicts(load(f)); tables(load(f))
