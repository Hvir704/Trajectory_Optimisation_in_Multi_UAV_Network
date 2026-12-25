"""TWC held-out test 27: Bayesian optimisation as competitor, ablation of the prices, and transfer to the main event simulator, for the log-priced design of several stations (HELDOUT27_COMPETITOR.md).
  python twc/heldout27_competitor.py smoke | run | score      run: appends each finished setting to heldout27_runs.csv and resumes after an interruption; prints no result"""
import csv, json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from check_log_design import start, ours2, conventional, enc
from check_log_links import full
from check_log_reference import ref2
from check_log_ablation import ablate, MID
from bo_stations import bo
P8, PX = (1e8, 1e8), (1e7, 1e9); LIGHT = dict(kaps=(0.,), near=2, ns=24)
X = lambda part, lays, Gs, gains: [(part, *l, G, W, *g) for l in lays for G in Gs for W in (2e5, 1e6) for g in gains]
REG = X("a", [("paper", 200, 3.0e6, s) for s in (286, 287, 288)], (3, 4), (P8,)) + X("b", [("ring", 200, 3.0e6, 289), ("core", 200, 3.0e6, 290)], (3, 4), (P8,)) + X("c", [("paper", 200, 3.0e6, 291)], (5,), (P8, PX)) \
    + X("d", [("real:chicago_aot", 93, 3.46e6, 292), ("real:metr_la", 151, 3.04e6, 293)], (3,), (P8,)) + X("d", [("real:chicago_aot", 93, 3.46e6, 292), ("real:metr_la", 151, 3.04e6, 293)], (4,), (PX,))
SMOKE = [("a", "real:chicago_aot", 93, 3.46e6, 253, 3, 1e6, 1e8, 1e8)]
COL = "part layout M E seed G W ga gb sim method runs J served seconds design".split(); EV = ("mid 40", "grey 160", "C 0", "C2 0"); PL = ("cluster_patrol", "cyc")
def job(k):
    import event_stations as es; n = nw.Net(*k[1:]); d0, _ = start(n); D = {}; R = []
    def add(m, d, t=0.): J, s = full(n, d); D[m] = d; R.append([*k, "network", *m.split(), repr(J), int(s), round(t, 2), json.dumps(enc(d))])
    for nm, kw, b in (("light", LIGHT, 10), ("mid", MID, 40)): t = time.time(); o, _ = ours2(n, d0, b, **kw); add(f"{nm} {b}", o[b][0], time.time() - t)
    for nm, v in (("noT", dict(t=0)), ("noQ", dict(q=0)), ("noI", dict(i=0)), ("noP", dict(t=0, q=0, i=0))): t = time.time(); d, _ = ablate(n, d0, 40, **MID, **v); add(f"{nm} 40", d, time.time() - t)
    for b, (d, _, t) in bo(n, d0, (40, 80, 160), "grey").items(): add(f"grey {b}", d, t)
    _, C = conventional(n); add("C 0", C); add("C2 0", ref2(n))
    for pl in PL:
        for m in EV: t = time.time(); J, Jc, ch, un = es.simulate(n, D[m], pl); R.append([*k, pl, *m.split(), repr(float(J.sum())), int(un == 0), round(time.time() - t, 2), json.dumps([ch])])
    return R
key = lambda r: tuple(str(x) for x in r[:9])
def verdicts(f):
    S = {}
    for r in csv.DictReader(open(f)): S.setdefault(tuple(r[c] for c in COL[:9]), {})[r["sim"], r["method"] + " " + r["runs"]] = (100 * np.log(float(r["J"])), int(r["served"]), float(r["seconds"]))
    ks = sorted(S); g = lambda m, s="network": np.array([S[k][s, m][0] for k in ks]); parts = np.array([k[0] for k in ks]); m = g("mid 40"); V = []; ref = {s: np.minimum(g("C 0", s), g("C2 0", s)) for s in ("network",) + PL}
    V += [("V1 mid 40 - grey 40", (m - g("grey 40")).mean(), "<=", -3.), ("V2 mid 40 - grey 80", (m - g("grey 80")).mean(), "<=", 0.), ("V3 light 10 - grey 40", (g("light 10") - g("grey 40")).mean(), "<=", 0.)]
    V += [(f"V{4+i} {a} 40 - mid 40", (g(f"{a} 40") - m).mean(), ">=", 3.) for i, a in enumerate(("noT", "noQ", "noI", "noP"))]
    for i, s in enumerate(PL): x = g("mid 40", s) - ref[s]; V += [(f"V{8+3*i} {s}: mid 40 - reference", x.mean(), "<=", -5.), (f"V{9+3*i} {s}: share worse by more than 1", (x > 1).mean(), "<=", .25), (f"V{10+3*i} {s}: settings with unserved sensors", float(sum(1 - S[k][s, "mid 40"][1] for k in ks)), "<=", 0.)]
    ok = [v <= b + 1e-9 if o == "<=" else v >= b - 1e-9 for _, v, o, b in V]; print(f"{len(ks)} settings"); [print(f"  {n:55s} {v:+7.2f} ({o} {b:g}) {'pass' if q else 'FAIL'}") for (n, v, o, b), q in zip(V, ok)]; print(f"verdicts: {sum(ok)} of {len(V)}\nNo verdict, against the better of C and C2 of the same simulator: mean, median, parts a b c d, worse by more than 1, settings with every sensor served, seconds")
    for s, ms in (("network", ["light 10", "mid 40"] + [f"{a} 40" for a in ("noT", "noQ", "noI", "noP")] + ["grey 40", "grey 80", "grey 160"]), (PL[0], ["mid 40", "grey 160"]), (PL[1], ["mid 40", "grey 160"])):
        for q in ms: x = g(q, s) - ref[s]; print(f"  {s:15s}{q:9s} {x.mean():+6.1f} {np.median(x):+6.1f} | " + " ".join(f"{x[parts == p].mean():+6.1f}" for p in "abcd" if (parts == p).any()) + f" | {int((x > 1).sum())} | {sum(S[k][s, q][1] for k in ks)} | {np.mean([S[k][s, q][2] for k in ks]):.1f}")
if __name__ == "__main__":
    md = sys.argv[1]; f = os.path.join(HERE, "heldout27_runs.csv") if md != "smoke" else "/home/claude/out/t27_smoke.csv"
    if md in ("smoke", "run"):
        t = time.time(); done = {key(r) for r in list(csv.reader(open(f)))[1:]} if os.path.exists(f) and md == "run" else set(); J = [k for k in (SMOKE if md == "smoke" else REG) if key(k) not in done]; print(f"{len(done)} settings done before, {len(J)} to do", flush=True)
        if not done: csv.writer(open(f, "w", newline="")).writerow(COL)
        with Pool(2) as p:
            for R in p.imap_unordered(job, J, chunksize=1):
                with open(f, "a", newline="") as fh: csv.writer(fh).writerows(R)
        print(f"{md}: finished, {time.time() - t:.0f} s")
    if md in ("smoke", "score"): verdicts(f)
