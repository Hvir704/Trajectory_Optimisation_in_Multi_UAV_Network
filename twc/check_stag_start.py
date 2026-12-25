"""Development, 18 SEEN settings of dev_t28 with fading (26 Dec 2026): does our method gain from starting at staggered maps (stag.ours_s), and does Bayesian optimisation started from the same runs do as well? s b: ours, staggered start, b runs. s+ b: ours for 40 runs, then the
statistical phase of bo_warm. sg b: per-station Bayesian optimisation started from the same staggered runs. 100 ln against the reference that includes the tuned staggered split (check_staggered_data.json).   python twc/check_stag_start.py [score]"""
import csv, json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np; from multiprocessing import Pool
import heldout28_fading as h
OUT = os.path.join(HERE, "check_stag_start_data.jsonl")
def job(k):
    import network_f as nf, bo_warm as w, stag; from check_log_links import full
    mk = lambda: nf.NetF(*k[1:]); R = {}; s = mk()
    def add(m, o): R.update({f"{m} {b}": (100 * np.log(full(s, d)[0]), int(full(s, d)[1]), round(t, 1)) for b, (d, _, t) in o.items()})
    add("s", stag.ours_s(mk(), (4, 10, 20, 40, 60))); add("sl", stag.ours_s(mk(), (10, 20), kaps=(0.,), rst=0))
    n = w.record(mk()); stag.ours_s(n, (40,)); add("s+", w.warm(n, (80, 160)))
    n = w.record(mk()); [n.run(d, 0) for d in stag.first(n)]; rng = np.random.default_rng(7)
    while len(n.D) < 6:
        q = w.mutate(rng, n.D[0], int(rng.integers(3, 11))); w.valid(n, q) and n.run(q, 0)
    add("sg", w.warm(n, (10, 20, 40, 80, 160))); return k, R
def score():
    S = h.load(os.path.join(HERE, "dev_t28_runs.csv")); T = {tuple(z[0]): min(z[1]["T"][0], z[1]["X"][0]) for z in json.load(open(os.path.join(HERE, "check_staggered_data.json")))}; Z = [json.loads(l) for l in open(OUT)]; key = lambda k: tuple(str(x) for x in k); W = np.array([k[6] for k, _ in Z])
    ref = np.array([min(T[tuple(k)], *(S[key(k)]["network", m][0] for m in ("C 0", "C2 0", "rule 0"))) for k, _ in Z]); A = {m: np.array([S[key(k)]["network", m] for k, _ in Z]) for m in ("one 40", "grey 40", "grey 80", "grey 160")}; A.update({m: np.array([r[m] for _, r in Z]) for m in Z[0][1]}); print(len(Z), "settings: mean, median | by band | worse by more than 1 | all served | s")
    for m, a in A.items(): x = a[:, 0] - ref; print(f"  {m:9s} {x.mean():+6.1f} {np.median(x):+6.1f} | " + " ".join(f"{int(v/1e3)}: {x[W == v].mean():+.1f}" for v in sorted(set(W))) + f" | {int((x > 1).sum())} | {int(a[:, 1].sum())} | {a[:, 2].mean():.0f}")
if __name__ == "__main__":
    print(__doc__)
    if "score" not in sys.argv:
        done = {tuple(json.loads(l)[0]) for l in open(OUT)} if os.path.exists(OUT) else set()
        with Pool(2) as p:
            for z in p.imap_unordered(job, [k for k in h.DEV if k not in done], chunksize=1):
                with open(OUT, "a") as f: f.write(json.dumps(z) + "\n")
    score()
