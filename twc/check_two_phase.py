"""Development on the 18 SEEN settings of dev_t28 (with fading), 26 Dec 2026: (a) our design runs followed by the statistical phase (bo_warm.two_phase; switch after 10, 20 or 40 runs), (b) the published package BoTorch as competitor (bo_warm.bt).
Budgets 40, 80, 160; scores on tour starts and channels 1-7, 100 ln against the best of C, C2 and the workload rule from dev_t28_runs.csv.   python twc/check_two_phase.py [score]"""
import csv, json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np; from multiprocessing import Pool
import heldout28_fading as h
OUT = os.path.join(HERE, "check_two_phase_data.jsonl"); BUD = (40, 80, 160)
def job(k):
    import network_f as nf, bo_warm as w; from check_log_design import start; from check_log_links import full
    mk = lambda: nf.NetF(*k[1:]); n = mk(); d0, _ = start(n); R = {}
    for m, f in [(f"two{a}", lambda a=a: w.two_phase(mk, d0, tuple(b for b in BUD if b > a), n1=a)) for a in (10, 20, 40)] + [("bt", lambda: w.bt(mk, d0, BUD))]:
        for b, (d, _, s) in f().items(): J, ok = full(n, d); R[f"{m} {b}"] = (100 * np.log(J), int(ok), round(s, 1))
    return k, R
def score():
    S = h.load(os.path.join(HERE, "dev_t28_runs.csv")); Z = [json.loads(l) for l in open(OUT)]; key = lambda k: tuple(str(x) for x in k); print(len(Z), "settings; mean, median | by band in kHz | worse than the reference by more than 1 | all served | s"); W = np.array([k[6] for k, _ in Z]); ref = np.array([min(S[key(k)]["network", m][0] for m in ("C 0", "C2 0", "rule 0")) for k, _ in Z]); A = {}
    for m in ("one 40", "grey 40", "grey 80", "grey 160"): A[m] = np.array([S[key(k)]["network", m] for k, _ in Z])
    for m in Z[0][1]: A[m] = np.array([r[m] for _, r in Z])
    for m, a in A.items(): x = a[:, 0] - ref; print(f"  {m:9s} {x.mean():+6.1f} {np.median(x):+6.1f} | " + " ".join(f"{int(v/1e3)}: {x[W == v].mean():+.1f}" for v in sorted(set(W))) + f" | {int((x > 1).sum())} | {int(a[:, 1].sum())} | {a[:, 2].mean():.0f}")
    for a, b in (("two40 80", "grey 80"), ("two40 80", "grey 160"), ("two40 160", "grey 160"), ("two20 80", "grey 80"), ("two20 160", "grey 160"), ("two10 80", "grey 80"), ("two10 160", "grey 160"), ("bt 40", "grey 40"), ("bt 160", "grey 160"), ("one 40", "bt 40"), ("two40 160", "bt 160"), ("two40 80", "bt 80")): x = A[a][:, 0] - A[b][:, 0]; print(f"  {a} minus {b}: {x.mean():+.2f} (se {x.std(ddof=1)/len(x)**.5:.2f}), better in {int((x < 0).sum())}")
if __name__ == "__main__":
    print(__doc__)
    if "score" not in sys.argv:
        done = {tuple(json.loads(l)[0]) for l in open(OUT)} if os.path.exists(OUT) else set()
        with Pool(2) as p:
            for z in p.imap_unordered(job, [k for k in h.DEV if k not in done], chunksize=1):
                with open(OUT, "a") as f: f.write(json.dumps(z) + "\n")
    score()
