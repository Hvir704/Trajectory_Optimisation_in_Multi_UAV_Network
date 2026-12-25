"""Development of method30.run on the 18 seen settings of dev_t28 (26 Dec 2026).   python twc/check_method30.py"""
import json, os, sys; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np; from multiprocessing import Pool; import heldout28_fading as h
def job(k):
    import network_f as nf, method30 as m; from check_log_links import full
    s = nf.NetF(*k[1:]); return k, {str(b): (100 * np.log(full(s, d)[0]), int(full(s, d)[1]), t) for b, (d, _, t) in m.run(nf.NetF(*k[1:]), (4, 10, 20, 40, 80, 160)).items()}
if __name__ == "__main__":
    print(__doc__)
    with Pool(2) as p: Z = p.map(job, h.DEV, chunksize=1)
    S = h.load(os.path.join(HERE, "dev_t28_runs.csv")); T = {tuple(z[0]): min(z[1]["T"][0], z[1]["X"][0]) for z in json.load(open(os.path.join(HERE, "check_staggered_data.json")))}; key = lambda k: tuple(str(x) for x in k); W = np.array([k[6] for k, _ in Z]); old = np.array([min(S[key(k)]["network", m][0] for m in ("C 0", "C2 0", "rule 0")) for k, _ in Z]); ref = np.minimum(old, [T[k] for k, _ in Z])
    for b in Z[0][1]: a = np.array([r[b] for _, r in Z]); x = a[:, 0] - ref; print(f"{b:>4s} runs {x.mean():+6.1f} {np.median(x):+6.1f} | " + " ".join(f"{int(v/1e3)}: {x[W == v].mean():+.1f}" for v in sorted(set(W))) + f" | worse by more than 1: {int((x > 1).sum())} | all served {int(a[:, 1].sum())} | {a[:, 2].mean():.0f} s | against the old reference {(a[:, 0]-old).mean():+.1f}")
    json.dump(Z, open(os.path.join(HERE, "check_method30_data.json"), "w"))
