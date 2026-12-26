"""Which Bayesian optimisation is the stronger competitor under the reach margin? 12 SEEN settings (seeds 315, 318, 319), own simulator, scoring draws 1-7: "sg" = method32.stat (penalty rule of our own statistical phase), "sc" = method33.stat (constraint modelled). Ages of sg, ours and the references from dev_t31_runs.csv.   python twc/check_method33.py run | table"""
import csv, json, os, sys; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, heldout31_curve as h
from multiprocessing import Pool
from check_method32 import DEV
F = os.path.join(HERE, "check_method33_data.json"); F2 = os.path.join(HERE, "check_method33_ours.json")
def job(k): import network_f as nf, method33 as m; from check_log_links import full; n = nf.NetF(*k[1:]); return k, {b: (*full(n, d), t) for b, (d, _, t) in m.stat(nf.NetF(*k[1:]), h.B).items()}
def job2(k): import network_f as nf, method33 as m; from check_log_links import full; n = nf.NetF(*k[1:]); return k, {b: (*full(n, d), t) for b, (d, _, t) in m.ours(nf.NetF(*k[1:]), h.B).items()}
if __name__ == "__main__":
    if sys.argv[1] == "run":
        with Pool(2) as p: json.dump(p.map(job, DEV, chunksize=1), open(F, "w"))
    if sys.argv[1] == "ours":
        with Pool(2) as p: json.dump(p.map(job2, DEV, chunksize=1), open(F2, "w"))
    print(__doc__); S = h.load(os.path.join(HERE, "dev_t31_runs.csv")); Z = {tuple(str(x) for x in k): r for k, r in json.load(open(F))}; ks = sorted(S); g = lambda m: h.val(S, ks, "network", m); f = lambda x: f"{x.mean():+.1f} (median {np.median(x):+.1f}, se {h.se(x):.1f}, better in {int((x < 0).sum())})"
    for b in h.B: c = np.array([100 * np.log(Z[k][str(b)][0]) for k in ks]); print(f"{b:3d} runs: against the full reference: ours {f(g(f'ours {b}') - g('NEW'))}; sg {f(g(f'sg {b}') - g('NEW'))}; sc {f(c - g('NEW'))}\n          ours minus sc {f(g(f'ours {b}') - c)}; sc minus sg {f(c - g(f'sg {b}'))}; sc serves every sensor in {sum(Z[k][str(b)][1] for k in ks)}; {np.mean([Z[k][str(b)][2] for k in ks]):.0f} s")
    if os.path.exists(F2):
        O = {tuple(str(x) for x in k): r for k, r in json.load(open(F2))}; print("ours with the constrained statistical phase after run 40 (method33.ours)")
        for b in h.B: o = np.array([100 * np.log(O[k][str(b)][0]) for k in ks]); c = np.array([100 * np.log(Z[k][str(b)][0]) for k in ks]); print(f"{b:3d} runs: against the full reference {f(o - g('NEW'))}; against the earlier form {f(o - g(f'ours {b}'))}; against sc {f(o - c)}; {np.mean([O[k][str(b)][2] for k in ks]):.0f} s")
