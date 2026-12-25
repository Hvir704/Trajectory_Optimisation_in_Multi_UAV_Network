"""How far are our designs from the TRUE best? (25 Dec 2026, seen seeds, no fading.) Two stations, four slices, energy in steps of 0.1, 1-5 UAVs per station: 278 different band maps (slices interchangeable; those without uploads at a station left
out) x 9 energy splits x 25 fleets. Every design is simulated (tour start 0) and the best is known. Our method and the per-station Bayesian optimisation get 10, 20 and 40 runs on the same grid; gaps in 100 ln on tour start 0, the start they are chosen on.
Same method and settings as in tests 26 to 28 (one = nearest log only; start design: 3 access, 1 backhaul slice). The interference-free bound of check_gap_bound.py is computed on the same grid, so that its distance to the true best is known.   python twc/check_small_exact.py"""
import itertools, json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
nw.DU = 0.1; nw.KX = 6
import check_log_design as cd
from check_log_predict import mutate
from multiprocessing import Pool
LAY = (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262)); GA = ((1e8, 1e8), (1e7, 1e9))
def maps():
    t = list(itertools.product(range(3), repeat=2)); return [np.array(m, np.int32).T for m in itertools.combinations_with_replacement(t, 4) if all(any(x[g] == 1 for x in m) for g in (0, 1))]
def job(a):
    lay, W, ga, gb = a; n = nw.Net(*lay, 2, W, ga, gb, 4); t = time.time(); best = np.inf; V = []
    for U in maps():
        for e in range(1, 10):
            u = np.array([e / 10, 1 - e / 10])
            for K in itertools.product(range(1, 6), repeat=2):
                J = n.run((U, u, np.array(K)), 0)[0][:, 0].sum(); V.append(J)
                if J < best: best, B = J, (U.tolist(), u.tolist(), list(K))
    te = time.time() - t; V = np.sort(np.array(V)); d0, ok = cd.start(n, 3, 1); r = {"start": cd.J1(n, d0)}; from bo_stations import bo
    for nm, kw in (("light", dict(kaps=(0.,), near=2, ns=24)), ("mid", dict(near=2, ns=24, rst=2)), ("one", dict(near=1, ns=24, rst=2))): o, _ = cd.ours2(n, d0, 40, **kw); r.update({f"{nm} {b}": float(o[b][1]) for b in (10, 20, 40)})
    for b, (d, J, _) in bo(n, d0, (10, 20, 40), "grey").items(): r[f"grey {b}"] = float(J)
    from check_gap_bound import NetI, bound; lb = bound(NetI(*lay, 2, W, ga, gb, 4), 4, 10, 5); r["bound"], r["cautious bound"] = lb
    return a, best, B, len(V), {k: (100 * np.log(v / best), int(np.searchsorted(V, v - 1e-9))) for k, v in r.items()}, te
if __name__ == "__main__":
    print(__doc__); print(len(maps()), "band maps with uploads at both stations"); J = [(l, W, *g) for l in LAY for W in (2e5, 1e6) for g in GA[:1]]; Z = []
    with Pool(2) as p:
        for z in p.imap(job, J, chunksize=1): Z.append(z); print(f"{z[0][0][0]:17s} W {z[0][1]/1e3:4.0f}: {z[3]} designs, best {z[2]}; gap (rank): " + ", ".join(f"{k} {g:.2f} ({q})" for k, (g, q) in z[4].items()) + f"; {z[5]:.0f} s", flush=True)
    for k in Z[0][4]: x = np.array([z[4][k][0] for z in Z]); print(f"{k:9s} mean gap {x.mean():.2f}, median {np.median(x):.2f}, worst {x.max():.2f}, exact optimum found in {int((x < 1e-9).sum())} of {len(x)}")
    json.dump([[z[0], z[1], z[2], z[3], z[4]] for z in Z], open(os.path.join(HERE, "check_small_exact_data.json"), "w"))
