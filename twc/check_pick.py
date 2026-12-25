"""Does a final selection on fresh draws help, also in the simulators in which nothing was chosen? (26 Dec 2026, the 12 settings of parts a of dev_t28, seen, fading.) Search as method29.run; then the m best designs are simulated again on q further tour starts and channel draws
(11, 12, ...; never used for scores) and the best mean over all their draws is returned. Same total number of runs: 40 = 40 + 0, 28 + 4 x 3, 25 + 5 x 3; 160 = 160 + 0, 130 + 10 x 3, 110 + 10 x 5. Designs in which a sensor was not served in any draw go last.
Scores: network_f, draws 1-7; event simulator with cluster patrol and C4 (100 ln).   python twc/check_pick.py"""
import json, os, sys; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np; from multiprocessing import Pool; import heldout28_fading as h
PLANS = ((40, 0, 0), (28, 4, 3), (25, 5, 3), (160, 0, 0), (130, 10, 3), (110, 10, 5))
def pick(n, D, Y, m, q, base=11):
    o = np.argsort([y.sum() for y in Y])[:m]; best = (np.inf, None)
    for i in o:
        r = [type(n).run(n, D[i], base + a)[0] for a in range(q)]; z = np.mean([Y[i].sum()] + [x[:, 0].sum() for x in r]) * (10 if any(x[:, 12].any() for x in r) else 1); best = min(best, (z, i))
    return D[best[1]]
def job(k):
    import network_f as nf, method29 as m, event_stations_f as ef; from check_log_links import full
    s = nf.NetF(*k[1:]); n = nf.NetF(*k[1:]); m.run(n, (160,)); R = {}
    for a, c, q in PLANS:
        d = pick(n, n.D[:a], n.Y[:a], c, q) if c else n.D[int(np.argmin([y.sum() for y in n.Y[:a]]))]
        R[f"{a}+{c}x{q}"] = [100 * np.log(full(s, d)[0])] + [100 * np.log(ef.simulate(s, d, p)[0].sum()) for p in ("cluster_patrol", "cyc")]
    return k, R
if __name__ == "__main__":
    print(__doc__)
    with Pool(2) as p: Z = p.map(job, [k for k in h.DEV if k[0] == "a" or k[6] in (2e5, 1e6)], chunksize=1)
    for a, b in ((0, 1), (0, 2), (3, 4), (3, 5)):
        ka, kb = ("{}+{}x{}".format(*PLANS[i]) for i in (a, b)); x = np.array([np.subtract(r[kb], r[ka]) for _, r in Z]); print(f"{kb} minus {ka}: network {x[:, 0].mean():+.2f} (better in {int((x[:, 0] < -1e-9).sum())}, worse in {int((x[:, 0] > 1e-9).sum())} of {len(x)}), cluster patrol {x[:, 1].mean():+.2f}, C4 {x[:, 2].mean():+.2f}")
    json.dump(Z, open(os.path.join(HERE, "check_pick_data.json"), "w"))
