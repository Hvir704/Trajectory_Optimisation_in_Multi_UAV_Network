"""Do designs found with dyn/network.c keep their advantage in the main event simulator (event_stations.py)? (25 Dec 2026.) Designs are taken as stored, nothing is re-tuned: ours (light 10, mid 40), evolutionary search (640 runs, seed 0),
tuned common splits C and C2, start. Planners: cluster patrol (territories and tours as in network.c) and C4 (cyc, the authors' own: other territories and visiting rates). 100 ln of the summed age against the better of C and C2, both taken in the event simulator.
  python twc/check_log_transfer.py dev_t26_runs.csv check_log_transfer_dev     (seen settings)"""
import csv, json, os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
MS = ("light 10", "mid 40", "evo0 640", "C 0", "C2 0", "start 1"); PL = ("cluster_patrol", "cyc")
def job(a):
    k, D = a; import event_stations as es; n = nw.Net(*k[1:]); r = {}
    for pl in PL:
        for m in MS:
            e = D[m]; d = (np.array(e[0], np.int32), np.array(e[1]), np.array(e[2], np.int32)); t = time.time(); J, Jc, ch, un = es.simulate(n, d, pl); r[f"{pl}|{m}"] = (float(J.sum()), float(Jc.sum()), ch, un, time.time() - t)
    return k, r
def report(Z, S):
    for pl in PL:
        g = lambda m: np.array([100 * np.log(r[f"{pl}|{m}"][0]) for _, r in Z]); h = lambda m: np.array([100 * np.log(S[k][m][0]) for k, _ in Z]); B = np.minimum(g("C 0"), g("C2 0")); B0 = np.minimum(h("C 0"), h("C2 0")); parts = [k[0] for k, _ in Z]
        for m in ("light 10", "mid 40", "evo0 640", "start 1"):
            x, y = g(m) - B, h(m) - B0; print(f"{pl:15s} {m:9s} mean {x.mean():+6.1f} median {np.median(x):+6.1f} (network.c {y.mean():+6.1f} / {np.median(y):+6.1f}) | parts " + " ".join(f"{p} {x[[q == p for q in parts]].mean():+.1f}" for p in sorted(set(parts))) + f" | worse than the reference by more than 1 in {int((x > 1).sum())} of {len(x)} | correlation with network.c {np.corrcoef(x, y)[0, 1]:.2f} | settings with unserved sensors {sum(r[f'{pl}|{m}'][3] > 0 for _, r in Z)}")
        a = np.concatenate([g(m) - h(m) for m in MS]); print(f"{pl:15s} age in the event simulator against network.c, all designs: mean {a.mean():+.1f}, sd {a.std():.1f}; unserved: C {sum(r[f'{pl}|C 0'][3] > 0 for _, r in Z)}, C2 {sum(r[f'{pl}|C2 0'][3] > 0 for _, r in Z)}; last rate change median {np.median([r[f'{pl}|{m}'][2] for _, r in Z for m in MS]):.4f}, max {max(r[f'{pl}|{m}'][2] for _, r in Z for m in MS):.3f}; {np.mean([r[f'{pl}|{m}'][4] for _, r in Z for m in MS]):.1f} s a design")
if __name__ == "__main__":
    f, out = sys.argv[1:3]; print(__doc__); S = {}
    for r in csv.DictReader(open(os.path.join(HERE, f))): S.setdefault((r["part"], r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"])), {})[r["method"] + " " + r["runs"]] = (float(r["J"]), json.loads(r["design"]))
    with Pool(2) as p: Z = p.map(job, [(k, {m: S[k][m][1] for m in MS}) for k in S], chunksize=1)
    json.dump([[k, r] for k, r in Z], open(os.path.join(HERE, out + "_data.json"), "w")); report(Z, S)
