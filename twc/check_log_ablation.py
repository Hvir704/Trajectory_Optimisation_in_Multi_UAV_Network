"""What do the prices, the interference and the use of all logs contribute, and does Bayesian optimisation do as well? (25 Dec 2026, exploratory: the 28 seen settings of the replay of test 26, dev_t26_runs.csv, from which ours, evolutionary
search and the conventional designs are taken.) Scores: tour starts 1-7, 100 ln against the better of C and C2.
  noT: no time-share prices (energy, access, fleet have no predicted effect)   noQ: no queue price   noI: rates recomputed without interference   noP: neither prices nor interference (interpolation and allowance only)
  one: only the nearest log per station   last: first version, only the log of the best design so far      BO: bo_stations.py, grey (per station) and black (sum).      python twc/check_log_ablation.py"""
import csv, ctypes, json, os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from check_log_design import start, ours, ours2, enc
from check_log_links import full
from bo_stations import bo
A = ctypes.CDLL(os.path.join(HERE, "dyn", "libplanner_ablate.so")); P0 = nw.P
for f in ("predict", "plan", "hashd", "run_new", "run_free", "predict2", "plan2"): getattr(A, f).argtypes = getattr(P0, f).argtypes; getattr(A, f).restype = getattr(P0, f).restype
def ablate(n, d0, b, t=1, q=1, i=1, **kw):
    for k, v in (("sw_t", t), ("sw_q", q), ("sw_i", i)): ctypes.c_int.in_dll(A, k).value = v
    nw.P = A
    try: o, _ = ours2(n, d0, b, **kw); return o[b] if b in o else o[max(o)]
    finally: nw.P = P0
MID = dict(near=2, ns=24, rst=2); VAR = {"same": {}, "noT": dict(t=0), "noQ": dict(q=0), "noI": dict(i=0), "noP": dict(t=0, q=0, i=0), "one": dict(near=1)}; BB = (10, 20, 40, 80, 160)
def job(k):
    part, lay, M, E, seed, G, W, ga, gb = k; n = nw.Net(lay, M, E, seed, G, W, ga, gb); d0, _ = start(n); r = {}
    for nm, v in VAR.items():
        t = time.time(); d, J = ablate(n, d0, 40, **{**MID, **v}); r[f"{nm} 40"] = (*full(n, d), time.time() - t, enc(d))
    o, _ = ours(n, d0, 40); r["last 40"] = (*full(n, o[40][0]), 0., enc(o[40][0]))
    for kind in ("grey", "black"):
        for b, (d, J, t) in bo(n, d0, BB if kind == "grey" else BB[:4], kind).items(): r[f"{kind} {b}"] = (*full(n, d), t, enc(d))
    return k, r
if __name__ == "__main__":
    print(__doc__); S = {}
    for r in csv.DictReader(open(os.path.join(HERE, "dev_t26_runs.csv"))): S.setdefault((r["part"], r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"])), {})[r["method"] + " " + r["runs"]] = (float(r["J"]), int(r["served"]), float(r["seconds"]), json.loads(r["design"]))
    ks = list(S)
    if "quick" in sys.argv: ks = ks[:2]
    with Pool(2) as p: Z = dict(p.map(job, ks, chunksize=1))
    for k in ks: S[k].update(Z[k])
    json.dump([[k, {m: v for m, v in S[k].items()}] for k in ks], open(os.path.join(HERE, "check_log_ablation_data.json" if "quick" not in sys.argv else "../../../tmp_quick.json"), "w"))
    B = np.array([min(np.log(S[k]["C 0"][0]), np.log(S[k]["C2 0"][0])) for k in ks]); g = lambda m: 100 * (np.array([np.log(S[k][m][0]) for k in ks]) - B)
    print("copy of the planner with all switches on equals the original:", max(abs(S[k]["same 40"][0] / S[k]["mid 40"][0] - 1) for k in ks)); m40 = g("mid 40")
    for m in ["light 10", "mid 40"] + [f"{v} 40" for v in ("noT", "noQ", "noI", "noP", "one", "last")] + [f"{a} {b}" for a in ("grey", "black") for b in (BB if a == "grey" else BB[:4])]:
        x = g(m); print(f"{m:10s} mean {x.mean():+6.1f} median {np.median(x):+6.1f} | parts a b c d " + " ".join(f"{x[[k[0] == p for k in ks]].mean() if any(k[0]==p for k in ks) else np.nan:+6.1f}" for p in "abcd") + f" | mid 40 is better in {int((m40 < x - 1e-9).sum())}, by more than 1 in {int((m40 < x - 1).sum())}, worse by more than 1 in {int((m40 > x + 1).sum())} | serves all {sum(S[k][m][1] for k in ks)} | {np.mean([S[k][m][2] for k in ks]):.1f} s")
    x = (g("evo0 40") + g("evo1 40")) / 2; y = (g("evo0 640") + g("evo1 640")) / 2; print(f"evolutionary search 40 / 640 runs: {x.mean():+.1f} / {y.mean():+.1f}")
