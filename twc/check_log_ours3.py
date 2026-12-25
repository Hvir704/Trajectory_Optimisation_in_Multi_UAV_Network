"""ours3 (learned error of the log-priced prediction) against ours2, Bayesian optimisation without the log (grey) and with only the first phase of ours (noprior), on the 28 seen settings of check_log_ablation (25 Dec 2026, exploratory).
  python twc/check_log_ours3.py"""
import json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from check_log_design import start, enc
from check_log_links import full
from ours3 import ours3
BB = (10, 20, 40, 80)
def job(k):
    n = nw.Net(*k[1:]); d0, _ = start(n); r = {}
    for nm, pr in (("ours3", True), ("noprior", False)):
        for b, (d, J, t) in ours3(n, d0, BB, prior=pr).items(): r[f"{nm} {b}"] = (*full(n, d), t, enc(d))
    return k, r
if __name__ == "__main__":
    print(__doc__); S = {tuple(k): r for k, r in json.load(open(os.path.join(HERE, "check_log_ablation_data.json")))}; ks = list(S)
    with Pool(2) as p:
        for k, r in p.imap(job, ks, chunksize=1): S[k].update(r)
    json.dump([[k, {m: v for m, v in S[k].items() if m.startswith(("ours3", "noprior"))}] for k in ks], open(os.path.join(HERE, "check_log_ours3_data.json"), "w"))
    B = np.array([min(np.log(S[k]["C 0"][0]), np.log(S[k]["C2 0"][0])) for k in ks]); g = lambda m: 100 * (np.array([np.log(S[k][m][0]) for k in ks]) - B)
    for m in ["light 10", "mid 40"] + [f"{a} {b}" for a in ("ours3", "noprior", "grey") for b in BB] + ["grey 160"]:
        x = g(m); y = g("ours3 40"); print(f"{m:10s} mean {x.mean():+6.1f} median {np.median(x):+6.1f} | parts " + " ".join(f"{x[[k[0] == p for k in ks]].mean():+6.1f}" for p in "abcd") + f" | ours3 40 better by more than 1 in {int((y < x - 1).sum())}, worse by more than 1 in {int((y > x + 1).sum())} | worse than the reference by more than 1 in {int((x > 1).sum())} | serves all {sum(S[k][m][1] for k in ks)} | {np.mean([S[k][m][2] for k in ks]):.1f} s")
