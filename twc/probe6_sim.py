"""Probe 6b, simulator: C4 under frequency reuse (dyn_env link_model "reuse") on the instances of held-out test 1
(seeds 100-104, already used; exploratory). Each instance is swept over the K values of its fixed-link sweep in
twc/heldout_link_c4_runs.csv, which is the uncontended baseline.
Usage: python twc/probe6_sim.py OUT.csv SNR_DB:S[,SNR_DB:S] [--procs 2]   (resumable)"""
import argparse, csv, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import run_link

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("configs"); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    base = [r for r in csv.DictReader(open(os.path.join(HERE, "heldout_link_c4_runs.csv"))) if r["link"] == "fixed"]
    done = set()
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0:
        for r in csv.DictReader(open(a.out)):
            done.add((r["layout"], r["M"], r["K"], r["seed"], r["C1"], float(r["snr0_db"]), int(r["S"])))
    jobs = []
    for cfg in a.configs.split(","):
        snr, S = cfg.split(":"); snr = float(snr); S = int(S)
        for r in base:
            if (r["layout"], r["M"], r["K"], r["seed"], r["C1"], snr, S) in done: continue
            jobs.append((r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]), "reuse",
                         float(r["C1"]), snr, "mf", 1200, r["planner"], "none", S))
    jobs.sort(key=lambda j: (j[0] != "core" or j[1] != 200, j[0], j[1]))
    print(f"{len(jobs)} runs ({len(done)} done)", flush=True)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh, Pool(a.procs) as pool:
        w = csv.DictWriter(fh, fieldnames=run_link.FIELDS)
        if new: w.writeheader()
        for i, row in enumerate(pool.imap_unordered(run_link.work, jobs, chunksize=1)):
            w.writerow(row); fh.flush()
            if i % 50 == 0: print(f"  {i + 1}/{len(jobs)}", flush=True)
