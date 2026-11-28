"""Probe 5b, simulator: C4 with per-sensor shadowing on the instances of held-out test 1 (seeds 100-104, already used;
exploratory, not a registered test). Every (cell, seed, link, K, plan rate) of twc/heldout_link_c4_runs.csv is rerun
with --shadow SCEN; the original rows are the no-shadowing baseline.
Usage: python twc/probe5_sim.py OUT.csv SCEN[,SCEN] [--procs 2]   (resumable)"""
import argparse, csv, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import run_link

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("scen"); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    base = list(csv.DictReader(open(os.path.join(HERE, "heldout_link_c4_runs.csv"))))
    done = set()
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0:
        for r in csv.DictReader(open(a.out)):
            done.add((r["layout"], r["M"], r["Emax"], r["K"], r["seed"], r["link"], r["C1"], r["plan_rate"], r["shadow"]))
    jobs = []
    for scen in a.scen.split(","):
        for r in base:
            key = (r["layout"], r["M"], r["Emax"], r["K"], r["seed"], r["link"], r["C1"], r["plan_rate"], scen)
            if key in done: continue
            pr = "ps" if r["plan_rate"] == "exact" else r["plan_rate"]
            jobs.append((r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]), r["link"],
                         float(r["C1"]), float(r["snr0_db"]), pr, 1200, r["planner"], scen))
    # slow core M200 first so the two workers finish together
    jobs.sort(key=lambda j: (j[0] != "core" or j[1] != 200, j[0], j[1]))
    print(f"{len(jobs)} runs ({len(done)} done)", flush=True)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh, Pool(a.procs) as pool:
        w = csv.DictWriter(fh, fieldnames=run_link.FIELDS)
        if new: w.writeheader()
        for i, row in enumerate(pool.imap_unordered(run_link.work, jobs, chunksize=1)):
            w.writerow(row); fh.flush()
            if i % 50 == 0: print(f"  {i + 1}/{len(jobs)}", flush=True)
