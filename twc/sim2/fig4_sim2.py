"""Fig. F4 data with SIM2: re-run the 748 collection runs behind Fig. F4 (test 4, C4, seed 115; every (W_t, beta, K) in
twc/heldout4_delivery_runs.csv, edge extensions included) with the trace on, and compute every relay age with both
simulator 1 (delivery.py, 2 s step) and SIM2 (sim2.cpp) on the same trace.
Reproducibility check: simulator 1's collect and relay ages from the re-run must equal the committed test-4 values.
Output: twc/sim2/fig4_sim2_runs.csv (columns of heldout17_sim2.FIELDS + sim = sim1|sim2), fig4_sim2_check.txt.
Usage: python twc/sim2/fig4_sim2.py [--procs N]"""
import csv, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); ROOT = os.path.dirname(TWC)
for d in (TWC, ROOT, HERE):
    if d not in sys.path: sys.path.insert(0, d)
import heldout3_delivery as h3
from heldout17_sim2 import work, FIELDS

OUT = os.path.join(HERE, "fig4_sim2_runs.csv"); CHECK = os.path.join(HERE, "fig4_sim2_check.txt")
RUNS4 = os.path.join(TWC, "heldout4_delivery_runs.csv")


def jobs():
    J = []; seen = set()
    for r in csv.DictReader(open(RUNS4, newline="")):
        if (r.get("planner") or "cyc") != "cyc" or r["seed"] != "115" or r["mode"] != "collect": continue
        C1 = float(r["C1"]); bhs = None
        for Wt in h3.WTS:
            for b in h3.BETAS:
                if abs(h3.c1_of(Wt, b) - C1) / C1 <= 1e-6: bhs = h3.bh_of(Wt, b)
        k = (r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), C1)
        if bhs is None or k in seen: continue
        seen.add(k); J.append(("cyc", r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), 115, C1, bhs))
    return J


def main():
    from multiprocessing import Pool
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    J = sorted(jobs(), key=lambda j: (-j[2], -j[4])); print(len(J), "collection runs", flush=True)
    ref = {}
    for r in csv.DictReader(open(RUNS4, newline="")):
        if (r.get("planner") or "cyc") == "cyc" and r["seed"] == "115":
            ref[(r["layout"], r["M"], r["K"], round(float(r["C1"]), 1), r["mode"], r["Wb"], r["snr1km_db"])] = float(r["J_del"])
    worst = 0.0; n = 0; t0 = time.time()
    with open(OUT, "w", newline="") as fh, Pool(procs) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS + ["sim"]); w.writeheader()
        for i, (a, b) in enumerate(pool.imap_unordered(work, J, chunksize=1)):
            for r in a:
                w.writerow({**{k: r.get(k, "") for k in FIELDS}, "sim": "sim1"})
                k = (r["layout"], str(r["M"]), str(r["K"]), round(float(r["C1"]), 1), r["mode"],
                     str(r["Wb"]) if r["Wb"] != "" else "", str(r["snr1km_db"]) if r["snr1km_db"] != "" else "")
                if k in ref:
                    worst = max(worst, abs(r["J_del"] / ref[k] - 1)); n += 1
            for r in b: w.writerow({**{k: r.get(k, "") for k in FIELDS}, "sim": "sim2"})
            fh.flush()
            if i % 50 == 0: print(f"  {i + 1}/{len(J)} {(time.time() - t0) / 60:.1f} min", flush=True)
    msg = (f"{len(J)} collection runs re-run; simulator-1 rows matched to the committed test-4 runs: {n}; "
           f"largest relative difference {worst:.3e}")
    open(CHECK, "w").write(msg + "\n"); print(msg)


if __name__ == "__main__":
    main()
