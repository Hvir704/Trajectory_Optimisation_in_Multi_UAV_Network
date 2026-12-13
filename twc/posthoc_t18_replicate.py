"""Post hoc (after test 18's registered result): noise floor of the fading worlds. Re-runs world F (or FI) of a test-18 part
with a second, independent realisation of the per-hover access shadowing and the backhaul shadowing (every random
seed of heldout18_fading.work salted with "|rep2"; same seeds of the layouts and planners). Compares realisation 2
with realisation 1 (the registered runs): ratio of ages at the same grid point, and the regret under realisation 2
of the optimum under realisation 1 and of the nominal-world optimum.
  python twc/posthoc_t18_replicate.py run b [--world FI] --procs 2   -> heldout18b_runs_Frep2.csv (_FIrep2.csv)
  python twc/posthoc_t18_replicate.py report b [--world FI]          -> posthoc_t18b_replicate.txt (_FI.txt)"""
import csv, os, sys, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import heldout18_fading as h18

_orig = zlib.crc32


def work_rep(job):
    zlib.crc32 = lambda b, *a: _orig(b + b"|rep2", *a)
    try:
        return h18.work(job)
    finally:
        zlib.crc32 = _orig


def run(part, procs, world="F"):
    from multiprocessing import Pool
    import time
    P = h18.PART[part]; path = os.path.join(HERE, f"heldout18{part}_runs_{world}rep2.csv")
    jobs = [j for j in h18.jobs(P) if j[0] == world]; d = h18.done_keys(path)
    todo = [j for j in jobs if (j[0], j[1], j[2], j[3], float(j[4]), j[5], j[6], round(j[7], 1), float(j[8])) not in d]
    print(f"{len(todo)} runs", flush=True); new = not os.path.exists(path) or os.path.getsize(path) == 0; t0 = time.time()
    with open(path, "a", newline="") as fh, Pool(procs) as pool:
        wr = csv.DictWriter(fh, fieldnames=h18.FIELDS)
        if new: wr.writeheader()
        for i, rows in enumerate(pool.imap_unordered(work_rep, todo, chunksize=1)):
            for r in rows: wr.writerow({k: r.get(k, "") for k in h18.FIELDS})
            fh.flush()
            if i % 100 == 0: print(f"  {i + 1}/{len(todo)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("RUN COMPLETE", flush=True)


def report(part, world="F"):
    import numpy as np
    P = h18.PART[part]
    s1, _ = h18.load_runs(P, h18.files(part)[0]); s2, _ = h18.load_runs(P, os.path.join(HERE, f"heldout18{part}_runs_{world}rep2.csv"))
    s2 = {world: s2[world]}; s1 = {world: s1[world], "N": s1["N"]}
    L = [f"Post hoc, test 18{part}: world {world}, second shadowing realisation (rep2) against the registered one (rep1)."]
    for pl in h18.PLANNERS:
        keys = [k for k in s2[world] if k[0] == pl and k in s1[world]]
        rat = np.array([s2[world][k][q] / s1[world][k][q] for k in keys for q in s2[world][k] if q in s1[world][k]])
        r1 = []; rN = []; same = 0
        for k in keys:
            cu2 = s2[world][k]; b2 = min(cu2.values())
            q1 = min(s1[world][k], key=lambda x: (s1[world][k][x], x)); qN = min(s1["N"][k], key=lambda x: (s1["N"][k][x], x))
            q2 = min(cu2, key=lambda x: (cu2[x], x)); same += q1 == q2
            r1.append(cu2[q1] / b2 - 1); rN.append(cu2[qN] / b2 - 1)
        r1 = np.array(r1); rN = np.array(rN)
        L.append(f"== {pl}: {len(keys)} questions; J(rep2)/J(rep1) at the same grid point: median {np.median(rat):.4f}, "
                 f"5-95% [{np.quantile(rat, .05):.3f}, {np.quantile(rat, .95):.3f}]")
        L.append(f"   regret under rep2 of the rep1 optimum: mean {100 * r1.mean():.2f}%, max {100 * r1.max():.1f}% "
                 f"(same grid point in {100 * same / len(keys):.0f}%); of the nominal-world optimum: mean {100 * rN.mean():.2f}%, "
                 f"max {100 * rN.max():.1f}%")
    out = os.path.join(HERE, f"posthoc_t18{part}_replicate" + ("" if world == "F" else f"_{world}") + ".txt"); open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    world = sys.argv[sys.argv.index("--world") + 1] if "--world" in sys.argv else "F"
    if sys.argv[1] == "run": run(sys.argv[2], int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2, world)
    else: report(sys.argv[2], world)
