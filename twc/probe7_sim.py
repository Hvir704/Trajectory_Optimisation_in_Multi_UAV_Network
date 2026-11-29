"""Probe 7: C4 runs with a trace; age at the destination (ground station at the depot) under carry-only delivery and
in-flight relay over a shared backhaul (twc/delivery.py). Exploratory (seen seeds only).
Usage: python twc/probe7_sim.py OUT.csv --cells LAY:M:E[...] --seeds 1-3 --K 2 3 ... --C1 2e6 [--procs 2]
       [--bh WB:SNR1KM:ENV[,...]] [--trace-dir DIR]   (resumable on (cell, seed, K, C1))
Each row: one simulation x one delivery mode / backhaul configuration."""
import argparse, csv, gzip, os, pickle, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import run_grid
import delivery as dv

FIELDS = ["layout", "M", "Emax", "K", "seed", "C1", "mode", "Wb", "snr1km_db", "env", "J_sim_age", "J_del",
          "busy_frac", "n_never", "secs", "planner"]
BH = None; TRACE_DIR = None; PLANNER = "cyc"


def work(a):
    lay, M, E, K, seed, C1 = a
    box = {}

    def hook(sim):
        sim.p.R = C1
        sim.trace = {"wp": {}, "visit": [], "land": []}
        box["sim"] = sim
    run_grid._SIM_HOOK = hook
    t0 = time.time()
    row = run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, PLANNER, 12600.0, 43200.0, 1200))
    sim = box["sim"]; p = sim.p; F = sim.field
    tr, recs = sim.trace, sim.records
    if TRACE_DIR:
        with gzip.open(os.path.join(TRACE_DIR, f"{lay}_{M}_{int(E)}_{K}_{seed}_{int(C1)}.pkl.gz"), "wb") as fh:
            pickle.dump({"trace": tr, "records": recs, "w": F.wi_base, "pos": F.pos, "home": p.home,
                         "Tb": p.T_burnin, "T": p.T_horizon}, fh)
    w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    base = dict(layout=lay, M=M, Emax=E, K=K, seed=seed, C1=C1, J_sim_age=row["J_age"], n_never=row["n_never"],
                planner=PLANNER)
    out = []
    for mode, deliv in (("collect", dv.collect(tr)), ("carry", dv.carry(tr, recs))):
        out.append(dict(base, mode=mode, Wb="", snr1km_db="", env="", J_del=dv.age_J(deliv, F.M, w, Tb, T), busy_frac=""))
    for wb, s1, env in BH:
        st = {}
        deliv = dv.relay(tr, recs, wb, s1, env, home=tuple(p.home), stats=st)
        out.append(dict(base, mode="relay", Wb=wb, snr1km_db=s1, env=env, J_del=dv.age_J(deliv, F.M, w, Tb, T),
                        busy_frac=round(st["busy_frac"], 4)))
    for r in out: r["secs"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out")
    ap.add_argument("--cells", nargs="+", required=True); ap.add_argument("--seeds", required=True)
    ap.add_argument("--K", nargs="+", type=int, required=True); ap.add_argument("--C1", type=float, default=2e6)
    ap.add_argument("--bh", default="1e5:0:fs,1e5:10:fs,1e5:20:fs,1e6:0:fs,1e6:10:fs,1e6:0:urban,1e6:10:urban,1e6:20:urban")
    ap.add_argument("--procs", type=int, default=2); ap.add_argument("--trace-dir", default=None)
    ap.add_argument("--planner", default="cyc")
    a = ap.parse_args()
    BH = [(float(x.split(":")[0]), float(x.split(":")[1]), x.split(":")[2]) for x in a.bh.split(",")]
    TRACE_DIR = a.trace_dir; PLANNER = a.planner
    if TRACE_DIR: os.makedirs(TRACE_DIR, exist_ok=True)
    from run_link import seeds
    done = set()
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0:
        for r in csv.DictReader(open(a.out)):
            if (r.get("planner") or "cyc") != a.planner: continue
            if r["mode"] == "relay":     # resume key includes the backhaul set (two configs can share an access rate C1)
                done.add((r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]), float(r["C1"]),
                          float(r["Wb"]), float(r["snr1km_db"]), r["env"]))
    jobs = [(c.split(":")[0], int(c.split(":")[1]), float(c.split(":")[2]), K, s, a.C1)
            for c in a.cells for s in seeds(a.seeds) for K in a.K]
    jobs = [j for j in jobs if not all(j + (wb, round(s1, 3), env) in {d[:6] + (d[6], round(d[7], 3), d[8]) for d in done}
                                       for wb, s1, env in BH)]
    jobs.sort(key=lambda j: (j[0] != "core", -j[1]))
    print(f"{len(jobs)} sims", flush=True)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh, Pool(a.procs) as pool:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: wr.writeheader()
        for i, rows in enumerate(pool.imap_unordered(work, jobs)):
            for r in rows: wr.writerow({k: r.get(k, "") for k in FIELDS})
            fh.flush()
            r0 = rows[0]
            print(f"{r0['layout']} M{r0['M']} K{r0['K']} s{r0['seed']}: sim {r0['J_sim_age']:.4g} collect "
                  f"{rows[0]['J_del']:.4g} carry {rows[1]['J_del']:.4g} relay " +
                  " ".join(f"{r['J_del']:.3g}" for r in rows[2:]) + f"  {r0['secs']}s", flush=True)
