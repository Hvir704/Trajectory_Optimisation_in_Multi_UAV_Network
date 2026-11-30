"""Spawn-safe runner for delivery-age simulations (Windows / multiprocessing 'spawn' compatible).
Every job carries all its inputs explicitly: (planner, layout, M, Emax, K, seed, C1, ((Wb, snr1km_db, env), ...)).
One simulation per job (fixed access link at C1, trace on); collect, carry and every listed relay config are computed
post hoc from the trace (twc/delivery.py). Rows as twc/probe7_sim.py FIELDS. Resumable on (planner, cell, K, seed, C1).
"""
import csv, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

FIELDS = ["layout", "M", "Emax", "K", "seed", "C1", "mode", "Wb", "snr1km_db", "env", "J_sim_age", "J_del",
          "busy_frac", "n_never", "secs", "planner"]


def work(job):
    import run_grid
    import delivery as dv
    pl, lay, M, E, K, seed, C1, bhs = job
    box = {}

    def hook(sim):
        sim.p.R = C1
        sim.trace = {"wp": {}, "visit": [], "land": []}
        box["sim"] = sim
    run_grid._SIM_HOOK = hook
    t0 = time.time()
    row = run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, 12600.0, 43200.0, 1200))
    sim = box["sim"]; p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records
    w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    base = dict(layout=lay, M=M, Emax=E, K=K, seed=seed, C1=C1, J_sim_age=row["J_age"], n_never=row["n_never"], planner=pl)
    out = [dict(base, mode="collect", Wb="", snr1km_db="", env="", J_del=dv.age_J(dv.collect(tr), F.M, w, Tb, T), busy_frac=""),
           dict(base, mode="carry", Wb="", snr1km_db="", env="", J_del=dv.age_J(dv.carry(tr, recs), F.M, w, Tb, T), busy_frac="")]
    for wb, s1, env in bhs:
        st = {}
        deliv = dv.relay(tr, recs, wb, s1, env, home=tuple(p.home), stats=st)
        out.append(dict(base, mode="relay", Wb=wb, snr1km_db=s1, env=env, J_del=dv.age_J(deliv, F.M, w, Tb, T),
                        busy_frac=round(st["busy_frac"], 4)))
    secs = round(time.time() - t0, 1)
    for r in out: r["secs"] = secs
    return out


def done_keys(path):
    d = set()
    if os.path.exists(path) and os.path.getsize(path) > 0:
        for r in csv.DictReader(open(path, newline="")):
            if r["mode"] == "collect":
                d.add((r["planner"], r["layout"], int(r["M"]), int(r["K"]), int(r["seed"]), round(float(r["C1"]), 1)))
    return d


def run_all(jobs, path, procs):
    from multiprocessing import Pool
    d = done_keys(path)
    todo = [j for j in jobs if (j[0], j[1], j[2], j[4], j[5], round(j[6], 1)) not in d]
    # slowest first (SA, large M, large K) so the pool finishes together
    todo.sort(key=lambda j: (j[0] != "sa", -j[2], -j[4]))
    print(f"{len(todo)} simulations to run ({len(jobs) - len(todo)} already done), {procs} processes", flush=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    t0 = time.time()
    with open(path, "a", newline="") as fh, Pool(procs) as pool:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: wr.writeheader()
        for i, rows in enumerate(pool.imap_unordered(work, todo, chunksize=1)):
            for r in rows: wr.writerow({k: r.get(k, "") for k in FIELDS})
            fh.flush()
            if i % 25 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"  {i + 1}/{len(todo)}  {el / 60:.1f} min elapsed, about {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left",
                      flush=True)
