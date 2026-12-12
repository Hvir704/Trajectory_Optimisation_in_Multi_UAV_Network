"""Held-out test 17: do the paper's results depend on the implementation of the delivery layer?
Protocol: twc/HELDOUT17_SIM2.md. Every collection run is post-processed twice on the same trace: by simulator 1
(twc/delivery.py, 2 s backhaul step, as in every earlier test) and by SIM2 (twc/sim2/sim2.cpp, event-driven, written
from the paper text). The test-16 methods and verdicts (heldout16_baselines.evaluate, unchanged) are then scored on
each simulator's runs.
Usage:
  python twc/heldout17_sim2.py count a|b
  python twc/heldout17_sim2.py run a|b [--procs N]
  python twc/heldout17_sim2.py score a|b [--procs N]
  T17_DRYRUN=1 python twc/heldout17_sim2.py run|score a|b   (seen-data dry run: seed 1, planner cyc, first cell; /tmp)"""
import csv, os, subprocess, sys, tempfile, time
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT, os.path.join(HERE, "sim2")):
    if d not in sys.path: sys.path.insert(0, d)
import heldout16_baselines as hb

SIM2 = os.path.join(HERE, "sim2", "sim2")
PART = {
    "a": dict(hb.PART["a"], SEEDS=[246], CELLS=[c for c in hb.PART["a"]["CELLS"] if c[1] == 100]),
    "b": dict(hb.PART["b"], SEEDS=[247], CELLS=hb.PART["b"]["CELLS"][:1]),
}
FIELDS = ["layout", "M", "Emax", "K", "seed", "C1", "mode", "Wb", "snr1km_db", "env", "J_sim_age", "J_del",
          "busy_frac", "n_never", "secs", "planner"]


DRY = os.environ.get("T17_DRYRUN") == "1"          # seen-data dry run: seed 1, planner cyc, first cell, /tmp files
if DRY:
    hb.PLANNERS[:] = ["cyc"]
    for _p in PART.values(): _p.update(SEEDS=[1], CELLS=_p["CELLS"][:1])


def files(part):
    b = os.path.join("/tmp" if DRY else HERE, f"heldout17{part}" + ("_dry" if DRY else ""))
    return b + "_runs_sim1.csv", b + "_runs_sim2.csv", b + "_score.txt"


def work(job):
    """One collection run -> (rows simulator 1, rows SIM2)."""
    import run_grid
    import delivery as dv
    from delivery_runner_real import side
    pl, lay, M, E, K, seed, C1, bhs = job
    box = {}

    def hook(sim):
        sim.p.R = C1; sim.trace = {"wp": {}, "visit": [], "land": []}; box["sim"] = sim
    run_grid._SIM_HOOK = hook
    t0 = time.time()
    row = run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, side(lay), 43200.0, 1200))
    sim = box["sim"]; p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records
    w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    base = dict(layout=lay, M=M, Emax=E, K=K, seed=seed, C1=C1, J_sim_age=row["J_age"], n_never=row["n_never"], planner=pl)
    r1 = [dict(base, mode="collect", Wb="", snr1km_db="", env="", J_del=dv.age_J(dv.collect(tr), F.M, w, Tb, T), busy_frac=""),
          dict(base, mode="carry", Wb="", snr1km_db="", env="", J_del=dv.age_J(dv.carry(tr, recs), F.M, w, Tb, T), busy_frac="")]
    for wb, s1, env in bhs:
        st = {}
        deliv = dv.relay(tr, recs, wb, s1, env, home=tuple(p.home), stats=st)
        r1.append(dict(base, mode="relay", Wb=wb, snr1km_db=s1, env=env, J_del=dv.age_J(deliv, F.M, w, Tb, T),
                       busy_frac=round(st["busy_frac"], 4)))
    t1 = time.time()
    fd, path = tempfile.mkstemp(suffix=".trace"); os.close(fd)
    with open(path, "w") as fh:
        fh.write(f"HEADER {F.M} {K} {float(Tb)!r} {float(T)!r} {float(p.home[0])!r} {float(p.home[1])!r} 100.0 10.0\n")
        fh.write("W " + " ".join(repr(float(x)) for x in w) + "\n")
        for k in sorted(tr["wp"]):
            for t, x, y in tr["wp"][k]: fh.write(f"WP {k} {float(t)!r} {float(x)!r} {float(y)!r}\n")
        for k, j, tv, tue, bits in tr["visit"]:
            fh.write(f"VISIT {k} {j} {float(tv)!r} {'nan' if tue is None else repr(float(tue))} {float(bits)!r}\n")
        for k, t in tr["land"]: fh.write(f"LAND {k} {float(t)!r}\n")
        for wb, s1, env in bhs: fh.write(f"CFG {float(wb)!r} {float(s1)!r} {env}\n")
    out = subprocess.run([SIM2, path], capture_output=True, text=True, check=True).stdout.splitlines()
    os.unlink(path)
    modes = {l.split()[1]: float(l.split()[2]) for l in out if l.startswith("MODE")}
    rel = [l.split() for l in out if l.startswith("RELAY")]
    r2 = [dict(base, mode="collect", Wb="", snr1km_db="", env="", J_del=modes["collect"], busy_frac=""),
          dict(base, mode="carry", Wb="", snr1km_db="", env="", J_del=modes["carry"], busy_frac="")]
    for (wb, s1, env), x in zip(bhs, rel):
        assert abs(float(x[1]) - wb) < 1e-6 * wb and x[3] == env
        r2.append(dict(base, mode="relay", Wb=wb, snr1km_db=s1, env=env, J_del=float(x[4]), busy_frac=round(float(x[5]), 4)))
    for r in r1: r["secs"] = round(t1 - t0, 1)
    for r in r2: r["secs"] = round(time.time() - t1, 1)
    return r1, r2


def run(part, procs):
    from multiprocessing import Pool
    P = PART[part]; f1, f2, _ = files(part)
    jobl = hb.jobs(P); done = hb.done_keys(f2)
    todo = [j for j in jobl if (j[0], j[1], j[2], float(j[3]), j[4], j[5], round(j[6], 1)) not in done]
    todo.sort(key=lambda j: (-j[2], -j[4]))
    print(f"{len(todo)} collection runs to do ({len(jobl) - len(todo)} done), {procs} processes", flush=True)
    new1 = not os.path.exists(f1) or os.path.getsize(f1) == 0; new2 = not os.path.exists(f2) or os.path.getsize(f2) == 0
    t0 = time.time()
    with open(f1, "a", newline="") as h1, open(f2, "a", newline="") as h2, Pool(procs) as pool:
        w1 = csv.DictWriter(h1, fieldnames=FIELDS); w2 = csv.DictWriter(h2, fieldnames=FIELDS)
        if new1: w1.writeheader()
        if new2: w2.writeheader()
        for i, (a, b) in enumerate(pool.imap_unordered(work, todo, chunksize=1)):
            for r in a: w1.writerow({k: r.get(k, "") for k in FIELDS})
            for r in b: w2.writerow({k: r.get(k, "") for k in FIELDS})
            h1.flush(); h2.flush()                     # simulator-1 row block written before the SIM2 block's key
            if i % 50 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"  {i + 1}/{len(todo)}  {el / 60:.1f} min, about {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left", flush=True)


def agreement(part):
    import numpy as np
    f1, f2, _ = files(part)
    key = lambda r: (r["planner"], r["layout"], r["M"], r["Emax"], r["K"], r["seed"], round(float(r["C1"]), 1), r["mode"],
                     r["Wb"], r["snr1km_db"], r["env"])
    A = {key(r): r for r in csv.DictReader(open(f1, newline=""))}
    B = {key(r): r for r in csv.DictReader(open(f2, newline=""))}
    common = sorted(set(A) & set(B))
    d = defaultdict(list); bz = defaultdict(list)
    for k in common:
        x, y = float(A[k]["J_del"]), float(B[k]["J_del"]); d[k[7]].append(x / y - 1)
        if k[7] == "relay": bz["sim1"].append(float(A[k]["busy_frac"])); bz["sim2"].append(float(B[k]["busy_frac"]))
    L = [f"rows: simulator 1 {len(A)}, SIM2 {len(B)}, matched {len(common)}"]
    for m in ("collect", "carry", "relay"):
        v = np.array(d[m]); a = np.abs(v)
        L.append(f"{m}: {len(v)} rows; J1/J2 - 1: median {np.median(v) * 100:+.4f}%, median |.| {np.median(a) * 100:.4f}%, "
                 f"95th |.| {np.quantile(a, .95) * 100:.4f}%, max |.| {a.max() * 100:.4f}%, simulator 1 higher in {100 * np.mean(v > 0):.1f}%")
    v1, v2 = np.array(bz["sim1"]), np.array(bz["sim2"])
    L.append(f"relay busy fraction: simulator 1 mean {v1.mean():.4f}, SIM2 mean {v2.mean():.4f}")
    a1 = max(np.abs(d["collect"]).max(), np.abs(d["carry"]).max()) <= 1e-9 and len(common) == len(A) == len(B)
    rr = np.abs(np.array(d["relay"]))
    a2 = rr.max() <= 0.01 and np.median(rr) <= 0.001
    L.append(f"A1 collect and carry agree to 1e-9 in every run, every row matched: {'PASS' if a1 else 'FAIL'}")
    L.append(f"A2 relay: max |J1/J2 - 1| {rr.max() * 100:.3f}% <= 1% and median {np.median(rr) * 100:.4f}% <= 0.1%: {'PASS' if a2 else 'FAIL'}")
    return L


def score(part, procs):
    import numpy as np
    P = PART[part]; f1, f2, SCORE = files(part); hb.PART[part] = P            # in memory only; file unchanged
    L = [f"TWC held-out test 17{part}: seeds {P['SEEDS']}, cells {P['CELLS']}; g_a {P['GAS']}; g_b {P['GBS']}; "
         f"backhaul {P['ENVS']}; W_t {hb.WTS}; beta grid {hb.BETAS}. Simulator 1 = delivery.py (dt 2 s); SIM2 = sim2.cpp."]
    L += ["", "-- agreement on identical traces"] + agreement(part)
    res = {}
    for name, f in (("sim1", f1), ("sim2", f2)):
        out = os.path.join("/tmp" if DRY else HERE, f"heldout17{part}{'_dry' if DRY else ''}_{name}_score16.txt")
        hb.score(part, procs, runs=f, out=out)
        res[name] = open(out).read()
    verdict = {}
    for name in res:
        for line in res[name].splitlines():
            if line.startswith("== planner"): pl = line.split()[2].rstrip(":")
            if line[:2] in ("S1", "S2", "S3", "S4", "S5", "S6"):
                verdict[(name, pl, line[:2])] = line.rstrip().endswith("PASS")
    ch = {}
    for name in res:
        rows = list(csv.DictReader(open(os.path.join("/tmp" if DRY else HERE, f"heldout17{part}{'_dry' if DRY else ''}_{name}_score16.txt.choices.csv"), newline="")))
        ch[name] = {tuple(r[c] for c in ("planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env")): r for r in rows}
    sim2_runs, _ = hb.load_runs(P, f2)
    for pl in hb.PLANNERS:
        L += ["", f"== planner {pl}"]
        pat1 = [verdict.get(("sim1", pl, s)) for s in ("S1", "S2", "S3", "S4", "S5", "S6")]
        pat2 = [verdict.get(("sim2", pl, s)) for s in ("S1", "S2", "S3", "S4", "S5", "S6")]
        L.append(f"test-16 verdicts S1-S6, simulator 1: {['PASS' if x else 'FAIL' for x in pat1]}")
        L.append(f"test-16 verdicts S1-S6, SIM2:        {['PASS' if x else 'FAIL' for x in pat2]}")
        L.append(f"V1 same S1-S6 pattern under both simulators: {'PASS' if pat1 == pat2 else 'FAIL'}")
        v2 = all(verdict.get(("sim2", pl, s)) for s in ("S1", "S2", "S5", "S6"))
        L.append(f"V2 S1, S2, S5, S6 pass under SIM2: {'PASS' if v2 else 'FAIL'}")
        ro, rs = [], []
        for k, r in ch["sim1"].items():
            if k[0] != pl: continue
            kk = (k[0], k[1], int(k[2]), float(k[3]), int(k[4]), float(k[5]), float(k[6]), float(k[7]), k[8])
            cu = sim2_runs.get(kk)
            if cu is None: continue
            best = min(cu.values())
            ro.append(cu[(float(r["beta_star"]), int(r["K_star"]))] / best - 1)
            rs.append(cu[(float(r["beta_screen10"]), int(r["K_screen10"]))] / best - 1)
        ro, rs = np.array(ro), np.array(rs)
        v3 = len(ro) > 0 and ro.mean() <= 0.001 and rs.mean() <= 0.003
        L.append(f"V3 under SIM2, regret of simulator 1's optimum: mean {ro.mean() * 100:.3f}% (<= 0.10%), max {ro.max() * 100:.2f}%, "
                 f"exact {100 * np.mean(ro == 0):.1f}%; of simulator 1's screen-10 choice: mean {rs.mean() * 100:.3f}% (<= 0.30%), "
                 f"max {rs.max() * 100:.2f}% ({len(ro)} questions): {'PASS' if v3 else 'FAIL'}")
    L += ["", "-- full test-16 tables: heldout17" + part + "_sim1_score16.txt, heldout17" + part + "_sim2_score16.txt"]
    open(SCORE, "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    mode, part = sys.argv[1], sys.argv[2]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "count": print(len(hb.jobs(PART[part])), "collection runs")
    elif mode == "run": run(part, procs)
    elif mode == "score": score(part, procs)
