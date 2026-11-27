"""run_link.py -- simulator runs with a shared uplink band (dyn_env link_model="shared_ps") or a fixed rate, for the
TWC feasibility study (branch twc-explore; exploratory, not registered).

Every run goes through run_grid.one (same planner, coordination, horizon and settings as the paper's grid); the
link is switched on through run_grid._SIM_HOOK just before sim.run(), and the hook keeps the sim so the measured
hover load H (time-average number of concurrent uploads, post-burn-in) can be read back.

Link: a single upload alone gets C1 bit/s; the band W = C1 / log2(1 + SNR0); n concurrent uploads each get
(W/n) log2(1 + n SNR0). --link fixed runs the paper's model with R = C1 (no contention).
The planner's rate estimate p.R: --plan-rate c1 (C1) or a number in bit/s.

usage (repo root):
  python twc/run_link.py OUT.csv --cells core:50:1.5e6 paper:100:1.5e6 --seeds 1-3 --K 2 3 4 5 6 \
      --link shared_ps --C1 0.5e6 [--snr0-db 20] [--plan-rate c1] [--iters 1200] [--procs 2]
Rows already in OUT.csv (same cell, seed, K, link, C1) are skipped, so a run can be resumed."""
import argparse, csv, math, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_grid

FIELDS = ["layout", "M", "Emax", "K", "seed", "link", "C1", "snr0_db", "plan_rate", "J", "J_age", "n_never",
          "H_meas", "P_bar", "drop_frac", "trunc_frac", "breach_frac", "reserve_dips", "mean_n", "secs", "sim_version"]
_LAST = {}


def work(a):
    lay, M, E, K, seed, link, C1, snr0_db, plan_rate, iters = a
    snr0 = 10 ** (snr0_db / 10)

    def hook(sim):
        p = sim.p
        p.R = C1 if plan_rate == "c1" else float(plan_rate)
        if link == "shared_ps":
            p.link_model = "shared_ps"; p.link_W = C1 / math.log2(1 + snr0); p.link_snr0 = snr0
        _LAST["sim"] = sim
    run_grid._SIM_HOOK = hook
    t = time.time()
    row = run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, "sa", 12600.0, 43200.0, iters))
    sim = _LAST.pop("sim")
    H = sim._H_int / max(sim._measure_time, 1e-9) if link == "shared_ps" else float("nan")
    return dict(layout=lay, M=M, Emax=E, K=K, seed=seed, link=link, C1=C1, snr0_db=snr0_db, plan_rate=plan_rate,
                J=row["J"], J_age=row["J_age"], n_never=row["n_never"], H_meas=H, P_bar=row["P_bar"],
                drop_frac=row["drop_frac"], trunc_frac=row["trunc_frac"], breach_frac=row["breach_frac"],
                reserve_dips=row["reserve_dips"], mean_n=row["mean_n"], secs=time.time() - t,
                sim_version=row["sim_version"] + ("+ps" if link == "shared_ps" else ""))


def seeds(s):
    if "-" in s: a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--cells", nargs="+", required=True); ap.add_argument("--seeds", required=True)
    ap.add_argument("--K", nargs="+", type=int, required=True); ap.add_argument("--link", choices=["fixed", "shared_ps"], required=True)
    ap.add_argument("--C1", type=float, required=True); ap.add_argument("--snr0-db", type=float, default=20.0)
    ap.add_argument("--plan-rate", default="c1"); ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for r in csv.DictReader(open(a.out)):
            done.add((r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]), r["link"], float(r["C1"])))
    jobs = []
    for c in a.cells:
        lay, M, E = c.split(":"); M = int(M); E = float(E)
        for s in seeds(a.seeds):
            for K in a.K:
                if (lay, M, E, K, s, a.link, a.C1) in done: continue
                jobs.append((lay, M, E, K, s, a.link, a.C1, a.snr0_db, a.plan_rate, a.iters))
    print(f"{len(jobs)} runs ({len(done)} already in {a.out})", flush=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh, Pool(a.procs) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: w.writeheader()
        for row in pool.imap_unordered(work, jobs):
            w.writerow(row); fh.flush()
            print(f"  {row['layout']} M={row['M']} E={row['Emax']:.1e} K={row['K']} s={row['seed']} {row['link']} "
                  f"C1={row['C1']:.2g}: J={row['J']:.4e} H={row['H_meas']:.3f} never={row['n_never']} "
                  f"drop={row['drop_frac']:.3f} {row['secs']:.0f}s", flush=True)
