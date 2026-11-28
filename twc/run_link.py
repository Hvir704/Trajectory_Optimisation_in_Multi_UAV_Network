"""run_link.py -- simulator runs with a shared uplink band (dyn_env link_model="shared_ps"), bandwidth reserved per
UAV, or a fixed rate, for the TWC feasibility study (branch twc-explore; exploratory, not registered).

Every run goes through run_grid.one (same planner, coordination, horizon and settings as the paper's grid); the
link is switched on through run_grid._SIM_HOOK just before sim.run(), and the hook keeps the sim so the measured
hover load H (time-average number of concurrent uploads, post-burn-in) can be read back.

Link: a single upload alone gets C1 bit/s; the band W = C1 / log2(1 + SNR0); n uploads sharing W equally each get
r(n) = (W/n) log2(1 + n SNR0).
  --link fixed     : the paper's model, every upload at C1 (no contention)
  --link shared_ps : one band shared by the concurrent uploads (processor sharing in dyn_env)
  --link reserved  : W split among all K airborne UAVs whether uploading or not: every upload at r(K) (fixed rate)
The planner's rate estimate p.R:
  --plan-rate c1   : C1 (ignores contention; under shared_ps the planner then underestimates its hover time)
  --plan-rate ps   : Lambda / H(K), with H(K) the finite-source processor-sharing hover load at the nominal load
                     Lambda = M x lam (ex ante, no simulation input)
  --plan-rate X    : a number in bit/s
  For --link reserved the planner always gets the exact rate r(K).

usage (repo root):
  python twc/run_link.py OUT.csv --cells core:50:1.5e6 paper:100:1.5e6 --seeds 1-3 --K 2 3 4 5 6 \
      --link shared_ps --C1 0.5e6 [--snr0-db 20] [--plan-rate ps] [--iters 1200] [--procs 2]
--planner: any run_grid planner name (default sa; cyc = C4). Rows already in OUT.csv (same planner, cell, seed, K,
link, C1, plan rate, shadow) are skipped, so a run can be resumed.
--link reuse --S n [--h 100 --alpha 2] (probe 6): frequency reuse with co-channel interference (dyn_env "reuse"); the
planner's rate is reuse.plan_rate (ex-ante mean field on k-means territories); sub-band colours come from the planner's
own territories (reuse.sim_colours). The plan_rate field records "mf".
--shadow none|sh4|sh8|dense|high (probe 5b): per-sensor SNR gain g_i from surrogate_c4_shadow.gains (own RNG stream,
seed + 7770000). fixed: sensor i uploads at W log2(1 + SNR0 g_i); reserved: (W/K) log2(1 + K SNR0 g_i); shared_ps:
(W/n) log2(1 + n SNR0 g_i). The planner knows each sensor's factor (site survey); under shared_ps its rate is
Lambda'/H(K) with the time-equivalent load Lambda' = sum lam_i / rho_i, rho_i = log2(1 + SNR0 g_i)/log2(1 + SNR0)."""
import argparse, csv, math, os, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid

FIELDS = ["planner", "layout", "M", "Emax", "K", "seed", "link", "C1", "snr0_db", "plan_rate", "R_plan", "J", "J_age", "n_never",
          "H_meas", "H_pf", "P_bar", "drop_frac", "trunc_frac", "breach_frac", "reserve_dips", "mean_n", "secs",
          "sim_version", "shadow", "S"]
_LAST = {}


def r_n(W, n, snr0):
    return (W / n) * math.log2(1 + n * snr0)


def h_pf(W, Lam, K, snr0):
    """Hover load (mean number of concurrent uploads) of the finite-source processor-sharing band: K sources,
    total service rate C(n) = W log2(1 + n snr0), throughput Lam. p(n) ~ K!/(K-n)! theta^n / prod C(i).
    Returns nan if Lam is at or above the band's capacity with K uploads."""
    Cs = np.array([W * math.log2(1 + n * snr0) for n in range(1, K + 1)])
    if Lam >= Cs[-1] * 0.999999: return float("nan")
    def st(lt):
        lw = np.zeros(K + 1)
        for n in range(1, K + 1): lw[n] = lw[n - 1] + math.log(K - n + 1) + lt - math.log(Cs[n - 1])
        p = np.exp(lw - lw.max()); p /= p.sum()
        return float(p[1:] @ Cs), float(np.arange(K + 1) @ p)
    return st(brentq(lambda t: st(t)[0] - Lam, -80, 80))[1]


def work(a):
    lay, M, E, K, seed, link, C1, snr0_db, plan_rate, iters, planner, shadow = a[:12]
    S = a[12] if len(a) > 12 else 1
    snr0 = 10 ** (snr0_db / 10); W = C1 / math.log2(1 + snr0); Lam = M * run_grid.DynParams.lam_bits
    g = None
    if shadow != "none":
        from surrogate_c4_shadow import gains
        g = gains(shadow, M, seed)
        rho1 = np.log2(1 + snr0 * g) / math.log2(1 + snr0)
        Lam = float((run_grid.DynParams.lam_bits / rho1).sum())       # time-equivalent load at the reference SNR
    Hpf = h_pf(W, Lam, K, snr0)
    if link == "reuse":
        import reuse as _ru
        from theory_v3 import field as _field
        _p, _F = _field(lay, M, E, 12600.0, seed)
        R_plan = _ru.plan_rate(_F.pos, _p.home, K, min(S, K), C1, snr0, run_grid.DynParams.lam_bits); plan_rate = "mf"
    elif link == "reserved": R_plan = r_n(W, K, snr0)
    elif plan_rate == "c1": R_plan = C1
    elif plan_rate == "ps": R_plan = Lam / Hpf if np.isfinite(Hpf) else r_n(W, K, snr0)   # saturated: worst share
    else: R_plan = float(plan_rate)

    def hook(sim):
        p = sim.p
        p.R = R_plan
        if link == "shared_ps":
            p.link_model = "shared_ps"; p.link_W = W; p.link_snr0 = snr0
        if link == "reuse":
            import reuse as _ru
            p.link_model = "reuse"; p.link_W = W; p.link_snr0 = snr0; p.link_S = min(S, K)
            sim._col_fn = lambda: _ru.sim_colours(sim, p.link_S)
        if g is not None:
            n = K if link == "reserved" else 1
            sim.field.rate_fac = np.log2(1 + n * snr0 * g) / math.log2(1 + n * snr0)
            if link == "shared_ps": sim._g = g
        _LAST["sim"] = sim
    run_grid._SIM_HOOK = hook
    t = time.time()
    row = run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, planner, 12600.0, 43200.0, iters))
    sim = _LAST.pop("sim")
    H = sim._H_int / max(sim._measure_time, 1e-9) if link in ("shared_ps", "reuse") else float("nan")
    return dict(planner=planner, layout=lay, M=M, Emax=E, K=K, seed=seed, link=link, C1=C1, snr0_db=snr0_db,
                plan_rate=("exact" if link == "reserved" else plan_rate), R_plan=R_plan,
                J=row["J"], J_age=row["J_age"], n_never=row["n_never"], H_meas=H, H_pf=Hpf, P_bar=row["P_bar"],
                drop_frac=row["drop_frac"], trunc_frac=row["trunc_frac"], breach_frac=row["breach_frac"],
                reserve_dips=row["reserve_dips"], mean_n=row["mean_n"], secs=time.time() - t,
                sim_version=row["sim_version"] + {"shared_ps": "+ps", "reuse": "+reuse"}.get(link, ""), shadow=shadow, S=S)


def seeds(s):
    if "-" in s: a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--cells", nargs="+", required=True); ap.add_argument("--seeds", required=True)
    ap.add_argument("--K", nargs="+", type=int, required=True)
    ap.add_argument("--link", choices=["fixed", "shared_ps", "reserved", "reuse"], required=True)
    ap.add_argument("--S", type=int, default=1)
    ap.add_argument("--C1", type=float, required=True); ap.add_argument("--snr0-db", type=float, default=20.0)
    ap.add_argument("--plan-rate", default="ps"); ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--procs", type=int, default=2); ap.add_argument("--planner", default="sa")
    ap.add_argument("--shadow", default="none")
    a = ap.parse_args()
    pr = "exact" if a.link == "reserved" else ("mf" if a.link == "reuse" else a.plan_rate)
    done = set()
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0:
        for r in csv.DictReader(open(a.out)):
            if r.get("planner", "sa") != a.planner: continue
            done.add((r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]), r["link"], float(r["C1"]),
                      r["plan_rate"], r.get("shadow") or "none", int(r.get("S") or 1)))
    jobs = []
    for c in a.cells:
        lay, M, E = c.split(":"); M = int(M); E = float(E)
        for s in seeds(a.seeds):
            for K in a.K:
                if (lay, M, E, K, s, a.link, a.C1, pr, a.shadow, a.S) in done: continue
                jobs.append((lay, M, E, K, s, a.link, a.C1, a.snr0_db, a.plan_rate, a.iters, a.planner, a.shadow, a.S))
    print(f"{len(jobs)} runs ({len(done)} already in {a.out})", flush=True)
    if not jobs: sys.exit(0)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh, Pool(a.procs) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: w.writeheader()
        for row in pool.imap_unordered(work, jobs):
            w.writerow(row); fh.flush()
            print(f"  {row['layout']} M={row['M']} E={row['Emax']:.1e} K={row['K']} s={row['seed']} {row['link']} "
                  f"C1={row['C1']:.2g} plan {row['R_plan']:.3g}: J={row['J']:.4e} H={row['H_meas']:.3f} "
                  f"never={row['n_never']} trunc={row['trunc_frac']:.2f} {row['secs']:.0f}s", flush=True)
