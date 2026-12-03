"""size_fleet.py -- Algorithm 1 of the paper, end to end, for one field: the rule's fleet size and the local check.

Given a layout, an energy inventory and a planner, it
  1. computes the point predictor l = min(floor K_reach, round K_commute) with commute inputs estimated before
     deployment (exante_rc.exante at the first size of the standard sweep, as in every registered test);
  2. computes the planner's served-set rule and the local check's two candidates (c1, c2) with the same code the
     registered tests used: theory_v37.rule, which routes
       sa, rr_tour            -> theory_v35 (crowding hop at its fixed point; test 6)
       cyc, cluster_patrol    -> theory_v35 territorial surrogate (test 6)
       liu_mpga               -> theory_v36 territorial surrogate with Liu et al.'s partition (test 7)
       gzz_rev                -> theory_v37, Gao et al. sized from its own offline plan (test 8);
     any other planner is not covered by a tested surrogate: c1, c2 then come from the v3.3 rule (localcheck,
     fixed territories) and the output says so;
  3. unless --no-sim, simulates every size of the local check {c-1, c, c+1 : c in {c1, c2}} with the planner, the
     12 h mission of the paper (3 h burn-in) and the registered settings, and returns the size with the lowest J.
It changes no registered file; it only calls them.

usage:
  python size_fleet.py --layout paper --M 100 --Emax 1.5e6 --seed 1 --planner cyc [--L 12600] [--procs 4] [--no-sim]
  python size_fleet.py --layout real:chicago_aot --M 93 --Emax 6.53e6 --seed 1 --planner sa --L 41105.5
(real:<name> layouts are made by make_real_layout.py; their L must match layouts/<name>.json.)
"""
import argparse, math, time
from multiprocessing import Pool
import numpy as np
from theory_v3 import field, old_rule
import theory_v37, localcheck
from exante_rc import exante
from run_grid import one, k_range

COVERED = {"sa", "rr_tour", "cyc", "cluster_patrol", "liu_mpga", "gzz_rev"}
TH = 43200.0          # T_b + T = 12 h, as in every registered test


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layout", required=True); ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--Emax", type=float, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--planner", required=True); ap.add_argument("--L", type=float, default=12600.0)
    ap.add_argument("--procs", type=int, default=2); ap.add_argument("--no-sim", action="store_true")
    a = ap.parse_args()

    p, F = field(a.layout, a.M, a.Emax, a.L, a.seed); r = np.linalg.norm(F.pos - p.home, axis=1)
    U = (1 - p.rho) * a.Emax
    K_reach = p.v * U / (2 * p.Pf * r.max() + p.v * p.Ph * p.B_bits / p.R)
    K_ref = min(k_range(a.layout, a.M, a.Emax, a.seed, a.L))
    rc, Pb, _ = exante(p, r, np.full(a.M, p.lam_bits), F.pos, K_ref)
    ell = old_rule(p, r, rc, Pb)
    key = (a.layout, a.M, a.L, a.seed)
    print(f"field {a.layout} M={a.M} Emax={a.Emax:.3g} J L={a.L:.0f} m seed={a.seed}; planner {a.planner}")
    print(f"  K_reach = {K_reach:.2f}; ex-ante r_c = {rc:.0f} m, P_bar = {Pb:.1f} W (at K_ref = {K_ref}); "
          f"point predictor l = {ell}")
    if a.planner in COVERED:
        c1, j1, c2 = theory_v37.rule(p, F, rc, Pb, a.planner, a.seed, key=key)
        print(f"  served-set rule: K = {c1} ({j1} sensor(s) stranded); second candidate c2 = {c2}")
    else:
        c1, c2 = localcheck.candidates(p, F, rc, Pb, key=key, shared=False)
        print(f"  WARNING: no tested surrogate for planner {a.planner!r}; candidates from the v3.3 rule: c1 = {c1}, c2 = {c2}")
    sizes = localcheck.check_set(c1, c2)
    print(f"  local check sizes: {sizes}")
    if a.no_sim:
        print(f"RESULT (rule alone, no simulation): K = {c1}"); return
    jobs = [(a.layout, a.M, a.Emax, K, a.seed, "exclude", "launch", 0, 0.0, "prior", 0.0, a.planner, a.L, TH, 1200)
            for K in sizes]
    t0 = time.time()
    with Pool(min(a.procs, len(jobs))) as pool:
        rows = pool.map(one, jobs)
    J = {int(row["K"]): float(row["J"]) for row in rows}
    best = min(J, key=J.get)
    for K in sorted(J):
        never = next(int(row["n_never"]) for row in rows if int(row["K"]) == K) if "n_never" in rows[0] else None
        print(f"    K = {K:3d}: J = {J[K]:.4e}" + ("" if never is None else f", sensors never visited {never}")
              + ("   <- best" if K == best else ""))
    print(f"RESULT: K = {best} (local check, {len(J)} simulated sizes, {time.time() - t0:.0f} s); rule alone: K = {c1}")


if __name__ == "__main__":
    main()
