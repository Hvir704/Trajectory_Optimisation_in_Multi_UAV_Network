"""Probe (seen seeds, development): is the simulated relay penalty sensitive to the backhaul time step dt of
delivery.relay (2 s in every test)? A chunk waits for the next step, and a UAV counted active in a step holds a 1/n
share for the whole step even if its queue empties early. Re-runs a few test-11 configurations (same planner, layout,
seed, fleet size, access rate) and post-processes each trace with dt in DTS. Reports the penalty J_del - J_c as % of J_c.
Usage: python twc/probe_dt.py OUT.txt"""
import math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import run_grid
import delivery as dv
DTS = [2.0, 1.0, 0.5, 0.25]
# (planner, layout, M, Emax, K, seed, ga, Wt, gb list, betas)
CASES = [("cyc", "ring", 100, 1.5e6, 3, 211, 1e8, 2e5, [1e8, 1e10], [0.3, 0.5, 0.7, 0.9]),
         ("cyc", "paper", 100, 1.5e6, 4, 212, 1e8, 2e5, [1e8], [0.3, 0.5, 0.7, 0.9]),
         ("cyc", "core", 100, 1.5e6, 6, 211, 1e8, 1e6, [1e4], [0.5, 0.9])]
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
out = open(sys.argv[1], "w")
def say(s): print(s, flush=True); out.write(s + "\n"); out.flush()
say("penalty (J_del - J_c) / J_c in %, by backhaul time step dt " + str(DTS) + "; J_del at dt=2 must match the runs CSV")
for pl, lay, M, E, K, seed, ga, Wt, gbs, betas in CASES:
    for b in betas:
        C1 = c1(Wt, b, ga); box = {}
        def hook(sim, C1=C1):
            sim.p.R = C1; sim.trace = {"wp": {}, "visit": [], "land": []}; box["sim"] = sim
        run_grid._SIM_HOOK = hook; t0 = time.time()
        run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, 12600.0, 43200.0, 1200))
        sim = box["sim"]; p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records; w = F.wi_base
        Jc = dv.age_J(dv.collect(tr), F.M, w, p.T_burnin, p.T_horizon)
        for gb in gbs:
            Wb = (1 - b) * Wt; s1 = round(10 * math.log10(gb / Wb), 3); vals = []
            for dt in DTS:
                J = dv.age_J(dv.relay(tr, recs, Wb, s1, "fs", home=tuple(p.home), dt=dt), F.M, w, p.T_burnin, p.T_horizon)
                vals.append(J)
            say(f"{pl} {lay} M{M} K{K} s{seed} ga {ga:.0e} Wt {Wt:.0e} gb {gb:.0e} beta {b}: J_c {Jc:.1f} J_del(dt=2) {vals[0]:.1f} | "
                + " ".join(f"dt {dt}: {(J / Jc - 1) * 100:.2f}%" for dt, J in zip(DTS, vals)) + f" | {time.time() - t0:.0f} s")
