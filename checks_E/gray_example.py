# Written by independent check E3 (2 Dec 2026), committed unchanged.
"""E3 own check of the gray-set example (Sec. IV-A): clustered M=50, 3 MJ, seed 3, K=11, annealer, 12 h.
Records, for every sensor beyond the full-buffer radius, the visits after burn-in and the buffer fill at each visit.
usage: python gray_example.py REPO
"""
import sys, os
REPO = sys.argv[1]; sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from dyn_env import DynParams, DynSim, SensorField
from sa_sortie import build_sa_planner

M, E, K, seed = 50, 3e6, 11, 3
p = DynParams(M=M, K=K, Emax=E, layout="paper", coord_mode="exclude", L=12600.0, replan_mode="launch",
              replan_planner="same", divert_mode=False, replan_iters=60, T_horizon=12 * 3600.0, T_burnin=3 * 3600.0)
U = (1 - p.rho) * p.Emax
log = {}
orig = SensorField.visit
def visit(self, t, i):
    if t >= p.T_burnin: log.setdefault(i, []).append(self.backlog[i] / p.B_bits)
    return orig(self, t, i)
SensorField.visit = visit
sim = DynSim(p, build_sa_planner(iters=1200, seed_base=seed), seed=seed); m = sim.run()
r = np.linalg.norm(sim.field.pos - p.home, axis=1)
rreach = p.v * (U / K - p.Ph * p.B_bits / p.R) / (2 * p.Pf)
Kr = p.v * U / (2 * p.Pf * r.max() + p.v * p.Ph * p.B_bits / p.R); Kf = p.v * U / (2 * p.Pf * r.max())
print("J", m["J_timeavg"], "never", m["n_never_visited"], "K_reach", Kr, "K_flight", Kf)
for i in np.where(r > rreach)[0]:
    v = log.get(i, [])
    print(f"sensor {i}: r {r[i]:.0f} m (r_reach {rreach:.0f}); visits after burn-in {len(v)}; max fill {max(v) if v else float('nan'):.3f}")
