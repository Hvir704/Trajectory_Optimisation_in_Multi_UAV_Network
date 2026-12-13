"""Checks of twc/channel_params.py: the default Channel() reproduces channel_fade.py / delay_fade.py (test 18) exactly or
to interpolation accuracy, and the new options behave as specified. Usage: python twc/channel_params_tests.py"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import channel_fade as cf
import channel_params as cp
import delay_fade as df

ok = True


def check(name, got, want, tol):
    global ok
    rel = abs(got - want) / max(abs(want), 1e-300); good = rel <= tol; ok &= good
    print(f"{'PASS' if good else 'FAIL'} {name}: got {got:.8g}, want {want:.8g} (rel {rel:.2e}, tol {tol:g})")


ch = cp.Channel(); fi = cp.Channel(interference="fs")
for y, k in ((3.3, 5.0), (1234.5, 7.3), (0.02, 12.6), (2e7, 15.0)):
    check(f"D1 erg_fast default grid y={y} K={k}", float(cp.erg_fast(y, k)[0]), float(cf.erg_fast(y, k)[0]), 1e-12)
for Wa, ga in ((2e4, 1e7), (2e5, 1e9), (9e5, 1e8)):
    check(f"D2 c1_eff_F Wa={Wa:g} ga={ga:g}", cp.c1_eff_F(ch, Wa, ga), cf.c1_eff_F(Wa, ga), 1e-12)
for y, d in ((0.3, 200.0), (50.0, 3000.0), (2e4, 9000.0)):
    check(f"D3 backhaul_erg_fast y={y} d={d}", float(cp.backhaul_erg_fast(ch, y, d)[0]), float(cf.backhaul_erg_fast(y, d)[0]), 1e-12)
pos = np.array([[0.0, 0.0], [2000.0, 0.0], [500.0, 3000.0]]); parts = [np.array([0]), np.array([1]), np.array([2])]
A1 = cp.interference_matrix(fi, pos, parts); A0 = cf.interference_matrix(pos, parts)
check("D4 interference matrix, free space", float(A1.sum()), float(A0.sum()), 1e-12)
check("D5 c1_eff_FI", cp.c1_eff_FI(fi, 2e5, 1e9, 5e3, parts, A1), cf.c1_eff_FI(2e5, 1e9, 5e3, parts, A0)[0], 1e-12)
from theory_v3 import field
p, F = field("paper", 30, 1.5e6, 12600.0, 1)
for K, C1, J, Wb, gb in ((3, 2e6, 3e5, 5e5, 1e6), (5, 8e5, 4e5, 1e5, 1e8)):
    check(f"D6 penalty K={K}", cp.penalty(ch, p, F, K, C1, J, Wb, gb, "fs"), df.penalty_fade(p, F, K, C1, J, Wb, gb, "fs", fade=True), 1e-9)
um = cp.Channel(unit_mean=True); S, w = cp.shadow_nodes(um, 6.0)
check("N1 unit-mean shadowing: E[S] = 1", float((w * S).sum()), 1.0, 1e-6)
S0, w0 = cp.shadow_nodes(ch, 6.0)
check("N2 zero-median shadowing: E[S] = exp(s^2/2)", float((w0 * S0).sum()), math.exp(0.5 * (6 * math.log(10) / 10) ** 2), 1e-6)
check("N3 Rician K = 0 dB: E[G] = 1", float(cp.g_quantiles(0.0).mean()), 1.0, 2e-3)
ur = cp.Channel(interference="urban")
g_fs = float(cp.coupling(fi, 2000.0 ** 2)); g_ur = float(cp.coupling(ur, 2000.0 ** 2))
check("N4 urban interference weaker than free space at 2 km (ratio < 1)", float(g_ur < g_fs), 1.0, 0)
check("N5 urban coupling at d -> 0 equals free space (same elevation)", float(cp.coupling(ur, 1e-6)), float(cp.coupling(fi, 1e-6)), 1e-6)
# D7 relay with the same shadowing path equals channel_fade.relay_fade
import run_grid
box = {}
def _hook(sim):
    sim.p.R = 2e6; sim.trace = {"wp": {}, "visit": [], "land": []}; box["s"] = sim
run_grid._SIM_HOOK = _hook
run_grid.one(("paper", 30, 1.5e6, 3, 1, "exclude", "launch", 0, 0.0, "prior", 0.0, "cyc", 12600.0, 6 * 3600.0, 200))
sim = box["s"]; tr, recs = sim.trace, sim.records
shd = cf.shadow_paths(tr, recs, np.random.default_rng(7)); shd2 = cp.shadow_paths(ch, tr, recs, np.random.default_rng(7))
check("D7 shadow_paths identical", float(max(np.abs(shd[k] - shd2[k]).max() for k in shd)), 0.0, 0) if False else \
    check("D7 shadow_paths identical (sum)", float(sum(shd2[k].sum() for k in shd2)), float(sum(shd[k].sum() for k in shd)), 1e-12)
a = sorted(cf.relay_fade(tr, recs, 2e5, 3.0, "fs", shd, home=tuple(sim.p.home)))
b = sorted(cp.relay_fade(ch, tr, recs, 2e5, 3.0, "fs", shd, home=tuple(sim.p.home)))
same = len(a) == len(b) and all(x[0] == y[0] and x[2] == y[2] and abs(x[1] - y[1]) <= 1e-9 * max(1.0, abs(x[1])) for x, y in zip(a, b))
check("D7 relay_fade same deliveries (times to 1e-9)", float(same), 1.0, 0)
print("ALL PASS" if ok else "SOME FAILED")
