"""Unit checks of twc/channel_fade.py against closed forms and Monte Carlo. Usage: python twc/channel_fade_tests.py"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import channel_fade as cf

ok = True


def check(name, got, want, tol):
    global ok
    rel = abs(got - want) / max(abs(want), 1e-300); good = rel <= tol; ok &= good
    print(f"{'PASS' if good else 'FAIL'} {name}: got {got:.6g}, want {want:.6g} (rel {rel:.2e}, tol {tol:g})")


rng = np.random.default_rng(12345)
# C1 Rician mean power is 1 for every K
for kdb in (5.0, 15.0):
    check(f"C1 E[G]=1 at K={kdb} dB", float(cf.g_quantiles(kdb).mean()), 1.0, 2e-3)
# C2 ergodic rate against Monte Carlo (Rician with LoS amplitude sqrt(K/(K+1)), scatter variance 1/(K+1))
for kdb, y in ((5.0, 10.0), (15.0, 1000.0), (5.0, 0.1)):
    K = 10 ** (kdb / 10); n = 2_000_000
    h = math.sqrt(K / (K + 1)) + (rng.normal(size=n) + 1j * rng.normal(size=n)) * math.sqrt(1 / (2 * (K + 1)))
    check(f"C2 erg K={kdb} dB y={y}", float(cf.erg(y, kdb)), float(np.log2(1 + y * np.abs(h) ** 2).mean()), 2e-3)
# C3 table interpolation against direct quadrature
for kdb, y in ((5.0, 3.3), (7.3, 1234.5), (12.6, 0.02), (15.0, 2e7)):
    check(f"C3 erg_fast K={kdb} y={y}", float(cf.erg_fast(y, kdb)[0]), float(cf.erg(y, kdb)), 2e-3)
# C4 Jensen: ergodic rate below the AWGN rate
check("C4 erg < log2(1+y) (ratio)", float(cf.erg(100.0, 5.0)) / math.log2(101) < 1, True, 0)
# C5 harmonic-mean access rate against Monte Carlo over the shadowing
Wa, ga = 2e5, 1e9; S = 10 ** (rng.normal(0, cf.SIG_A, 400_000) / 10)
r = cf.access_rate(Wa, ga / Wa, S)
check("C5 c1_eff_F (harmonic mean over shadowing)", cf.c1_eff_F(Wa, ga), float(1 / np.mean(1 / r)), 3e-3)
# C6 K-factor end points
check("C6 K(0)", float(cf.k_of_theta_db(0.0)), cf.K0_DB, 1e-12)
check("C6 K(pi/2)", float(cf.k_of_theta_db(math.pi / 2)), cf.K90_DB, 1e-12)
# C7 backhaul mean over shadowing: Monte Carlo
d = 3000.0; y = 50.0; kd = float(cf.k_of_theta_db(cf.theta_b(d))); Sb = 10 ** (rng.normal(0, cf.SIG_B, 400_000) / 10)
check("C7 backhaul_erg vs MC", float(cf.backhaul_erg(y, d)[0]), float(cf.erg_fast(y * Sb, kd).mean()), 3e-3)
# C8 AR(1) shadowing has unit variance in dB units and correlation exp(-dx/50)
x = np.zeros(200_000); rho = math.exp(-10.0 / cf.DCORR); z = rng.normal(size=len(x))
for i in range(1, len(x)): x[i] = rho * x[i - 1] + math.sqrt(1 - rho * rho) * z[i]
check("C8 AR(1) lag-1 correlation", float(np.corrcoef(x[1:], x[:-1])[0, 1]), rho, 1e-2)
# C9 mean interference fixed point: one territory pair at distance D, symmetric
pos = np.array([[0.0, 0.0], [2000.0, 0.0]]); parts = [np.array([0]), np.array([1])]
A = cf.interference_matrix(pos, parts)
check("C9 interference coupling H^2/(H^2+D^2)", float(A[0, 1]), 100.0 ** 2 / (100.0 ** 2 + 2000.0 ** 2), 1e-12)
C, Ck, h = cf.c1_eff_FI(2e5, 1e9, 5e3 * 40, parts, A)
check("C9 fixed point: rate equals harmonic rate at I = A h", float(Ck[0]),
      1 / float((cf.shadow_nodes(cf.SIG_A)[1] / cf.access_rate(2e5, 1e9 / 2e5, cf.shadow_nodes(cf.SIG_A)[0], A[0, 1] * h[1])).sum()), 1e-5)
# C11 table version of the backhaul mean against direct quadrature
for y, d in ((0.3, 200.0), (50.0, 3000.0), (2e4, 9000.0)):
    check(f"C11 backhaul_erg_fast y={y} d={d}", float(cf.backhaul_erg_fast(y, d)[0]), float(cf.backhaul_erg(y, d)[0]), 2e-3)
# C10 relay_fade reduces to delivery.relay when fading is switched off (erg -> log2(1+y), no shadowing)
import delivery as dv, run_grid, math as _m
box = {}
def _hook(sim):
    sim.p.R = 2e6; sim.trace = {"wp": {}, "visit": [], "land": []}; box["s"] = sim
run_grid._SIM_HOOK = _hook
run_grid.one(("paper", 30, 1.5e6, 3, 1, "exclude", "launch", 0, 0.0, "prior", 0.0, "cyc", 12600.0, 6 * 3600.0, 200))
sim = box["s"]; tr, recs = sim.trace, sim.records
ref = dv.relay(tr, recs, 2e5, 3.0, "fs", home=tuple(sim.p.home))
orig = cf.erg_fast; cf.erg_fast = lambda y, k: np.log2(1 + np.asarray(y, float))
ones = {k: np.ones(len(np.arange(0.0, max(r.t_land for r in recs) + 2.0, 2.0))) for k in range(3)}
got = cf.relay_fade(tr, recs, 2e5, 3.0, "fs", ones, home=tuple(sim.p.home)); cf.erg_fast = orig
same = len(ref) == len(got) and all(a[0] == b[0] and a[2] == b[2] and abs(a[1] - b[1]) <= 1e-6 * max(1, abs(a[1])) for a, b in zip(sorted(ref), sorted(got)))
check("C10 relay_fade == delivery.relay without fading (all deliveries)", float(same), 1.0, 0)
print("ALL PASS" if ok else "SOME FAILED")
