"""Unit checks of sim2 against closed forms (SIM2_SPEC.md, numerical method). Synthetic traces, no simulator 1.
T1 one slot hovering at distance d, one chunk of B bits queued at t0: delivered at t0 + B / r(d), r = W_b log2(1+S(d)).
T2 two slots hovering at the same distance, one chunk each at the same time: each delivered at t0 + B / r2,
   r2 = (W_b/2) log2(1 + 2 S(d)).
T3 fluid limit: one slot hovering, chunks of b bits every dt (load a = b/dt), service rate c = a/rho, sortie of length
   T then landing: mean delay of the bits collected in a sortie -> (T/2)(1 - 1/rho) for small b.
T4 moving slot: one chunk sent while the UAV flies radially outward at speed v; delivery time from an independent
   numerical integration (scipy quad + brentq).
T5 carry: delivered at the first landing at or after the upload end.
T6 urban channel: T1 with the Al-Hourani excess loss at 300 m and 4 km.
Usage: python unit_tests.py (needs ./sim2 built)"""
import math, os, subprocess, tempfile
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__)); SIM2 = os.path.join(HERE, "sim2")
dh = 90.0


def S(d, snr_db): return 10 ** (snr_db / 10) * (1e6 + dh * dh) / (d * d + dh * dh)


def run(lines):
    with tempfile.NamedTemporaryFile("w", suffix=".trace", delete=False) as f:
        f.write("\n".join(lines) + "\n"); path = f.name
    out = subprocess.run([SIM2, path, "--dump"], capture_output=True, text=True, check=True).stdout.split("\n")
    os.unlink(path)
    deliv = [(int(l.split()[1]), float(l.split()[2]), float(l.split()[3])) for l in out if l.startswith("DELIV")]
    modes = {l.split()[1]: float(l.split()[2]) for l in out if l.startswith("MODE")}
    return deliv, modes


def check(name, got, want, rtol):
    ok = abs(got - want) <= rtol * abs(want)
    print(f"{'PASS' if ok else 'FAIL'} {name}: got {got:.9g}, want {want:.9g} (rel {abs(got - want) / abs(want):.2e}, tol {rtol:g})")
    return ok


def main():
    ok = True; Wb = 5e5; snr = 3.0; d = 2000.0; B = 4e6; t0 = 100.0
    hdr = ["HEADER 1 1 0.0 100000.0 0.0 0.0 100.0 10.0", "W 1.0"]
    # T1
    dv, _ = run(hdr + [f"WP 0 0.0 {d} 0.0", "WP 0 100000.0 2000.0 0.0", f"VISIT 0 0 {t0} {t0} {B}", f"CFG {Wb} {snr} fs"])
    ok &= check("T1 single chunk", dv[0][1], t0 + B / (Wb * math.log2(1 + S(d, snr))), 1e-8)
    # T2
    hdr2 = ["HEADER 2 2 0.0 100000.0 0.0 0.0 100.0 10.0", "W 1.0 1.0"]
    dv, _ = run(hdr2 + [f"WP 0 0.0 {d} 0.0", f"WP 1 0.0 0.0 {d}", f"VISIT 0 0 {t0} {t0} {B}", f"VISIT 1 1 {t0} {t0} {B}",
                        f"CFG {Wb} {snr} fs"])
    want = t0 + B / (Wb / 2 * math.log2(1 + 2 * S(d, snr)))
    ok &= check("T2 two slots, slot 0", dv[0][1], want, 1e-8) & check("T2 two slots, slot 1", dv[1][1], want, 1e-8)
    # T3 fluid limit, rho = 2, 20 sorties of T = 2000 s
    c = Wb * math.log2(1 + S(d, snr)); rho = 2.0; a = rho * c; dt = 1.0; b = a * dt; T = 2000.0; ns = 20
    L = hdr + [f"WP 0 0.0 {d} 0.0", f"WP 0 {ns * T + 10} {d} 0.0"]
    for s in range(ns):
        for j in range(int(T / dt)):
            tt = s * T + (j + 0.5) * dt; L.append(f"VISIT 0 0 {tt} {tt} {b}")
        L.append(f"LAND 0 {(s + 1) * T}")
    L.append(f"CFG {Wb} {snr} fs")
    dv, _ = run(L)
    md = np.mean([td - tv for _, td, tv in dv])
    ok &= check("T3 fluid delay rho=2", md, T / 2 * (1 - 1 / rho), 2e-3)
    # T4 moving slot: flies outward from 500 m at 20 m/s
    v = 20.0; x0 = 500.0
    L = hdr + [f"WP 0 0.0 {x0} 0.0", f"WP 0 5000.0 {x0 + v * 5000} 0.0", f"VISIT 0 0 {t0} {t0} {B * 5}", f"CFG {Wb} {snr} fs"]
    dv, _ = run(L)
    r = lambda t: Wb * math.log2(1 + S(x0 + v * t, snr))
    want = brentq(lambda tau: quad(r, t0, tau, limit=200, epsabs=0, epsrel=1e-12)[0] - B * 5, t0, 5000.0, xtol=1e-10)
    ok &= check("T4 moving slot", dv[0][1], want, 1e-7)
    # T5 carry and collect ages with one visit, closed form
    L = ["HEADER 1 1 0.0 1000.0 0.0 0.0 100.0 10.0", "W 2.0", "WP 0 0.0 0.0 0.0", "VISIT 0 0 300.0 310.0 1.0",
         "LAND 0 200.0", "LAND 0 700.0", f"CFG {Wb} {snr} fs"]
    _, m = run(L)
    # collect: age t until 300, then t - 300; carry: delivered at 700
    jc = 2.0 * (300 ** 2 / 2 + (700 ** 2 / 2)) / 1000.0
    jk = 2.0 * (700 ** 2 / 2 + 300 ** 2 / 2 + (700 - 300) * 300) / 1000.0
    ok &= check("T5 collect age", m["collect"], jc, 1e-12) & check("T5 carry age", m["carry"], jk, 1e-12)
    # T6 urban channel (Al-Hourani excess relative to 1 km), single chunk as T1, at two distances
    A_, B_, eL, eN = 9.61, 0.16, 1.0, 20.0
    def ex(dd):
        th = math.degrees(math.atan2(dh, dd)); P = 1 / (1 + A_ * math.exp(-B_ * (th - A_))); return P * eL + (1 - P) * eN
    for dd in (300.0, 4000.0):
        dv, _ = run(hdr + [f"WP 0 0.0 {dd} 0.0", f"VISIT 0 0 {t0} {t0} {B}", f"CFG {Wb} {snr} urban"])
        Su = S(dd, snr) * 10 ** (-(ex(dd) - ex(1000.0)) / 10)
        ok &= check(f"T6 urban d={dd:g}", dv[0][1], t0 + B / (Wb * math.log2(1 + Su)), 1e-8)
    print("ALL PASS" if ok else "SOME FAILED")


if __name__ == "__main__":
    main()
