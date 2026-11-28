"""Probe 5a: what small-scale fading does to the shared band's rate C(n) (analytic / numerical, no simulator).

Questions
 1. Ergodic fading (upload much longer than the coherence time): is C_erg(n) = W E[log2(1 + n S |h|^2)] just a
    rescaled C(n) = W log2(1 + n S)? If the ratio C_erg(n)/C(n) is flat in n, fading is a level effect: the same as a
    smaller C1 at the same SNR, which the model already has as a parameter.
 2. Does the product-form hover load H(K) change beyond that level effect? Compare H_pf with the faded C(n) against
    H_pf with C(n) scaled by C_erg(1)/C(1) (matched single-upload rate).
 3. Quasi-static fading (one draw per visit, a hovering UAV over a static sensor): mean dwell
    E[bits / (W log2(1 + S|h|^2))] diverges for any |h|^2 density that is positive at 0 (Rayleigh and Rician
    both). Show the truncated mean as the truncation point goes to 0.
 4. LoS probability directly above the sensor (Al-Hourani et al., IEEE WCL 2014), elevation 90 deg.
Usage: python twc/probe_fading.py > twc/probe_fading.txt
"""
import math
import numpy as np
from scipy import integrate, special

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_link import h_pf  # noqa: E402


def rician_pdf(x, kf):
    """pdf of |h|^2 with E|h|^2 = 1, Rician K-factor kf (linear); kf = 0 is Rayleigh."""
    z = 2 * np.sqrt(kf * (1 + kf) * x)
    return (1 + kf) * np.exp(-kf - (1 + kf) * x + z) * special.i0e(z)   # i0(z) = i0e(z) e^z, exponents combined


def e_log(S, kf):
    f = lambda x: math.log2(1 + S * x) * rician_pdf(x, kf)
    v, _ = integrate.quad(f, 0, np.inf, limit=400)
    return v


def e_inv_trunc(S, kf, eps):
    """E[ 1/log2(1 + S x) ; x > eps ] / ... (mean of 1/rate restricted to x > eps), in units of 1/log2(1 + S)."""
    f = lambda x: rician_pdf(x, kf) / math.log2(1 + S * x)
    v1, _ = integrate.quad(f, eps, 1.0, limit=400, points=[min(eps * 10, 0.5)])
    v2, _ = integrate.quad(f, 1.0, np.inf, limit=400)
    return (v1 + v2) * math.log2(1 + S)


def p_below(kf, eps):
    v, _ = integrate.quad(lambda x: rician_pdf(x, kf), 0, eps, limit=200)
    return v


def main():
    KFS = [("Rayleigh", 0.0), ("Rician 3 dB", 10 ** 0.3), ("Rician 10 dB", 10.0), ("Rician 15 dB", 10 ** 1.5)]
    SNRS = [10, 20, 30]
    NS = [1, 2, 4, 8, 16]
    print("Q1. ergodic ratio C_erg(n)/C(n) = E[log2(1 + n S |h|^2)] / log2(1 + n S)")
    for sdb in SNRS:
        S = 10 ** (sdb / 10)
        print(f"  SNR0 {sdb} dB")
        for name, kf in KFS:
            rs = [e_log(n * S, kf) / math.log2(1 + n * S) for n in NS]
            print(f"    {name:13s} " + "  ".join(f"n={n}:{r:.3f}" for n, r in zip(NS, rs))
                  + f"   spread {max(rs) - min(rs):.3f}")

    print("\nQ2. product-form hover load H(K): faded C(n) vs matched level (C(n) x C_erg(1)/C(1)); Lambda/C1 as stated")
    for sdb in [20]:
        S = 10 ** (sdb / 10)
        for load in [0.5, 1.0]:
            for name, kf in KFS:
                W = 1.0 / math.log2(1 + S)            # C1 = 1 (normalised)
                Lam = load
                rho1 = e_log(S, kf) / math.log2(1 + S)
                row = []
                for K in [2, 4, 8, 16, 32]:
                    # faded: total rate W E[log2(1 + n S |h|^2)]; implement by an effective snr per n
                    Cf = np.array([W * e_log(n * S, kf) for n in range(1, K + 1)])
                    Cm = np.array([rho1 * W * math.log2(1 + n * S) for n in range(1, K + 1)])
                    row.append((K, _h(Cf, Lam, K), _h(Cm, Lam, K)))
                print(f"  SNR0 {sdb} dB, Lambda/C1 {load}, {name:13s} " +
                      "  ".join(f"K{K}: {hf:.3f}/{hm:.3f} ({(hf / hm - 1) * 100:+.1f}%)" for K, hf, hm in row))

    print("\nQ3. quasi-static fading: mean dwell / dwell without fading, restricted to |h|^2 > eps (diverges as eps -> 0)")
    S = 100.0
    for name, kf in KFS:
        vals = [e_inv_trunc(S, kf, eps) for eps in [1e-2, 1e-4, 1e-6, 1e-8]]
        print(f"  SNR0 20 dB {name:13s} " + "  ".join(f"eps {e:.0e}: {v:.2f} (P below {p_below(kf, e):.1e})"
                                                     for e, v in zip([1e-2, 1e-4, 1e-6, 1e-8], vals)))

    print("\nQ4. Al-Hourani P_LoS at elevation 90 deg (UAV directly above the sensor)")
    for env, a, b in [("suburban", 4.88, 0.43), ("urban", 9.61, 0.16), ("dense urban", 12.08, 0.11),
                      ("highrise urban", 27.23, 0.08)]:
        th = 90.0
        print(f"  {env:15s} P_LoS = {1 / (1 + a * math.exp(-b * (th - a))):.4f}")


def _h(C, Lam, K):
    """product-form E[n] for total service rates C[0..K-1] (n = 1..K) and throughput Lam (same algebra as h_pf)."""
    def stats(theta):
        lw = [0.0]
        for n in range(1, K + 1):
            lw.append(lw[-1] + math.log(K - n + 1) + math.log(theta) - math.log(C[n - 1]))
        lw = np.array(lw); w = np.exp(lw - lw.max()); w /= w.sum()
        thr = float(sum(w[n] * C[n - 1] for n in range(1, K + 1)))
        return thr, float((np.arange(K + 1) * w).sum())
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if stats(mid)[0] < Lam: lo = mid
        else: hi = mid
    return stats(math.sqrt(lo * hi))[1]


if __name__ == "__main__":
    # sanity: _h reproduces run_link.h_pf without fading
    S = 100.0; W = 1.0 / math.log2(1 + S)
    for K in [2, 8]:
        C = np.array([W * math.log2(1 + n * S) for n in range(1, K + 1)])
        a, b = _h(C, 1.0, K), h_pf(W, 1.0, K, S)
        assert abs(a / b - 1) < 1e-4, (K, a, b)
    main()
