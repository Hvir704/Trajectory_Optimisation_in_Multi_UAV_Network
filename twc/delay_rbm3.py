"""Backhaul delay model, development version 3 (seen data only). delay_rbm2.relay_term_rbm2 (rate "split", dwell,
tour) plus two optional changes, each motivated by a mechanism of the simulator (delivery.relay):
  ncond - the rate a territory sees while it transmits is shared with the OTHER territories that transmit at that
          moment: n_k = 1 + sum_{j != k} min(1, rho_j) (time-average count seen by a transmitter), not the overall
          time average n = sum_j min(1, rho_j), which counts the territory's own idle time against itself.
  cv2   - the RBM variance rate a * b assumes equal chunks; with chunk sizes of squared coefficient of variation cv2
          the variance rate is a * b * (1 + cv2) (compound Poisson).
ncond=False, cv2=0 reproduces relay_term_rbm2(..., "split", True, True)."""
import math
import numpy as np
import delivery as dv
import theory_v35 as v35
from delay_rbm import mean_rbm


def _delay(a, c_drain, c_chunk, b, var_b, T, ns=48):
    s = (np.arange(ns) + 0.5) * T / ns
    q = mean_rbm(a - c_drain, a * var_b, s)
    return float(np.mean(np.minimum(q / c_drain + b / c_chunk, T - s)))


def relay_term_rbm3(p, F, K, C1, J_served, Wb, gb, env="fs", ncond=False, cv2=0.0):
    U = (1 - p.rho) * p.Emax; lam = p.lam_bits; w = F.wi_base; M = len(w)
    H = M * lam / C1
    Pbar = p.Pf + (p.Ph - p.Pf) * min(H / K, 0.95)
    Ts = U / (K * Pbar)
    bbar = max(min(lam * 2 * J_served / max(w.sum(), 1e-9), p.B_bits), 1.0)
    s1 = 10 * math.log10(gb / Wb)
    terr = []
    for o in v35.partition(F.pos, p.home, K, "kmeans"):
        if not len(o): continue
        d = np.linalg.norm(F.pos[o] - p.home, axis=1)
        rc = float(np.linalg.norm(F.pos[o].mean(axis=0) - p.home))
        fc = min(2 * rc / p.v / Ts, 0.9)
        P = F.pos[o]; D = float(np.linalg.norm(P[1:] - P[:-1], axis=1).sum()) if len(o) > 1 else 0.0
        Hk = min(lam * len(o) / C1, 0.95); r_ends = 0.5 * (d[0] + d[-1])
        Tk = min(Ts, (2 * r_ends + D) / p.v / (1 - Hk))
        terr.append((lam * len(o), float(w[o].sum()), d, rc, fc, Tk))
    u = (np.arange(16) + 0.5) / 16

    def rate(t, n):
        _, _, d, rc, fc, _ = t
        r_s = (Wb / n) * np.log2(1 + n * dv.snr_b(d, s1, env))
        r_c = (Wb / n) * np.log2(1 + n * dv.snr_b(u * rc, s1, env))
        return fc * float(np.mean(r_c)) + (1 - fc) * float(np.mean(r_s)), 1.0 / np.mean(1.0 / r_s)

    n = 1.0
    for _ in range(60):
        cc = [rate(t, n) for t in terr]; nn = max(1.0, float(sum(min(1.0, t[0] / ci[0]) for t, ci in zip(terr, cc))))
        if abs(nn - n) < 1e-3: break
        n = 0.5 * (n + nn)
    if ncond:                                    # per-territory count seen while transmitting, iterated to a fixed point
        nk = [n] * len(terr)
        for _ in range(60):
            cc = [rate(t, x) for t, x in zip(terr, nk)]
            rho = [min(1.0, t[0] / ci[0]) for t, ci in zip(terr, cc)]
            new = [1.0 + sum(rho) - r for r in rho]
            if max(abs(a - b) for a, b in zip(new, nk)) < 1e-3: break
            nk = [0.5 * (a + b) for a, b in zip(new, nk)]
        cc = [rate(t, x) for t, x in zip(terr, nk)]
    else:
        cc = [rate(t, n) for t in terr]
    up = bbar / C1
    return sum(t[1] * (_delay(t[0], ci[0], ci[1], bbar, bbar * (1 + cv2), t[5]) + up) for t, ci in zip(terr, cc))
