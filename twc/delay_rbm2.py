"""Backhaul delay model, development version 2 (seen data only). Same RBM delay and n_eff fixed point as delay_rbm.py;
the territory's service rate is a choice:
  harm  - harmonic mean of the rate over the territory's sensors (delay_rbm.py; right for one chunk sent from where
          it was collected, pessimistic for a saturated queue)
  arith - arithmetic mean over the territory's sensors
  path  - time average along the predicted sortie path: a commute leg from the depot to the territory centroid and back
          (fraction t_c / T_s of the sortie, distances uniform on the leg) and the tour at the sensors (the rest);
          the rate a saturated queue actually drains at
  split - drift (saturation) with the path rate, chunk transmission with the harmonic rate over sensors
"""
import math
import numpy as np
import delivery as dv
import theory_v35 as v35
from delay_rbm import mean_rbm


def delay_split(a, c_drain, c_chunk, b, T, ns=48):
    """RBM backlog with drift a - c_drain; a bit leaves after (E[Q] / c_drain + b / c_chunk), capped at landing."""
    s = (np.arange(ns) + 0.5) * T / ns
    q = mean_rbm(a - c_drain, a * b, s)
    return float(np.mean(np.minimum(q / c_drain + b / c_chunk, T - s)))


def relay_term_rbm2(p, F, K, C1, coll_frac, J_served, Wb, gb, env="fs", rate="path", dwell=False, tour=False):
    """dwell=True adds the upload time b/C1 to every delivery delay: a sample is fresh as of the UAV's arrival at the
    sensor but enters the backhaul queue only when its upload ends (delivery.relay), a term delay_rbm.py omits.
    tour=True caps each territory's sortie at the time to fly its tour once, (2 r_ends + D) / (v (1 - H_k)) (the
    territorial surrogate's one-sortie cycle, theory_v35._territory_age): a UAV that finishes its tour lands early."""
    U = (1 - p.rho) * p.Emax; lam = p.lam_bits; w = F.wi_base; M = len(w)
    H = coll_frac * M * lam / C1
    Pbar = p.Pf + (p.Ph - p.Pf) * min(H / K, 0.95)
    Ts = U / (K * Pbar)
    bbar = max(min(lam * 2 * J_served / max(w.sum(), 1e-9), p.B_bits), 1.0)
    s1 = 10 * math.log10(gb / Wb)
    terr = []
    for o in v35.partition(F.pos, p.home, K, "kmeans"):
        if not len(o): continue
        d = np.linalg.norm(F.pos[o] - p.home, axis=1)
        rc = float(np.linalg.norm(F.pos[o].mean(axis=0) - p.home))
        fc = min(2 * rc / p.v / Ts, 0.9)                           # commute share of the sortie
        P = F.pos[o]; D = float(np.linalg.norm(P[1:] - P[:-1], axis=1).sum()) if len(o) > 1 else 0.0
        Hk = min(lam * len(o) * coll_frac / C1, 0.95); r_ends = 0.5 * (d[0] + d[-1])
        Tk = min(Ts, (2 * r_ends + D) / p.v / (1 - Hk)) if tour else Ts
        terr.append((lam * len(o) * coll_frac, float(w[o].sum()), d, rc, fc, Tk))
    u = (np.arange(16) + 0.5) / 16

    def rates(n):
        out = []
        for _, _, d, rc, fc, _ in terr:
            r_s = (Wb / n) * np.log2(1 + n * dv.snr_b(d, s1, env))
            harm = 1.0 / np.mean(1.0 / r_s); ar = float(np.mean(r_s))
            r_c = (Wb / n) * np.log2(1 + n * dv.snr_b(u * rc, s1, env))
            path = fc * float(np.mean(r_c)) + (1 - fc) * ar
            out.append({"harm": (harm, harm), "arith": (ar, ar), "path": (path, path), "split": (path, harm)}[rate])
        return out
    n = 1.0
    for _ in range(60):
        cc = rates(n); nn = max(1.0, float(sum(min(1.0, t[0] / ci[0]) for t, ci in zip(terr, cc))))
        if abs(nn - n) < 1e-3: break
        n = 0.5 * (n + nn)
    cc = rates(n)
    up = bbar / C1 if dwell else 0.0
    return sum(t[1] * (delay_split(t[0], ci[0], ci[1], bbar, t[5]) + up) for t, ci in zip(terr, cc))
