"""Effective-rate model for the fading worlds of channel_fade.py (new file; registered code unchanged).
penalty_fade: delay_rbm3.relay_term_rbm3 with ncond=True, cv2=0 (= split_rule_v5.penalty) in which every backhaul
rate (W_b/n) log2(1 + n SNR_b(d)) is replaced by its mean over Rician fading and log-normal shadowing,
(W_b/n) E[log2(1 + n SNR_b(d) S G)] (channel_fade.backhaul_erg_fast), and the access rate by the effective rate C1_eff.
c1_model: access rate the model uses in each world (N nominal, F harmonic mean over shadowing, FI with mean
interference at the territories of the K-means partition)."""
import math
import numpy as np
import delivery as dv
import theory_v35 as v35
from delay_rbm import mean_rbm
import channel_fade as cf


def _delay(a, c_drain, c_chunk, b, var_b, T, ns=48):
    s = (np.arange(ns) + 0.5) * T / ns
    q = mean_rbm(a - c_drain, a * var_b, s)
    return float(np.mean(np.minimum(q / c_drain + b / c_chunk, T - s)))


def penalty_fade(p, F, K, C1, J_served, Wb, gb, env="fs", fade=True):
    """fade=False reproduces split_rule_v5.penalty (checked in the dev probe)."""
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

    def lg(n, d):
        y = n * dv.snr_b(d, s1, env)
        return cf.backhaul_erg_fast(y, d) if fade else np.log2(1 + y)

    def rate(t, n):
        _, _, d, rc, fc, _ = t
        r_s = (Wb / n) * lg(n, d)
        r_c = (Wb / n) * lg(n, u * rc)
        return fc * float(np.mean(r_c)) + (1 - fc) * float(np.mean(r_s)), 1.0 / np.mean(1.0 / r_s)

    n = 1.0
    for _ in range(60):
        cc = [rate(t, n) for t in terr]; nn = max(1.0, float(sum(min(1.0, t[0] / ci[0]) for t, ci in zip(terr, cc))))
        if abs(nn - n) < 1e-3: break
        n = 0.5 * (n + nn)
    nk = [n] * len(terr)
    for _ in range(60):
        cc = [rate(t, x) for t, x in zip(terr, nk)]
        rho = [min(1.0, t[0] / ci[0]) for t, ci in zip(terr, cc)]
        new = [1.0 + sum(rho) - r for r in rho]
        if max(abs(a - b) for a, b in zip(new, nk)) < 1e-3: break
        nk = [0.5 * (a + b) for a, b in zip(new, nk)]
    cc = [rate(t, x) for t, x in zip(terr, nk)]
    up = bbar / C1
    return sum(t[1] * (_delay(t[0], ci[0], ci[1], bbar, bbar, t[5]) + up) for t, ci in zip(terr, cc))


_A = {}


def c1_model(world, Wa, ga, p, F, K):
    if world == "N": return Wa * math.log2(1 + ga / Wa)
    if world == "F": return cf.c1_eff_F(Wa, ga)
    key = (id(F.pos), K)
    if key not in _A:
        parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
        _A[key] = (parts, cf.interference_matrix(F.pos, parts))
    parts, A = _A[key]
    return cf.c1_eff_FI(Wa, ga, p.lam_bits, parts, A)[0]
