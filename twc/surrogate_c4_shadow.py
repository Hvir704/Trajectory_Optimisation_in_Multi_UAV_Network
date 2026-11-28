"""Probe 5b (surrogate only, exploratory): per-sensor link heterogeneity under the overflow-aware C4 surrogate.

Why: probe 5a (probe_fading.txt) shows small-scale fading at the hover geometry is a rate-level effect. What is not a
level effect is that link quality differs between sensors (shadowing, or a sensor in NLoS under its UAV): a sensor
with a weak link takes longer to drain, which costs hover time and reach for that sensor only.

Model (everything else as surrogate_c4_ovf, which is imported read-only and not changed):
  per-sensor SNR gain g_i (static, drawn once per instance from its own RNG stream, seed + 7770000)
  rate factor rho_i = log2(1 + SNR0 g_i) / log2(1 + SNR0); sensor i uploads at rho_i R, R = the link's rate
  (fixed C1 / reserved r(K) / shared Lambda'/H_pf(Lambda', K) with time-equivalent load Lambda' = sum collected_i/rho_i)
  reach per sensor  r_i <= v (U/K - Ph B / (rho_i R)) / (2 Pf);  hover share  sum min(lam_i, B f_i) / (rho_i R)
Scenarios: lognormal shadowing sigma 4 / 8 dB (mean 0 dB); Al-Hourani NLoS directly above the sensor with the excess
loss of the paper's environments: dense urban (P_NLoS 0.0023, +21.4 dB), highrise urban (P_NLoS 0.152, +31.7 dB).
Baselines: 'none' (g = 1) and 'matched' (homogeneous rho = harmonic mean of rho_i: same total upload time, so the
difference from 'matched' is heterogeneity alone).
Usage: python twc/surrogate_c4_shadow.py OUT.csv CELL[...] --seeds 1-5 --C1 1e6
"""
import argparse, copy, csv, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import theory_v35 as v35
from theory_v3 import field
from run_link import h_pf, r_n
from surrogate_c4_ovf import seeds

SCEN = {"none": None, "sh4": ("logn", 4.0), "sh8": ("logn", 8.0),
        "dense": ("nlos", 0.0023, 21.4), "high": ("nlos", 0.152, 31.7)}


def gains(scen, M, seed):
    s = SCEN[scen]
    if s is None: return np.ones(M)
    rng = np.random.default_rng(seed + 7770000)
    if s[0] == "logn": return 10 ** (rng.normal(0.0, s[1], M) / 10)
    return np.where(rng.random(M) < s[1], 10 ** (-s[2] / 10), 1.0)


def territory_h(q, pos, r, w, lam, o, Es, alloc, rho):
    """territory() of surrogate_c4_ovf with per-sensor upload rate rho_i q.R."""
    n = len(o); P = pos[o]
    D = float(np.linalg.norm(P[1:] - P[:-1], axis=1).sum())
    loop = D + float(np.linalg.norm(P[-1] - P[0])); dk = loop / n
    r_ends = 0.5 * (r[o[0]] + r[o[-1]]); rbar = float(r[o].mean())
    sw = np.sqrt(w[o]); share = sw / sw.sum()
    def f_of(C): return (np.full(n, 1.0 / C) if alloc == "cyclic" else n * share / C)
    def H_of(C): return float((np.minimum(lam[o], q.B_bits * f_of(C)) / rho[o]).sum() / q.R)
    def C_of(H):
        if H >= 0.999: return None
        Ps = q.Pf + (q.Ph - q.Pf) * H
        C1 = (2 * r_ends + D) / q.v / (1 - H)
        if q.Pf * C1 * (1 - H) + q.Ph * H * C1 <= Es: return C1
        phi = 1 - (2 * rbar / q.v) * Ps / Es
        if phi - H <= 0: return None
        m = 2.0; C = None
        for _ in range(200):
            C = max(loop - m * dk, 1e-9) / (q.v * (phi - H))
            m_new = max(C * Ps / Es, 1.0)
            if abs(m_new - m) < 1e-9: break
            m = 0.5 * (m + m_new)
        return C
    if C_of(0.0) is None: return None
    lo = math.log(C_of(0.0)); hi = lo + 1.0
    def g(lc):
        Cn = C_of(H_of(math.exp(lc)))
        return (10.0 if Cn is None else math.log(Cn) - lc)
    k = 0
    while g(hi) > 0 and k < 60: hi += 1.0; k += 1
    if g(hi) > 0: return None
    if g(lo) <= 0: C = math.exp(lo)
    else:
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if g(mid) > 0: lo = mid
            else: hi = mid
        C = math.exp(hi)
    f = f_of(C); col = np.minimum(lam[o], q.B_bits * f)
    age = (w[o].sum() * C / 2) if alloc == "cyclic" else (sw.sum() ** 2 * C / (2 * n))
    return age, float(col.sum()), float((col / rho[o]).sum())


def curve(p, F, link, C1, snr0, rho, planner="cyc", Kmax=v35.KMAX_TERR, key=None, iters=40):
    kinds, alloc = v35.TERRITORIAL[planner]
    U = (1 - p.rho) * p.Emax; pos = F.pos
    r = np.linalg.norm(pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits)
    Tb = p.T_burnin; T = p.T_horizon - Tb; W = C1 / math.log2(1 + snr0); Lam = lam.sum()
    out = {}
    for K in range(1, Kmax + 1):
        Es = U / K; best = None
        for kind in kinds:
            parts = v35.partition(pos, p.home, K, kind, key)
            def evaluate(R):
                q = copy.copy(p); q.R = R
                keep = r <= q.v * (Es - q.Ph * q.B_bits / (rho * q.R)) / (2 * q.Pf)
                served = coll = colt = 0.0
                for order in parts:
                    o = np.array([i for i in order if keep[i]], int)
                    if len(o) == 0: continue
                    a = territory_h(q, pos, r, w, lam, o, Es, alloc, rho)
                    if a is None: return None
                    served += a[0]; coll += a[1]; colt += a[2]
                return served, coll, colt, keep
            if link == "fixed": res = evaluate(C1)
            elif link == "reserved": res = evaluate(r_n(W, K, snr0))
            else:
                Lt = float((lam / rho).sum()); res = None     # time-equivalent load (bits at the reference rate)
                for _ in range(iters):
                    H = h_pf(W, Lt, K, snr0)
                    R = Lt / H if np.isfinite(H) and H > 0 else r_n(W, K, snr0)
                    res = evaluate(R)
                    if res is None: break
                    Ln = res[2]
                    if abs(Ln - Lt) < 1e-3 * Lam: break
                    Lt = 0.5 * (Lt + Ln)
            if res is None: continue
            served, coll, colt, keep = res
            if keep.sum() < 1: continue
            J = served + (Tb + T / 2) * w[~keep].sum()
            if best is None or J < best[0]: best = (J, int((~keep).sum()), coll / Lam)
        if best is not None: out[K] = best
        elif out and K > max(out) + 6: break
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("cells", nargs="+"); ap.add_argument("--seeds", required=True)
    ap.add_argument("--C1", type=float, required=True); ap.add_argument("--snr0-db", type=float, default=20.0)
    ap.add_argument("--L", type=float, default=12600.0)
    ap.add_argument("--scen", default="none,sh4,sh8,dense,high")
    a = ap.parse_args(); snr0 = 10 ** (a.snr0_db / 10)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh:
        wr = csv.writer(fh)
        if new: wr.writerow(["layout", "M", "Emax", "C1", "seed", "scen", "variant", "rho_hm", "rho_min", "link",
                             "K_hat", "j_hat", "collected_frac", "J_hat", "curve"])
        for c in a.cells:
            lay, M, E = c.split(":"); M = int(M); E = float(E)
            for s in seeds(a.seeds):
                p, F = field(lay, M, E, a.L, s)
                for scen in a.scen.split(","):
                    g = gains(scen, M, s)
                    rho = np.log2(1 + snr0 * g) / math.log2(1 + snr0)
                    hm = float(1 / np.mean(1 / rho))
                    variants = [("het", rho)] + ([("matched", np.full(M, hm))] if scen != "none" else [])
                    for var, rr in variants:
                        for link in ("fixed", "shared", "reserved"):
                            cu = curve(p, F, link, a.C1, snr0, rr, key=(lay, M, E, a.L, s))
                            K = min(cu, key=lambda q: (cu[q][0], q)) if cu else None
                            wr.writerow([lay, M, E, a.C1, s, scen, var, round(hm, 4), round(float(rho.min()), 4), link,
                                         K, cu[K][1] if cu else None, round(cu[K][2], 4) if cu else None,
                                         round(cu[K][0], 1) if cu else None,
                                         json.dumps({k: round(v[0], 1) for k, v in cu.items()})])
                            fh.flush()
                            print(f"{lay} M{M} s{s} {scen:5s} {var:7s} {link:8s}: K_hat {K} "
                                  f"(stranded {cu[K][1] if cu else '-'})", flush=True)
