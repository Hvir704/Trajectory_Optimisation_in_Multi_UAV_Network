"""Overflow-aware channel-aware v3.5 territorial surrogate for C4 -- TWC feasibility, exploratory (not registered).

Why: sensor buffers hold B bits and drop the head when full (dyn_env drop-head eviction). The objective is the time
since the last visit whether or not a buffer is full (SensorField docstring), so overflow changes J only through the
UPLOAD TIME: a visit uploads min(lam_i / f_i, B) bits. theory_v35 charges every territory its full generation rate,
H_k = sum lam_i / R, and declares the territory infeasible when H_k >= 1.

Change (everything else is theory_v35.territorial_curve unchanged, imported read-only):
  hover share of territory k   H_k(C) = sum_i min(lam_i, B f_i(C)) / R
  visit rate                   f_i = 1 / C (cyclic) or (n_k / C) sqrt(w_i) / sum sqrt(w) (C4's square-root classes)
  cycle time C                 theory_v35's equations (one sortie / budget-binding) with H_k(C): solved as a fixed point
                               in C (damped, in log C). H_k(C) falls as C grows, so a long-cycle solution with
                               overflow exists whenever flight alone fits the budget; 'H_k >= 1 infeasible' is gone.
  shared band                  the band carries the data actually collected, Lambda_eff = sum_k sum_i min(lam_i, B f_i);
                               R = Lambda_eff / H_pf(Lambda_eff, K) is solved as a fleet-level fixed point
                               (if Lambda_eff reaches the band's capacity, R = r(K), every UAV sharing).
Usage: python twc/surrogate_c4_ovf.py OUT.csv CELL[...] --seeds 1-2 --C1 1e6"""
import argparse, copy, csv, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import theory_v35 as v35
from theory_v3 import field
from run_link import h_pf, r_n


def territory(q, pos, r, w, lam, o, Es, alloc, iters=300):
    """(served age, collected bit rate) of one territory with overflow-capped uploads; None if flight alone does not
    fit the budget."""
    n = len(o); P = pos[o]
    D = float(np.linalg.norm(P[1:] - P[:-1], axis=1).sum())
    loop = D + float(np.linalg.norm(P[-1] - P[0])); dk = loop / n
    r_ends = 0.5 * (r[o[0]] + r[o[-1]]); rbar = float(r[o].mean())
    sw = np.sqrt(w[o]); share = sw / sw.sum()
    def f_of(C): return (np.full(n, 1.0 / C) if alloc == "cyclic" else n * share / C)
    def H_of(C): return float(np.minimum(lam[o], q.B_bits * f_of(C)).sum() / q.R)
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
    # flight alone must fit (H -> 0 limit)
    if C_of(0.0) is None: return None
    # fixed point C = C_of(H_of(C)); g(C) = log C_of(H_of(C)) - log C is decreasing; bisection on log C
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
    f = f_of(C); collected = float(np.minimum(lam[o], q.B_bits * f).sum())
    age = (w[o].sum() * C / 2) if alloc == "cyclic" else (sw.sum() ** 2 * C / (2 * n))
    return age, collected


def c4_curve_ovf(p, F, link, C1, snr0, planner="cyc", Kmax=v35.KMAX_TERR, key=None, iters=40):
    kinds, alloc = v35.TERRITORIAL[planner]
    U = (1 - p.rho) * p.Emax; pos = F.pos
    r = np.linalg.norm(pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits)
    Tb = p.T_burnin; T = p.T_horizon - Tb; W = C1 / math.log2(1 + snr0); Lam = lam.sum()
    out = {}
    for K in range(1, Kmax + 1):
        Es = U / K
        best = None
        for kind in kinds:
            parts = v35.partition(pos, p.home, K, kind, key)
            def evaluate(R):
                q = copy.copy(p); q.R = R
                keep = r <= q.v * (Es - q.Ph * q.B_bits / q.R) / (2 * q.Pf)
                served = 0.0; coll = 0.0
                for order in parts:
                    o = np.array([i for i in order if keep[i]], int)
                    if len(o) == 0: continue
                    a = territory(q, pos, r, w, lam, o, Es, alloc)
                    if a is None: return None
                    served += a[0]; coll += a[1]
                return served, coll, keep
            if link == "fixed": res = evaluate(C1)
            elif link == "reserved": res = evaluate(r_n(W, K, snr0))
            else:
                Leff = Lam; res = None
                for _ in range(iters):
                    H = h_pf(W, Leff, K, snr0)
                    R = Leff / H if np.isfinite(H) and H > 0 else r_n(W, K, snr0)
                    res = evaluate(R)
                    if res is None: break
                    Ln = res[1]
                    if abs(Ln - Leff) < 1e-3 * Lam: break
                    Leff = 0.5 * (Leff + Ln)
            if res is None: continue
            served, coll, keep = res
            if keep.sum() < 1: continue
            J = served + (Tb + T / 2) * w[~keep].sum()
            if best is None or J < best[0]: best = (J, int((~keep).sum()), coll / Lam)
        if best is not None: out[K] = best
        elif out and K > max(out) + 6: break
    return out


def seeds(s):
    if "-" in s: a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("cells", nargs="+"); ap.add_argument("--seeds", required=True)
    ap.add_argument("--C1", type=float, required=True); ap.add_argument("--snr0-db", type=float, default=20.0)
    ap.add_argument("--L", type=float, default=12600.0)
    a = ap.parse_args(); snr0 = 10 ** (a.snr0_db / 10)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh:
        wr = csv.writer(fh)
        if new: wr.writerow(["layout", "M", "Emax", "C1", "seed", "link", "K_hat", "j_hat", "collected_frac", "curve"])
        for c in a.cells:
            lay, M, E = c.split(":"); M = int(M); E = float(E)
            for s in seeds(a.seeds):
                p, F = field(lay, M, E, a.L, s)
                for link in ("fixed", "shared", "reserved"):
                    cu = c4_curve_ovf(p, F, link, a.C1, snr0, key=(lay, M, E, a.L, s))
                    K = min(cu, key=lambda q: (cu[q][0], q)) if cu else None
                    wr.writerow([lay, M, E, a.C1, s, link, K, cu[K][1] if cu else None,
                                 round(cu[K][2], 4) if cu else None,
                                 json.dumps({k: round(v[0], 1) for k, v in cu.items()})])
                    print(f"{lay} M{M} s{s} C1 {a.C1:.2g} {link:8s}: K_hat {K} "
                          f"(stranded {cu[K][1] if cu else '-'}, collected {cu[K][2] if cu else float('nan'):.3f})", flush=True)
