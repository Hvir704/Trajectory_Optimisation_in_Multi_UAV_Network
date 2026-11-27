"""Surrogate optima for the validation cells, with the exact finite-source processor-sharing hover load H(K) (instead
of probe 4's binomial approximation). Prints the per-K curve (value, stranded, H) for diagnosis.
Usage: python surrogate_cells.py REPO_DIR"""
import sys, math, copy, os
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, os.path.join(sys.argv[1], "twc"))
from theory_v3 import field, tour_len
from exante_rc import exante
from run_link import h_pf, r_n

SNR0 = 100.0; KMAX = 60
CELLS = [("paper", 200, 3e6, 1e6), ("ring", 200, 3e6, 1e6), ("paper", 100, 1.5e6, 5e5), ("core", 100, 1.5e6, 5e5),
         ("core", 200, 3e6, 1e6)]
KREF = {}   # K_ref from grid_final is only used for r_c; use the paper's kref via the grid file if available


def served_backlog(p, F, r, w, lam, K, RK, U, tc, Hfun, tours, iters=30):
    """Backlog-aware served set: sensor i is served if one sortie can fly to it and back and upload its expected
    backlog b_i = min(B, lam_i / f_i), f_i the square-root allocation of the visit rate Gamma(K) over the served set.
    Fixed point in the served set, started from 'everything served'."""
    keep = np.ones(len(r), dtype=bool)
    for _ in range(iters):
        j = int((~keep).sum())
        if keep.sum() < 2: return keep
        if j not in tours: tours[j] = tour_len(F.pos[keep], p.home) / keep.sum()
        H = Hfun(K, keep)
        Phi = K * (1 - tc * (K * p.Pf + (p.Ph - p.Pf) * H) / U)
        G = p.v * (Phi - H) / tours[j]
        if G <= 0: b = np.full(len(r), p.B_bits)
        else:
            pi = r / r[keep].mean(); s = np.sqrt(w / pi); f = G * s / s[keep].sum()
            b = np.minimum(p.B_bits, lam / f)
        new = 2 * p.Pf * r / p.v + p.Ph * b / RK <= U / K
        if (new == keep).all(): break
        keep = new
    return keep


def curve(p, F, r, w, lam, rc, Rfun, Hfun, backlog=False, rc_of_K=None):
    U = (1 - p.rho) * p.Emax; tc = 2 * rc / p.v; Tb = p.T_burnin; T = p.T_horizon - Tb; tours = {}; out = {}
    for K in range(1, KMAX + 1):
        RK = Rfun(K)
        if RK is None or not np.isfinite(RK): continue
        if rc_of_K is not None: tc = 2 * rc_of_K(K, RK) / p.v
        if backlog:
            keep = served_backlog(p, F, r, w, lam, K, RK, U, tc, Hfun, tours)
        else:
            reach = p.v * (U / K - p.Ph * p.B_bits / RK) / (2 * p.Pf)
            keep = r <= reach
        if keep.sum() < 2: break
        j = int((~keep).sum())
        if j not in tours: tours[j] = tour_len(F.pos[keep], p.home) / keep.sum()
        H = Hfun(K, keep)
        Phi = K * (1 - tc * (K * p.Pf + (p.Ph - p.Pf) * H) / U)
        if Phi <= H: continue
        if j > 0 and np.any(r[~keep] <= p.v * U / (2 * p.Pf * K)): continue
        G = p.v * (Phi - H) / tours[j]; pi = r[keep] / r[keep].mean()
        val = np.sqrt(w[keep] * pi).sum() * np.sqrt(w[keep] / pi).sum() / (2 * G) + (Tb + T / 2) * w[~keep].sum()
        out[K] = (val, j, H)
    return out


if __name__ == "__main__":
    import csv, collections
    from kref import kref
    D = collections.defaultdict(dict)
    for row in csv.DictReader(open(os.path.join(sys.argv[1], "results_v2/report/assembled/grid_final.csv"))):
        if row["coord"] == "exclude" and row["replan"] == "launch" and float(row["Th"]) == 43200 and row.get("planner", "sa") == "sa":
            D[(row["layout"], int(float(row["M"])), float(row["Emax"]), float(row["L"]), int(row["seed"]))][int(float(row["K"]))] = row
    for lay, M, E, C1 in CELLS:
        W = C1 / math.log2(1 + SNR0)
        for s in (1, 2):
            p, F = field(lay, M, E, 12600.0, s); r = np.linalg.norm(F.pos - p.home, axis=1)
            w = F.wi_base; lam = np.full(M, p.lam_bits); K0 = kref(D[(lay, M, E, 12600.0, s)])
            res = {}
            for model in ("ideal", "shared", "reserved"):
                if model == "ideal":
                    Rf = lambda K: C1; Hf = lambda K, keep: lam[keep].sum() / C1
                elif model == "shared":
                    # per-upload rate from the full-field load; the served set's hover load from its own load
                    Rf = lambda K: (M * p.lam_bits) / h_pf(W, M * p.lam_bits, K, SNR0)
                    Hf = lambda K, keep: h_pf(W, lam[keep].sum(), K, SNR0)
                else:
                    Rf = lambda K: r_n(W, K, SNR0); Hf = lambda K, keep: lam[keep].sum() / r_n(W, K, SNR0)
                q = copy.copy(p); q.R = Rf(K0) if np.isfinite(Rf(K0)) else C1
                rc, _, _ = exante(q, r, lam, F.pos, K0)
                res[model] = curve(p, F, r, w, lam, rc, Rf, Hf)
                res[model + "_bl"] = curve(p, F, r, w, lam, rc, Rf, Hf, backlog=True)
                def rcK(K, RK, q=q):
                    q2 = copy.copy(q); q2.R = RK; return exante(q2, r, lam, F.pos, K)[0]
                res[model + "_blrc"] = curve(p, F, r, w, lam, rc, Rf, Hf, backlog=True, rc_of_K=rcK)
            best = {m: (min(c, key=lambda K: c[K][0]) if c else None) for m, c in res.items()}
            print(f"{lay} M{M} E{E:.1e} C1 {C1/1e6:g} s{s}: full-buffer reach: ideal {best['ideal']} shared {best['shared']} "
                  f"reserved {best['reserved']} | backlog-aware: ideal {best['ideal_bl']} shared {best['shared_bl']} "
                  f"reserved {best['reserved_bl']} | + r_c(K): ideal {best['ideal_blrc']} shared {best['shared_blrc']} reserved {best['reserved_blrc']}", flush=True)
            if lay == "core" and M == 100:
                for m in ("shared_bl", "shared_blrc"):
                    c = res[m]
                    print(f"     {m:7s} " + " ".join(f"K{K}:{c[K][0]/1e3:.0f}k j{c[K][1]} H{c[K][2]:.2f}" for K in sorted(c) if K <= 14))
