"""Channel-aware v3.5 territorial surrogate for C4 (planner "cyc") -- TWC feasibility, exploratory.

theory_v35.territorial_curve with the link rate made K-dependent. theory_v35.py (twc/, byte-identical to the copy
supplied on 28 Nov) is imported read-only; its _territory_age and partition are reused unchanged, called with a copy
of the parameters whose R is the per-upload rate of the link model at fleet size K:
  fixed    : R = C1 (the paper's model at rate C1)
  shared   : R = Lambda / H(K), H(K) the finite-source processor-sharing hover load of the whole fleet
             (run_link.h_pf, nominal load Lambda = M lam); a territory's hover share is then
             H_k = Lambda_k / R = H(K) Lambda_k / Lambda (the fleet's contention spread over territories by load)
  reserved : R = r(K) = (W/K) log2(1 + K SNR0)
The same R enters the full-buffer reach (Ph B / R) and the hover share, exactly where theory_v35 uses p.R.

Usage: python twc/surrogate_c4_link.py OUT.csv CELL[...] --seeds 1-2 --C1 1e6   (CELL = layout:M:Emax)
       writes one row per (cell, seed, link) with the surrogate optimum, its stranded count and the full curve."""
import argparse, copy, csv, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import theory_v35 as v35
from theory_v3 import field
from run_link import h_pf, r_n

SNR0_DB = 20.0


def rate_fn(link, C1, Lam, snr0):
    W = C1 / math.log2(1 + snr0)
    if link == "fixed": return lambda K: C1
    if link == "reserved": return lambda K: r_n(W, K, snr0)
    def shared(K):
        H = h_pf(W, Lam, K, snr0)
        return Lam / H if np.isfinite(H) else None          # saturated band: no feasible K
    return shared


def c4_curve(p, F, Rfun, planner="cyc", Kmax=v35.KMAX_TERR, key=None):
    """theory_v35.territorial_curve with p.R replaced by Rfun(K) at each K."""
    kinds, alloc = v35.TERRITORIAL[planner]
    U = (1 - p.rho) * p.Emax; pos = F.pos
    r = np.linalg.norm(pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits)
    Tb = p.T_burnin; T = p.T_horizon - Tb
    out = {}
    for K in range(1, Kmax + 1):
        RK = Rfun(K)
        if RK is None: continue
        q = copy.copy(p); q.R = RK
        Es = U / K
        keep = r <= q.v * (Es - q.Ph * q.B_bits / q.R) / (2 * q.Pf)
        if keep.sum() < 1: break
        j = int((~keep).sum()); stranded = (Tb + T / 2) * w[~keep].sum()
        best = None
        for kind in kinds:
            served = 0.0
            for order in v35.partition(pos, q.home, K, kind, key):
                o = np.array([i for i in order if keep[i]], int)
                if len(o) == 0: continue
                a = v35._territory_age(q, pos, r, w, lam, o, Es, alloc)
                if a is None: served = None; break
                served += a
            if served is not None and (best is None or served < best): best = served
        if best is not None: out[K] = (best + stranded, j)
    return out


def seeds(s):
    if "-" in s: a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("cells", nargs="+"); ap.add_argument("--seeds", required=True)
    ap.add_argument("--C1", type=float, required=True); ap.add_argument("--snr0-db", type=float, default=SNR0_DB)
    ap.add_argument("--L", type=float, default=12600.0)
    a = ap.parse_args(); snr0 = 10 ** (a.snr0_db / 10)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh:
        wr = csv.writer(fh)
        if new: wr.writerow(["layout", "M", "Emax", "seed", "C1", "link", "K_hat", "j_hat", "curve"])
        for c in a.cells:
            lay, M, E = c.split(":"); M = int(M); E = float(E)
            for s in seeds(a.seeds):
                p, F = field(lay, M, E, a.L, s)
                for link in ("fixed", "shared", "reserved"):
                    cu = c4_curve(p, F, rate_fn(link, a.C1, M * p.lam_bits, snr0), key=(lay, M, E, a.L, s))
                    if cu:
                        K = min(cu, key=lambda q: cu[q][0]); j = cu[K][1]
                    else:
                        K = j = None
                    wr.writerow([lay, M, E, s, a.C1, link, K, j, json.dumps({k: round(v[0], 1) for k, v in cu.items()})])
                    print(f"{lay} M{M} E{E:.1e} s{s} C1 {a.C1:.2g} {link:8s}: K_hat {K} (stranded {j})", flush=True)
