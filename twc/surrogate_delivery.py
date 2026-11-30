"""Probe 7c: ex-ante surrogate for age at the ground station under a band split beta (access share of Wt).
J_hat(K, beta) = J_collect(K; C1(beta)) [overflow-aware C4 surrogate, fixed link at C1]
               + sum_k W_k min(T_s/2, D_k)                        [relay_theory, chunked fluid model]
with k-means territories (theory_v35.partition): a_k = lam * n_k, W_k, r_k = mean depot distance;
c_k = (W_b/n) log2(1 + n SNR_b(r_k)), SNR_b(r) = gb/W_b at 1 km scaled by free-space distance (delivery.snr_b);
T_s = U / (K P_bar), P_bar = Pf + (Ph - Pf) H/K, H = collected / C1; chunk b = lam * 2 J_served / W (mean visit
interval ~ 2 x mean age). Exploratory. Usage: python twc/surrogate_delivery.py OUT.csv CELL[...] --seeds 1-2 --Wt 2e5
   [--gb 1e7,1e8] [--betas 0.1,0.2,0.35,0.5,0.7,0.9]"""
import argparse, csv, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import theory_v35 as v35
from theory_v3 import field
from surrogate_c4_ovf import c4_curve_ovf, seeds
import delivery as dv

GA = 1e9
VARIANT = os.environ.get("SD_VARIANT", "neff")


def relay_term(p, F, K, C1, coll_frac, J_served, Wb, gb, env="fs"):
    U = (1 - p.rho) * p.Emax; lam = p.lam_bits; w = F.wi_base; M = len(w)
    H = coll_frac * M * lam / C1
    Pbar = p.Pf + (p.Ph - p.Pf) * min(H / K, 0.95)
    Ts = U / (K * Pbar)
    bbar = min(lam * 2 * J_served / max(w.sum(), 1e-9), p.B_bits)
    s1 = 10 * math.log10(gb / Wb)
    parts = v35.partition(F.pos, p.home, K, "kmeans")
    terr = []
    for o in parts:
        if not len(o): continue
        d = np.linalg.norm(F.pos[o] - p.home, axis=1)
        terr.append((lam * len(o) * coll_frac, float(w[o].sum()), d))
    def rates(n):        # harmonic mean over the territory's sensor positions of the per-UAV share
        return [1.0 / np.mean(1.0 / ((Wb / n) * np.log2(1 + n * dv.snr_b(d, s1, env)))) for _, _, d in terr]
    n = 1.0
    if VARIANT == "neff":
        for _ in range(60):                     # n_eff = expected number of UAVs transmitting at once
            c = rates(n); u = [min(1.0, a / ci) for (a, _, _), ci in zip(terr, c)]
            nn = max(1.0, float(sum(u)))
            if abs(nn - n) < 1e-3: break
            n = 0.5 * (n + nn)
    else:
        n = len(terr)
        for _ in range(20):
            c = rates(n); nn = max(1, sum(1 for (a, _, _), ci in zip(terr, c) if a / ci > 1))
            if nn == n: break
            n = nn
    c = rates(n)
    rho = [a / ci for (a, _, _), ci in zip(terr, c)]
    terr = [(a, Wk, None) for a, Wk, _ in terr]
    tot = 0.0
    for (a, Wk, r), x in zip(terr, rho):
        c = a / x
        D = (Ts / 2 * (1 - 1 / x) + bbar / c) if x >= 1 else (bbar / c + x * bbar / (2 * c * (1 - x)))
        tot += Wk * min(Ts / 2, D)
    return tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("cells", nargs="+")
    ap.add_argument("--seeds", required=True); ap.add_argument("--Wt", type=float, required=True)
    ap.add_argument("--gb", default="1e7,1e8"); ap.add_argument("--betas", default="0.1,0.2,0.35,0.5,0.7,0.9")
    a = ap.parse_args()
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh:
        wr = csv.writer(fh)
        if new: wr.writerow(["layout", "M", "Emax", "seed", "Wt", "gb", "beta", "C1", "K", "J_collect_hat", "J_hat"])
        for c in a.cells:
            lay, M, E = c.split(":"); M = int(M); E = float(E)
            for s in seeds(a.seeds):
                p, F = field(lay, M, E, 12600.0, s); key = (lay, M, E, 12600.0, s)
                for beta in map(float, a.betas.split(",")):
                    Wa = beta * a.Wt; Wb = (1 - beta) * a.Wt; C1 = Wa * math.log2(1 + GA / Wa)
                    cu = c4_curve_ovf(p, F, "fixed", C1, 100.0, key=key)
                    for K, (J, strand, cf) in sorted(cu.items()):
                        Tb = p.T_burnin; T = p.T_horizon - Tb
                        Js = J - (Tb + T / 2) * 0.0 if strand == 0 else J / (1 + strand)   # rough served part
                        for gb in map(float, a.gb.split(",")):
                            jr = relay_term(p, F, K, C1, cf, Js, Wb, gb)
                            wr.writerow([lay, M, E, s, a.Wt, gb, beta, round(C1, 1), K, round(J, 1), round(J + jr, 1)])
                    fh.flush()
                print(lay, M, s, "done", flush=True)
