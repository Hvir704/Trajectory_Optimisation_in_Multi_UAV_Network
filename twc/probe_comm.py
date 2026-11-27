"""Probe 4: in a communication-heavy regime (hover load H of 1-8 UAV-equivalents), does the access scheme move the
fleet-size optimum, and is the on-demand case predicted by K-independent closed forms?
(TWC feasibility, Nov 2026; exploratory, not registered. Same 272 retrospective instances as probes 1-3.)

Productive capacity: the paper's Corollary cor:pbar (P_bar solved from the conservation law, not held at K_ref),
  Phi_H(K) = K (1 - t_c (K Pf + (Ph - Pf) H_K) / U),   G = v (Phi_H - H_K) / d_S,
with H_K the served set's hover load at fleet size K under the access model. Reach, gray bracket, stranding term,
admissibility, tour hop and the square-root profile are as in the paper's surrogate. t_c = 2 r_c / v with r_c from
exante_rc.exante at K_ref (rate R_eff(K_ref), nominal load).

Link: one upload alone gets C1 = W log2(1 + SNR0) (SNR0 = 20 dB overhead); C1 in {2, 1, 0.5, 0.25} Mb/s sets W.
n uploads sharing W equally get r(n) = (W/n) log2(1 + n SNR0) each (noise bandwidth shrinks with the share).
Access models:
  ideal     : every upload at C1, no contention (the TVT assumption with R = C1)
  ondemand  : only concurrent uploads share W; other uploaders N ~ Binomial(K-1, H/K); per-bit time E[1/r(N+1)];
              H = Lambda E[1/r(N+1)] solved as a fixed point at each K (infeasible if H/K -> 1)
  poisson   : the K -> infinity limit of ondemand: N ~ Poisson(H); H_inf solves H = Lambda E[1/r(N+1)];
              K-independent, so it gives closed-form corrections (below)
  reserved  : static FDMA, W split among all K airborne UAVs whether uploading or not: R(K) = r(K)
              (the bandwidth model of Shen et al., IEEE IoT-J 2022, which sizes fleets with B/U per UAV)
Closed-form prediction for ondemand from ideal (K-independent H): the commute optimum moves by
  dK_H = -(Ph - Pf)(H_inf - H_ideal) / (2 Pf)   (Corollary cor:pbar)
and the reach uses the per-upload rate R_inf = Lambda / H_inf. 'pred<=1': the surrogate optimum under 'poisson' is
within one UAV of 'ondemand' (checks that treating H as K-independent loses nothing).
Usage: python probe_comm.py REPO_DIR GRID_FINAL_CSV [NPROC]"""
import sys, math, csv, collections, copy, os
import numpy as np
from multiprocessing import Pool
from scipy.stats import binom, poisson
sys.path.insert(0, sys.argv[1])
from theory_v3 import field, tour_len          # registered, imported read-only
from exante_rc import exante
from kref import kref

GRID = sys.argv[2]
SNR0 = 10 ** (20 / 10)
KMAX = 200
C1S = [2e6, 1e6, 0.5e6, 0.25e6]


def r_n(W, n):
    return (W / n) * math.log2(1 + n * SNR0)


def h_binom(W, Lam, K):
    """Hover load at fleet size K under on-demand sharing; None if infeasible."""
    n = np.arange(K); inv_r = np.array([1.0 / r_n(W, i + 1) for i in n]); H = Lam * inv_r[0]
    for _ in range(2000):
        q = H / K
        if q >= 1: return None
        Hn = Lam * float(np.sum(binom.pmf(n, K - 1, q) * inv_r))
        if abs(Hn - H) < 1e-10: return Hn
        H = 0.5 * H + 0.5 * Hn
    return H


def h_poisson(W, Lam):
    nmax = 400; n = np.arange(nmax); inv_r = np.array([1.0 / r_n(W, i + 1) for i in n]); H = Lam * inv_r[0]
    for _ in range(2000):
        Hn = Lam * float(np.sum(poisson.pmf(n, H) * inv_r))
        if abs(Hn - H) < 1e-10: return Hn
        H = 0.5 * H + 0.5 * Hn
    return H


_CACHE = {}
def rates(C1, Lam):
    """Per-upload rate R[K] (K = 0..KMAX) for each access model; the full-field load Lam sets the contention."""
    key = (C1, Lam)
    if key in _CACHE: return _CACHE[key]
    W = C1 / math.log2(1 + SNR0)
    Hinf = h_poisson(W, Lam)
    out = {"ideal": [None] + [C1] * KMAX,
           "poisson": [None] + [Lam / Hinf] * KMAX,
           "reserved": [None] + [r_n(W, K) for K in range(1, KMAX + 1)],
           "ondemand": [None]}
    for K in range(1, KMAX + 1):
        h = h_binom(W, Lam, K)
        out["ondemand"].append(None if h is None else Lam / h)
    _CACHE[key] = (out, Hinf)
    return _CACHE[key]


def optimum(p, F, r, w, lam, rc, R, tours, fixed_pbar=None):
    """Served-set surrogate over admissible K with Phi_H (Corollary cor:pbar). fixed_pbar: use the registered
    fixed-P_bar Phi instead (for comparison)."""
    U = (1 - p.rho) * p.Emax; tc = 2 * rc / p.v; Tb = p.T_burnin; T = p.T_horizon - Tb
    best = None; Kreach = 0
    for K in range(1, KMAX + 1):
        RK = R[K]
        if RK is None: continue
        reach = p.v * (U / K - p.Ph * p.B_bits / RK) / (2 * p.Pf)
        if r.max() <= reach: Kreach = K
        keep = r <= reach
        if keep.sum() < 2: break
        j = int((~keep).sum())
        if j not in tours: tours[j] = tour_len(F.pos[keep], p.home) / keep.sum()
        H = lam[keep].sum() / RK
        if fixed_pbar is None: Phi = K * (1 - tc * (K * p.Pf + (p.Ph - p.Pf) * H) / U)
        else: Phi = K * (U - K * p.Pf * tc) / (U + K * tc * (fixed_pbar - p.Pf))
        if Phi <= H: continue
        if j > 0 and np.any(r[~keep] <= p.v * U / (2 * p.Pf * K)): continue
        G = p.v * (Phi - H) / tours[j]; pi = r[keep] / r[keep].mean()
        val = np.sqrt(w[keep] * pi).sum() * np.sqrt(w[keep] / pi).sum() / (2 * G) + (Tb + T / 2) * w[~keep].sum()
        if best is None or val < best[0]: best = (val, K, j, H)
    return dict(K=best[1] if best else None, J=best[0] if best else None, j=best[2] if best else None,
                H=best[3] if best else None, Kreach=Kreach)


def instance(args):
    (lay, M, E, L, s), K0 = args
    p, F = field(lay, M, E, L, s); r = np.linalg.norm(F.pos - p.home, axis=1)
    w = F.wi_base; lam = np.full(M, p.lam_bits); Lam = lam.sum(); tours = {}; out = {}
    for C1 in C1S:
        R, Hinf = rates(C1, Lam)
        q = copy.copy(p); q.R = C1
        rc, Pb, _ = exante(q, r, lam, F.pos, K0)
        tag = f"C1={C1/1e6:g}"
        out[(tag, "ideal fixed-Pbar")] = optimum(p, F, r, w, lam, rc, R["ideal"], tours, fixed_pbar=Pb)
        for m in ("ideal", "ondemand", "poisson", "reserved"):
            out[(tag, m)] = optimum(p, F, r, w, lam, rc, R[m], tours)
        U = (1 - p.rho) * p.Emax
        out[(tag, "meta")] = dict(Hinf=Hinf, Hideal=Lam / C1, tc=2 * rc / p.v, U=U,
                                  dKH=-(p.Ph - p.Pf) * (Hinf - Lam / C1) / (2 * p.Pf))
    return (lay, M, E, L, s, K0), out


if __name__ == "__main__":
    D = collections.defaultdict(dict)
    for row in csv.DictReader(open(GRID)):
        if row["coord"] == "exclude" and row["replan"] == "launch" and float(row["Th"]) == 43200 and row.get("planner", "sa") == "sa":
            D[(row["layout"], int(float(row["M"])), float(row["Emax"]), float(row["L"]), int(row["seed"]))][int(float(row["K"]))] = row
    jobs = [(k, kref(byK)) for k, byK in sorted(D.items())]
    if os.environ.get("PROBE_N"): jobs = jobs[::len(jobs) // int(os.environ["PROBE_N"])]   # smoke test only
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as pool:
        results = pool.map(instance, jobs, chunksize=2)

    MODELS = ["ideal fixed-Pbar", "ideal", "ondemand", "poisson", "reserved"]
    with open("probe_comm_instances.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["layout", "M", "Emax", "L", "seed", "K_ref", "C1", "model", "K_opt", "J", "n_stranded",
                     "H_at_opt", "K_reach", "H_inf", "dK_H_closed_form"])
        for meta, R in results:
            for C1 in C1S:
                tag = f"C1={C1/1e6:g}"; mt = R[(tag, "meta")]
                for m in MODELS:
                    v = R[(tag, m)]
                    wr.writerow(list(meta) + [C1, m, v["K"], v["J"], v["j"], v["H"], v["Kreach"], mt["Hinf"], mt["dKH"]])

    print(__doc__.split("Usage:")[0].rstrip())
    print(f"\ninstances: {len(results)}")
    print("\nOn-demand hover load H(K) vs its Poisson limit (UAV-equivalents), SNR0 = 20 dB:")
    for C1 in C1S:
        for M in (100, 400):
            Lam = M * 5e3; R, Hinf = rates(C1, Lam)
            hs = " ".join(f"{(Lam / R['ondemand'][K]) if R['ondemand'][K] else float('inf'):5.2f}" for K in (2, 4, 8, 16, 32))
            print(f"   C1 {C1/1e6:4g} Mb/s, M {M:3d}: ideal H {Lam / C1:5.2f} | ondemand H at K=2,4,8,16,32: {hs} "
                  f"| H_inf {Hinf:5.2f} | reserved H at K=4,16: {Lam / R['reserved'][4]:6.2f} {Lam / R['reserved'][16]:6.2f}")

    def compare(a, b, C1):
        tag = f"C1={C1/1e6:g}"
        ok = [(meta[0], R[(tag, a)], R[(tag, b)], R[(tag, "meta")]) for meta, R in results
              if R[(tag, a)]["K"] is not None and R[(tag, b)]["K"] is not None]
        return ok
    print("\nComparisons (rows: rate tier; 'A vs B' = optimum under B minus optimum under A, same instances where both"
          "\nare feasible). 'J ratio' = surrogate J under B / under A (median, p90).")
    for a, b in (("ideal fixed-Pbar", "ideal"), ("ideal", "ondemand"), ("ondemand", "poisson"), ("ondemand", "reserved")):
        print(f"\n   {a} vs {b}")
        print(f"   {'C1':>8s} {'both':>8s} {'moved':>6s} {'med dK':>7s} {'range':>10s} {'<=1':>5s} {'J ratio med':>11s} "
              f"{'p90':>7s}  moved paper/ring/core")
        for C1 in C1S:
            ok = compare(a, b, C1)
            if not ok: print(f"   {C1/1e6:6g}Mb {0:>4d}/{len(results)}  none feasible under both"); continue
            dk = np.array([y["K"] - x["K"] for _, x, y, _ in ok]); jr = np.array([y["J"] / x["J"] for _, x, y, _ in ok])
            per = "/".join(f"{np.mean([y['K'] != x['K'] for l, x, y, _ in ok if l == L]):.0%}" if any(l == L for l, *_ in ok)
                           else "-" for L in ("paper", "ring", "core"))
            print(f"   {C1/1e6:6g}Mb {len(ok):>4d}/{len(results):<3d} {np.mean(dk != 0):>6.0%} {np.median(dk):>+7.1f} "
                  f"{int(dk.min()):>+4d}..{int(dk.max()):<+4d} {np.mean(abs(dk) <= 1):>5.0%} {np.median(jr):>11.3f} "
                  f"{np.quantile(jr, .9):>7.3f}  {per}")
    print("\nFeasible instances per model (an admissible K exists):")
    for C1 in C1S:
        tag = f"C1={C1/1e6:g}"
        print(f"   C1 {C1/1e6:4g} Mb/s: " + "  ".join(f"{m} {sum(R[(tag, m)]['K'] is not None for _, R in results)}" for m in MODELS))
    print("\nClosed-form commute shift dK_H = -(Ph - Pf)(H_inf - H_ideal)/(2 Pf), median over instances:")
    for C1 in C1S:
        tag = f"C1={C1/1e6:g}"
        print(f"   C1 {C1/1e6:4g} Mb/s: {np.median([R[(tag, 'meta')]['dKH'] for _, R in results]):+.2f} UAV "
              f"(range {min(R[(tag, 'meta')]['dKH'] for _, R in results):+.2f}..{max(R[(tag, 'meta')]['dKH'] for _, R in results):+.2f})")
