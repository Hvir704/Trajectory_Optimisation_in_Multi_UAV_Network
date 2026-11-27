"""Probe 3: does collecting from a horizontal offset x (instead of directly above the sensor) move the fleet-size
optimum? (TWC feasibility, Nov 2026; exploratory, not registered. Same 272 retrospective instances and served-set
surrogate as probe_spectrum.py / probe_spectrum2.py.)

Trade-off: hovering at horizontal distance x from the sensor, on the sensor-depot line, saves 2x of flight per visit
but the link is longer (d = sqrt(h^2 + x^2)), so the upload of a full buffer B takes B / R(x) > B / R(0).

Link (calibrated so that R(0) = 2 Mb/s, the paper's rate; only the decay with x matters):
  SNR_LoS(x)  = SNR0 h^2 / d^2                 (free-space exponent 2)
  SNR_NLoS(x) = SNR_LoS(x) 10^(-(eta_N - eta_L)/10)
  P_LoS(x)    = 1 / (1 + a exp(-b (theta - a))), theta = elevation angle in degrees (Al-Hourani et al., IEEE WCL 2014)
  R(x)        = 2 Mb/s * g(x) / g(0),  g(x) = P_LoS log2(1 + SNR_LoS) + (1 - P_LoS) log2(1 + SNR_NLoS)
  channels    : free space (P_LoS = 1) at SNR0 = 10 and 20 dB; suburban (a 4.88, b 0.43, eta 0.1/21 dB), urban
                (9.61, 0.16, 1/20 dB), dense urban (12.08, 0.11, 1.6/23 dB), all at SNR0 = 20 dB.
Surrogate with one offset x for all sensors (collection point at r'_i = max(r_i - x, 0) from the depot):
  reach(K, x) = v (U/K - Ph B / R(x)) / (2 Pf) + x;  gray bracket: r_i <= v U / (2 Pf K) + x
  H(x)        = sum_served lambda / R(x)
  r_c, P_bar  = exante_rc.exante at K_ref on the radii r' with R = R(x)  (t_c = 2 r_c / v, r_c of the offset points)
  d_S, pi     = unchanged (tour through the sensors themselves; conservative: offset points would shorten it)
  optimum     = joint argmin over integer K (admissible, as in the paper) and x in {0, 25, ..., 1500} m.
x = 0 reproduces the fixed-rate optimum exactly (checked and reported).
Closed form for the reach cap: x*_reach = argmax_x [x - c / R(x)], c = v Ph B / (2 Pf) (the hover term of the reach
in metres); ell(x) = min(K_reach(x), argmax_K Phi_x(K)) at x = x*_reach; 'rule<=1' compares it with K_opt.
Usage: python probe_offset.py REPO_DIR GRID_FINAL_CSV [NPROC]"""
import sys, math, csv, collections, copy, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, sys.argv[1])
from theory_v3 import field, tour_len          # registered, imported read-only
from exante_rc import exante
from kref import kref

GRID = sys.argv[2]
H_ALT, R0, KMAX = 100.0, 2e6, 200
XS = np.arange(0, 1501, 25.0)
CHANNELS = {                                    # name: (SNR0 dB, a, b, eta_LoS dB, eta_NLoS dB); a=None -> free space
    "free space, SNR0 10 dB": (10, None, None, 0, 0),
    "free space, SNR0 20 dB": (20, None, None, 0, 0),
    "suburban, SNR0 20 dB":   (20, 4.88, 0.43, 0.1, 21.0),
    "urban, SNR0 20 dB":      (20, 9.61, 0.16, 1.0, 20.0),
    "dense urban, SNR0 20 dB": (20, 12.08, 0.11, 1.6, 23.0),
}


def rate_fn(snr0_db, a, b, eL, eN):
    s0 = 10 ** (snr0_db / 10)
    def g(x):
        d2 = H_ALT ** 2 + x ** 2; sl = s0 * H_ALT ** 2 / d2
        if a is None: return math.log2(1 + sl)
        th = math.degrees(math.atan2(H_ALT, x)); P = 1 / (1 + a * math.exp(-b * (th - a)))
        sn = sl * 10 ** (-(eN - eL) / 10)
        return P * math.log2(1 + sl) + (1 - P) * math.log2(1 + sn)
    g0 = g(0.0)
    return lambda x: R0 * g(x) / g0


def evaluate(p, F, r, w, lam, x, Rx, K0, tours, M):
    """Surrogate curve over K at offset x. Returns (best (val, K, j), Kreach, Kcomm)."""
    U = (1 - p.rho) * p.Emax; Tb = p.T_burnin; T = p.T_horizon - Tb
    rp = np.maximum(r - x, 0.0)
    q = copy.copy(p); q.R = Rx
    rc, Pb, _ = exante(q, rp, lam, F.pos, K0)
    tc = 2 * rc / p.v
    Phi = lambda K: K * (U - K * p.Pf * tc) / (U + K * tc * (Pb - p.Pf))
    best = None; Kreach = 0; phimax = (-np.inf, None)
    for K in range(1, KMAX + 1):
        if Phi(K) > phimax[0]: phimax = (Phi(K), K)
        reach = p.v * (U / K - p.Ph * p.B_bits / Rx) / (2 * p.Pf) + x
        if r.max() <= reach: Kreach = K
        keep = r <= reach
        if keep.sum() < 2: break
        j = int((~keep).sum())
        if j not in tours: tours[j] = tour_len(F.pos[keep], p.home) / keep.sum()
        H = lam[keep].sum() / Rx
        if Phi(K) <= H: continue
        if j > 0 and np.any(r[~keep] <= p.v * U / (2 * p.Pf * K) + x): continue
        G = p.v * (Phi(K) - H) / tours[j]; pi = r[keep] / r[keep].mean()
        val = np.sqrt(w[keep] * pi).sum() * np.sqrt(w[keep] / pi).sum() / (2 * G) + (Tb + T / 2) * w[~keep].sum()
        if best is None or val < best[0]: best = (val, K, j)
    return best, Kreach, phimax[1]


def instance(args):
    (lay, M, E, L, s), K0 = args
    p, F = field(lay, M, E, L, s); r = np.linalg.norm(F.pos - p.home, axis=1)
    w = F.wi_base; lam = np.full(M, p.lam_bits); tours = {}
    c_m = p.v * p.Ph * p.B_bits / (2 * p.Pf)          # hover term of the reach, in metre * bit/s
    out = {}
    base, Kr0, Kc0 = evaluate(p, F, r, w, lam, 0.0, R0, K0, tours, M)
    for name, prm in CHANNELS.items():
        Rf = rate_fn(*prm)
        curves = {}
        for x in XS:
            curves[x] = evaluate(p, F, r, w, lam, x, Rf(x), K0, tours, M)
        ok = {x: v for x, v in curves.items() if v[0] is not None}
        xb = min(ok, key=lambda x: ok[x][0][0])
        xr = max(XS, key=lambda x: x - c_m / Rf(x))          # closed-form reach-optimal offset
        b0 = curves[0.0][0]
        out[name] = dict(K0=b0[1] if b0 else None, J0=b0[0] if b0 else None, Kx=ok[xb][0][1], Jx=ok[xb][0][0],
                         x=xb, j0=b0[2] if b0 else None, jx=ok[xb][0][2], xr=xr,
                         ell=min(curves[xr][1], curves[xr][2]) if curves[xr][1] else None,
                         Rx=Rf(xb), Rxr=Rf(xr))
    out["_check"] = (base[1] if base else None, out[next(iter(CHANNELS))]["K0"])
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

    with open("probe_offset_instances.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["layout", "M", "Emax", "L", "seed", "K_ref", "channel", "K_opt_x0", "K_opt", "x_opt", "x_reach",
                     "R_at_x_opt", "J_x0", "J_opt", "stranded_x0", "stranded_opt", "ell_x"])
        for meta, R in results:
            for name in CHANNELS:
                v = R[name]
                wr.writerow(list(meta) + [name, v["K0"], v["Kx"], v["x"], v["xr"], round(v["Rx"]), v["J0"], v["Jx"],
                                          v["j0"], v["jx"], v["ell"]])

    print(__doc__.split("Usage:")[0].rstrip())
    chk = [R["_check"] for _, R in results]
    print(f"\ninstances: {len(results)};  x = 0 reproduces the fixed-rate optimum in "
          f"{sum(a == b for a, b in chk)}/{len(chk)}")
    print("\nRate at offset x (Mb/s):")
    for name, prm in CHANNELS.items():
        Rf = rate_fn(*prm)
        print(f"   {name:24s} " + "  ".join(f"x={x:4.0f}:{Rf(x)/1e6:5.2f}" for x in (0, 100, 200, 400, 800, 1500)))
    print("\nper-sensor rate 5 kb/s (paper). 'moved': K_opt(best x) != K_opt(x = 0). 'J gain': surrogate value at the best"
          "\n(K, x) relative to the best K at x = 0. 'rule<=1': |ell(x*_reach) - K_opt| <= 1.")
    print(f"   {'channel':24s} {'moved':>6s} {'med dK':>7s} {'range':>9s} {'x>0':>5s} {'med x':>6s} {'med x_r':>7s} "
          f"{'med J gain':>10s} {'p90 J gain':>10s} {'strand 0->x':>12s} {'rule<=1':>7s}  moved paper/ring/core")
    for name in CHANNELS:
        V = [(meta[0], R[name]) for meta, R in results if R[name]["K0"] is not None]
        dk = np.array([v["Kx"] - v["K0"] for _, v in V]); xs = np.array([v["x"] for _, v in V])
        gain = np.array([v["Jx"] / v["J0"] - 1 for _, v in V])
        s0 = np.mean([v["j0"] > 0 for _, v in V]); sx = np.mean([v["jx"] > 0 for _, v in V])
        rl = [abs(v["ell"] - v["Kx"]) <= 1 for _, v in V if v["ell"] is not None]
        per = "/".join(f"{np.mean([v['Kx'] != v['K0'] for l, v in V if l == L]):.0%}" for L in ("paper", "ring", "core"))
        print(f"   {name:24s} {np.mean(dk != 0):>6.0%} {np.median(dk):>+7.1f} {int(dk.min()):>+4d}..{int(dk.max()):<+4d} "
              f"{np.mean(xs > 0):>5.0%} {np.median(xs):>6.0f} {np.median([v['xr'] for _, v in V]):>7.0f} "
              f"{np.median(gain):>+10.1%} {np.quantile(gain, .1):>+10.1%} {s0:>5.0%}->{sx:<5.0%} "
              f"{(np.mean(rl) if rl else float('nan')):>7.0%}  {per}")
    print("\n(p90 J gain = 10th percentile of the relative change, i.e. the 10% of instances that gain most.)")
