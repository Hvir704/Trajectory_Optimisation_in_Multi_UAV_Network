"""Probe 2: does the K-dependence of a shared-spectrum rate (not its level) move the fleet-size optimum, under three
access models, and does a closed-form point rule predict the shift? (TWC feasibility, Nov 2026; exploratory, not
registered. Same 272 retrospective instances and served-set surrogate as probe_spectrum.py.)

Rate models, r(n) = rate of one upload when n uploads share the band W:
  fixed    : R = 2 Mb/s (the paper)
  fdma     : static FDMA over all K airborne UAVs: R(K) = (W/K) log2(1 + K SNR_W)
  ondemand : only concurrent uploads share the band (equal split): r(n) = (W/n) log2(1 + n SNR_W).
             A UAV uploads a fraction q of its airborne time; the other uploaders N ~ Binomial(K-1, q);
             R_eff = 1 / E[1 / r(N+1)] (time per bit, averaged); q = Lambda / (K R_eff), Lambda = sum of all
             generation rates; damped fixed point; q >= 1 means the fleet cannot carry the load (infeasible K).
  reuse    : full frequency reuse, every upload uses all of W: SINR(N) = S / (N0 W + N I(K)),
             S = P_s beta0 / h^2, I(K) = P_s beta0 / (h^2 + d(K)^2), d(K) = sqrt(A / K), A = bounding-box area of
             the sensors (a mean UAV spacing; one interferer distance stands in for the geometry); N as in ondemand.
  reuse_nn : as reuse but every interferer at d = median nearest-neighbour spacing of the sensors, for every K
             (two UAVs always at adjacent sensors: a pessimistic bound on co-channel interference).
Normalisation:
  raw      : the model as is (rate level and K-dependence both change)
  matched  : scaled so that R(K_ref) = 2 Mb/s per instance; only dR/dK differs from the paper
Ex-ante commute inputs (r_c, P_bar) come from exante_rc.exante at K_ref with the model's R(K_ref) and the actual
generation rate ("consistent"). Probe 1 used R = 2 Mb/s and the nominal 5 kb/s there; row 'fdma raw (probe-1
inputs)' repeats that to show what the correction changes (it must reproduce probe 1's numbers).

Generalised point rule (closed form, criterion 2, tested against the surrogate only):
  K_reach(R) = largest K with r_max <= v (U/K - Ph B / R(K)) / (2 Pf)        (every sensor within reach)
  K_spec     = integer argmax_K [Phi(K) - Lambda / R(K)]                       (= argmax Phi = K_commute if R fixed)
  ell_R      = min(K_reach(R), K_spec)
'rule<=1' : share of instances with |ell_R - K_opt| <= 1 (K_opt = the model's surrogate optimum, admissible K only);
'shift<=1': share with |(ell_R - ell_fixed) - (K_opt - K_opt_fixed)| <= 1 (does the rule predict the shift);
'spec binds': share where K_spec < min(K_reach(R), argmax Phi) (the spectrum term sets the rule).
'shift|mv' : 'shift<=1' among the instances whose optimum moved (the unconditional figure counts unmoved ones).
Per-instance results: probe_spectrum2_instances.csv (written next to the working directory).
Usage: python probe_spectrum2.py REPO_DIR GRID_FINAL_CSV [NPROC]"""
import sys, math, csv, collections, copy
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, sys.argv[1])
from theory_v3 import field, tour_len          # registered, imported read-only
from exante_rc import exante
from kref import kref
from scipy.stats import binom

GRID = sys.argv[2]
PS, BETA0, H_ALT, N0 = 0.1, 1e-6, 100.0, 10 ** (-174 / 10) * 1e-3   # 20 dBm, -60 dB at 1 m, 100 m, -174 dBm/Hz
S_RX = PS * BETA0 / H_ALT ** 2
R0, KMAX = 2e6, 200
WS = [0.1e6, 0.2e6, 0.5e6, 1e6, 2e6]


def r_split(W, n):                      # one upload's rate when n uploads split W equally
    return (W / n) * math.log2(1 + n * S_RX / (N0 * W))


def contention(rate_of_N, Lam, K):
    """R_eff at fleet size K, or None if the fleet cannot carry the upload load (q -> 1)."""
    n = np.arange(K); rn = np.array([rate_of_N(i) for i in n])
    q = 0.0
    for _ in range(500):
        pm = binom.pmf(n, K - 1, q)
        Reff = 1.0 / float(np.sum(pm / rn))
        qn = Lam / (K * Reff)
        if qn >= 1: return None
        if abs(qn - q) < 1e-9: return Reff
        q = 0.5 * q + 0.5 * qn
    return Reff


_OD = {}
def rate_arrays(W, Lam, area, dnn=None):
    """{model: array R[K] for K = 0..KMAX (index 0 unused); None where infeasible}."""
    I = lambda K: PS * BETA0 / (H_ALT ** 2 + area / K)
    if (W, Lam) not in _OD:
        _OD[(W, Lam)] = [None] + [contention(lambda m: r_split(W, m + 1), Lam, K) for K in range(1, KMAX + 1)]
    out = {"fdma": [None] + [r_split(W, K) for K in range(1, KMAX + 1)], "ondemand": _OD[(W, Lam)], "reuse": [None]}
    for K in range(1, KMAX + 1):
        IK = I(K)
        out["reuse"].append(contention(lambda m: W * math.log2(1 + S_RX / (N0 * W + m * IK)), Lam, K))
    if dnn is not None:
        Inn = PS * BETA0 / (H_ALT ** 2 + dnn ** 2)
        out["reuse_nn"] = [None] + [contention(lambda m: W * math.log2(1 + S_RX / (N0 * W + m * Inn)), Lam, K)
                                    for K in range(1, KMAX + 1)]
    return out


def optimum(p, F, rc, Pb, R, lam_mult, tours):
    """Surrogate minimiser over admissible K (same algebra as verify_candidates.analyse and probe 1),
    plus the generalised point rule. R: sequence indexed by K."""
    U = (1 - p.rho) * p.Emax; tc = 2 * rc / p.v
    r = np.linalg.norm(F.pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits * lam_mult)
    Lam = lam.sum(); Tb = p.T_burnin; T = p.T_horizon - Tb
    Phi = lambda K: K * (U - K * p.Pf * tc) / (U + K * tc * (Pb - p.Pf))
    best = None; Kreach = 0; spec = (-np.inf, None); phimax = (-np.inf, None)
    for K in range(1, KMAX + 1):
        if R[K] is None or R[K] <= 0: continue
        m = Phi(K) - Lam / R[K]
        if m > spec[0]: spec = (m, K)
        if Phi(K) > phimax[0]: phimax = (Phi(K), K)
        reach = p.v * (U / K - p.Ph * p.B_bits / R[K]) / (2 * p.Pf)
        if r.max() <= reach: Kreach = K
        keep = r <= reach
        if keep.sum() < 2: break
        j = int((~keep).sum())
        if j not in tours: tours[j] = tour_len(F.pos[keep], p.home) / keep.sum()
        H = lam[keep].sum() / R[K]
        if Phi(K) <= H: continue
        if j > 0 and np.any(r[~keep] <= p.v * U / (2 * p.Pf * K)): continue
        G = p.v * (Phi(K) - H) / tours[j]; pi = r[keep] / r[keep].mean()
        val = np.sqrt(w[keep] * pi).sum() * np.sqrt(w[keep] / pi).sum() / (2 * G) + (Tb + T / 2) * w[~keep].sum()
        if best is None or val < best[0]: best = (val, K, j, H / K)
    ell = min(Kreach, spec[1]) if (Kreach and spec[1]) else None
    binds = None if ell is None else int(spec[1] < min(Kreach, phimax[1]))
    return dict(K=best[1] if best else None, j=best[2] if best else None, up=best[3] if best else None,
                ell=ell, binds=binds)


def instance(args):
    (lay, M, E, L, s), K0 = args
    p, F = field(lay, M, E, L, s); r = np.linalg.norm(F.pos - p.home, axis=1)
    ext = F.pos.max(axis=0) - F.pos.min(axis=0); area = float(ext[0] * ext[1])
    dd = np.linalg.norm(F.pos[:, None, :] - F.pos[None, :, :], axis=-1); np.fill_diagonal(dd, np.inf)
    dnn = float(np.median(dd.min(axis=1)))
    tours = {}; res = {}

    def inputs(R_ref, lm):                     # consistent ex-ante commute inputs for rate R_ref at K_ref
        q = copy.copy(p); q.R = R_ref
        rc, Pb, _ = exante(q, r, np.full(M, p.lam_bits * lm), F.pos, K0)
        return rc, Pb

    fixedR = [None] + [R0] * KMAX
    rc1, Pb1 = inputs(R0, 1)                   # probe 1's inputs (R = 2 Mb/s, nominal rate), for every lm
    for lm in (1, 10):
        Lam = M * p.lam_bits * lm
        rcF, PbF = inputs(R0, lm)
        res[(lm, "fixed")] = optimum(p, F, rcF, PbF, fixedR, lm, tours)
        res[(lm, "fixed (probe-1 inputs)")] = optimum(p, F, rc1, Pb1, fixedR, lm, tours)
        for W in WS:
            arr = rate_arrays(W, Lam, area, dnn)
            tag = f"W={W/1e6:g}"
            res[(lm, f"fdma raw (probe-1 inputs) {tag}")] = optimum(p, F, rc1, Pb1, arr["fdma"], lm, tours)
            for name in ("fdma", "ondemand", "reuse", "reuse_nn"):
                Rr = arr[name]; Rk = Rr[K0]
                if Rk is None:
                    res[(lm, f"{name} raw {tag}")] = res[(lm, f"{name} matched {tag}")] = None
                    continue
                rc, Pb = inputs(Rk, lm)
                res[(lm, f"{name} raw {tag}")] = optimum(p, F, rc, Pb, Rr, lm, tours)
                c = R0 / Rk
                res[(lm, f"{name} matched {tag}")] = optimum(p, F, rcF, PbF, [None if x is None else x * c for x in Rr],
                                                              lm, tours)
    return (lay, M, E, L, s, K0, dnn), res


if __name__ == "__main__":
    D = collections.defaultdict(dict)
    for row in csv.DictReader(open(GRID)):
        if row["coord"] == "exclude" and row["replan"] == "launch" and float(row["Th"]) == 43200 and row.get("planner", "sa") == "sa":
            D[(row["layout"], int(float(row["M"])), float(row["Emax"]), float(row["L"]), int(row["seed"]))][int(float(row["K"]))] = row
    jobs = [(k, kref(byK)) for k, byK in sorted(D.items())]
    import os
    if os.environ.get("PROBE_N"): jobs = jobs[::len(jobs) // int(os.environ["PROBE_N"])]   # smoke test only
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as pool:
        results = pool.map(instance, jobs, chunksize=4)

    with open("probe_spectrum2_instances.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["layout", "M", "Emax", "L", "seed", "K_ref", "d_nn", "lam_mult", "model",
                                          "K_opt", "n_stranded", "upload_share", "ell_R", "spec_binds"])
        for meta, R in results:
            for (lm, name), v in R.items():
                v = v or {}
                wr.writerow(list(meta) + [lm, name] + [v.get(c) for c in ("K", "j", "up", "ell", "binds")])
    META = [meta for meta, _ in results]
    results = [(meta[0], R) for meta, R in results]
    print(__doc__.split("Usage:")[0].rstrip())
    print(f"\ninstances: {len(results)}")
    print("Rates at a glance (Mb/s), 100 sensors, bounding box 11.8 x 11.9 km:")
    for lm in (1, 10):
        for W in WS:
            a = rate_arrays(W, 100 * 5e3 * lm, 11772 * 11866, 600.0)
            f = lambda x: "  inf" if x is None else f"{x/1e6:5.2f}"
            print(f"   {5*lm:2d} kb/s W={W/1e6:3g} MHz " + "  ".join(
                f"{m}: " + " ".join(f(a[m][K]) for K in (1, 2, 4, 8, 16)) for m in ("fdma", "ondemand", "reuse", "reuse_nn")))
    print("   (columns K = 1 2 4 8 16; 'inf' = infeasible, upload load exceeds the fleet; reuse_nn shown at d = 600 m)")
    dn = sorted(set((m[0], round(m[6])) for m, _ in [(x, None) for x in META]))
    for lay in ("paper", "ring", "core"):
        v = [d for l, d in dn if l == lay]
        print(f"   median nearest-neighbour sensor spacing, {lay}: {min(v)}-{max(v)} m over instances")
    for lm in (1, 10):
        print(f"\nper-sensor rate {5*lm} kb/s. Baseline for 'moved'/'dK': 'fixed' with the same input convention.")
        print(f"   {'model':38s} {'both feas':>9s} {'moved':>6s} {'med dK':>6s} {'range':>9s} {'strand':>6s} "
              f"{'upload':>6s} {'rule<=1':>7s} {'shift<=1':>8s} {'shift|mv':>8s} {'spec binds':>10s}  moved paper/ring/core")
        keys = [k for k in results[0][1] if k[0] == lm]
        for key in keys:
            base = (lm, "fixed (probe-1 inputs)") if "probe-1" in key[1] else (lm, "fixed")
            ok = [(lay, R[base], R[key]) for lay, R in results
                  if R[key] is not None and R[key]["K"] is not None and R[base]["K"] is not None]
            if not ok:
                print(f"   {key[1]:38s} {0:>4d}/{len(results):<4d} none feasible under both"); continue
            dk = np.array([m["K"] - b["K"] for _, b, m in ok])
            st = np.mean([m["j"] > 0 for _, b, m in ok]); up = np.median([m["up"] for _, b, m in ok])
            rl = [abs(m["ell"] - m["K"]) <= 1 for _, b, m in ok if m["ell"] is not None]
            sh = [abs((m["ell"] - b["ell"]) - (m["K"] - b["K"])) <= 1 for _, b, m in ok
                  if m["ell"] is not None and b["ell"] is not None]
            shm = [abs((m["ell"] - b["ell"]) - (m["K"] - b["K"])) <= 1 for _, b, m in ok
                   if m["ell"] is not None and b["ell"] is not None and m["K"] != b["K"]]
            bd = [m["binds"] for _, b, m in ok if m["binds"] is not None]
            per = "/".join(f"{np.mean([m['K'] != b['K'] for l, b, m in ok if l == L]):.0%}"
                           if any(l == L for l, _, _ in ok) else "-" for L in ("paper", "ring", "core"))
            pct = lambda x: f"{np.mean(x):.0%}" if x else "-"
            print(f"   {key[1]:38s} {len(ok):>4d}/{len(results):<4d} {np.mean(dk != 0):>6.0%} {np.median(dk):>+6.1f} "
                  f"{int(dk.min()):>+4d}..{int(dk.max()):<+4d} {st:>6.0%} {up:>6.1%} {pct(rl):>7s} {pct(sh):>8s} {pct(shm):>8s} "
                  f"{pct(bd):>10s}  {per}")
