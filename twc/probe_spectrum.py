"""Probe: does a shared spectrum move the fleet-size optimum? (TWC feasibility, Nov 2026; exploratory, not registered)

For every retrospective instance (272, ex-ante inputs at K_ref) the served-set surrogate of Result 2 is minimised over K
(admissible K only, as in the paper) under two link models:
  fixed : R = 2 Mb/s for every K (the paper's model)
  fdma  : the band W is split equally among the K airborne UAVs (static FDMA),
          R(K) = (W/K) log2(1 + K * SNR_W),  SNR_W = P_s g / (N0 W),  g = beta0 / h^2 (sensor directly below)
R enters the surrogate in two places: the hover load H = sum(lambda)/R and the reach cap (P_h B / R per full buffer).
Static FDMA is the worst case for contention; on-demand sharing would contend only when uploads overlap.
Usage: python probe_spectrum.py REPO_DIR GRID_FINAL_CSV"""
import sys, math, csv, collections
import numpy as np
sys.path.insert(0, sys.argv[1])
from theory_v3 import field, tour_len
from exante_rc import exante
from kref import kref
GRID = sys.argv[2]

PS, BETA0, H_ALT, N0 = 0.1, 1e-6, 100.0, 10 ** (-174 / 10) * 1e-3   # 20 dBm sensor, -60 dB at 1 m, 100 m, -174 dBm/Hz
G = BETA0 / H_ALT ** 2
def fdma(W):
    snr = PS * G / (N0 * W)
    return lambda K: (W / K) * math.log2(1 + K * snr)

def optimum(p, F, rc, Pb, Rfun, lam_mult, tours, Kmax=200):
    U = (1 - p.rho) * p.Emax; tc = 2 * rc / p.v
    r = np.linalg.norm(F.pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits * lam_mult)
    Tb = p.T_burnin; T = p.T_horizon - Tb
    Phi = lambda K: K * (U - K * p.Pf * tc) / (U + K * tc * (Pb - p.Pf))
    best = None
    for K in range(1, Kmax + 1):
        R = Rfun(K)
        reach = p.v * (U / K - p.Ph * p.B_bits / R) / (2 * p.Pf)
        keep = r <= reach
        if keep.sum() < 2: break
        j = int((~keep).sum())
        if j not in tours: tours[j] = tour_len(F.pos[keep], p.home) / keep.sum()
        H = lam[keep].sum() / R
        if Phi(K) <= H: continue
        if j > 0 and np.any(r[~keep] <= p.v * U / (2 * p.Pf * K)): continue      # admissible only
        Gk = p.v * (Phi(K) - H) / tours[j]; pi = r[keep] / r[keep].mean()
        val = np.sqrt(w[keep] * pi).sum() * np.sqrt(w[keep] / pi).sum() / (2 * Gk) + (Tb + T / 2) * w[~keep].sum()
        if best is None or val < best[0]: best = (val, K, j, H / K)
    return best

D = collections.defaultdict(dict)
for row in csv.DictReader(open(GRID)):
    if row["coord"] == "exclude" and row["replan"] == "launch" and float(row["Th"]) == 43200 and row.get("planner", "sa") == "sa":
        D[(row["layout"], int(float(row["M"])), float(row["Emax"]), float(row["L"]), int(row["seed"]))][int(float(row["K"]))] = row
WS = [0.1e6, 0.2e6, 0.5e6, 1e6, 2e6, 5e6]
models = [("fixed 2 Mb/s", lambda K: 2e6)] + [(f"FDMA W={W/1e6:g} MHz", fdma(W)) for W in WS]
out = collections.defaultdict(list)
for n, ((lay, M, E, L, s), byK) in enumerate(sorted(D.items())):
    p, F = field(lay, M, E, L, s); r = np.linalg.norm(F.pos - p.home, axis=1)
    rc, Pb, _ = exante(p, r, np.full(M, p.lam_bits), F.pos, kref(byK))
    tours = {}
    for lm in (1, 10):
        base = optimum(p, F, rc, Pb, models[0][1], lm, tours)
        for name, Rf in models:
            b = optimum(p, F, rc, Pb, Rf, lm, tours)
            out[(lm, name)].append((lay, base[1] if base else None, b[1] if b else None, b[2] if b else None,
                                    b[3] if b else None))
print("Static FDMA: R(K) for the link model used (Mb/s):")
for W in WS:
    print(f"   W={W/1e6:4g} MHz:", "  ".join(f"K={K}:{fdma(W)(K)/1e6:6.2f}" for K in (1, 2, 4, 8, 16, 32)))
for lm in (1, 10):
    print(f"\nper-sensor data rate {5*lm} kb/s (x{lm}); optimum of the served-set surrogate vs the fixed-rate model")
    print(f"   {'model':20s} {'feasible':>8s} {'K moved':>8s} {'median dK':>9s} {'min dK':>7s} {'strand':>7s} {'upload share':>13s}")
    for name, _ in models:
        rows = out[(lm, name)]; ok = [x for x in rows if x[2] is not None and x[1] is not None]
        if not ok: print(f"   {name:20s} {0:>4d}/{len(rows):<3d}  no instance feasible under both models"); continue
        dk = np.array([x[2] - x[1] for x in ok], dtype=int); st = np.mean([x[3] > 0 for x in ok]); sh = np.median([x[4] for x in ok])
        print(f"   {name:20s} {len(ok):>4d}/{len(rows):<3d} {np.mean(dk != 0):>8.0%} {np.median(dk):>9.1f} {dk.min():>7d} {st:>7.0%} {sh:>13.1%}")
        if name != models[0][0]:
            for lay in ("paper", "ring", "core"):
                d2 = np.array([x[2] - x[1] for x in ok if x[0] == lay], dtype=int)
                if len(d2): print(f"      {lay:6s} moved {np.mean(d2 != 0):4.0%}, median dK {np.median(d2):+.1f}, range {d2.min():+d}..{d2.max():+d}")
