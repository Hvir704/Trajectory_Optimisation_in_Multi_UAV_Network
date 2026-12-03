# Written by independent check E3 (2 Dec 2026), committed unchanged.
"""E3 own check of Remark 4: registered 20-iteration crowding hop vs its true fixed point (tests 3 and 4).

Re-implements theory_v34.surrogate_rule with a selectable hop solver:
  iterN : N iterations of d <- g(d) from d = d_S (the registered code uses N = 20)
  fixed : the fixed point of g by bisection
Also returns the local-check candidates (c1, c2) the way localcheck.candidates does.
usage: python fixedpoint_check.py REPO OUT.csv
"""
import sys, os, csv, math
REPO = sys.argv[1]; OUT = sys.argv[2]
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
import theory_v3
from theory_v3 import field, tour_len

STATS = {"evals": 0, "off1pct": 0}


def hop(tl, K, U, p, tc, Pb, h, S_n, mode):
    def g(d):
        n = max((U / K - p.Pf * tc) / (Pb * (d / p.v) / (1 - h)), 1.0)
        return tl / math.sqrt(1 - min(0.9, (K - 1) * n / (2 * S_n)))
    if mode.startswith("iter"):
        d = tl
        for _ in range(int(mode[4:])): d = g(d)
        return d
    lo, hi = tl, tl / math.sqrt(0.1) * 1.0000001
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > mid: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def rule(p, F, rc, Pb, mode, key, count=False, Kmax=200):
    U = (1 - p.rho) * p.Emax; tc = 2 * rc / p.v
    r = np.linalg.norm(F.pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits)
    Tb = p.T_burnin; T = p.T_horizon - Tb
    Phi = lambda K: K * (U - K * p.Pf * tc) / (U + K * tc * (Pb - p.Pf))
    tours = {}; curve = {}; best = None
    for K in range(1, Kmax + 1):
        reach = p.v * (U / K - p.Ph * p.B_bits / p.R) / (2 * p.Pf)
        keep = r <= reach
        if keep.sum() < 2: break
        j = int((~keep).sum())
        if j > 0 and np.any(r[~keep] <= p.v * U / (2 * p.Pf * K)): continue
        if j not in tours:
            ck = key + (j,)
            if ck in theory_v3.TOUR_CACHE: tl = theory_v3.TOUR_CACHE[ck]
            else:
                tl = tour_len(F.pos[keep], p.home); theory_v3.TOUR_CACHE[ck] = tl
            tours[j] = tl / keep.sum()
        S_n = int(keep.sum()); H = lam[keep].sum() / p.R
        h = min(max(H / max(Phi(K), 1e-9), 0.0), 0.95)
        d = hop(tours[j], K, U, p, tc, Pb, h, S_n, mode)
        if count:
            d20 = hop(tours[j], K, U, p, tc, Pb, h, S_n, "iter20"); dfx = hop(tours[j], K, U, p, tc, Pb, h, S_n, "fixed")
            STATS["evals"] += 1; STATS["off1pct"] += abs(d20 / dfx - 1) > 0.01
        g_ = p.v * (Phi(K) - H) / d
        if g_ <= 0:
            if K > 1 and Phi(K) < Phi(K - 1): break
            continue
        pi = r[keep] / r[keep].mean()
        served = np.sqrt(w[keep] * pi).sum() * np.sqrt(w[keep] / pi).sum() / (2 * g_)
        Jk = served + (Tb + T / 2) * w[~keep].sum(); curve[K] = (Jk, j)
        if best is None or Jk < best[0]: best = (Jk, K, j)
    K1, j1 = best[1], best[2]
    other = [(v[0], k) for k, v in curve.items() if abs(v[1] - j1) == 1]
    return K1, (min(other)[1] if other else None)


rows = []
for t in (3, 4):
    for pr in csv.DictReader(open(f"heldout{t}_predictions.csv")):
        lay, M, E, L, s = pr["layout"], int(pr["M"]), float(pr["Emax"]), float(pr["L"]), int(pr["seed"])
        p, F = field(lay, M, E, L, s); key = (lay, M, E, L, s)
        rc, Pb = float(pr["rc_exante"]), float(pr["Pb_exante"])
        out = dict(test=t, layout=lay, M=M, Emax=E, seed=s, reg_v34=pr["v34"], reg_c2=pr.get("sh_c2", ""))
        for mode in ("iter20", "iter19", "iter21", "fixed"):
            c1, c2 = rule(p, F, rc, Pb, mode, key, count=(mode == "iter20"))
            out[mode] = c1; out[mode + "_c2"] = "" if c2 is None else c2
        rows.append(out); print(out, flush=True)
with open(OUT, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
print("STATS", STATS)
