"""Overflow-aware C4 surrogate with a BACKLOG-AWARE REACH -- TWC feasibility, exploratory (not registered; designed on
seen data: seeds 1-2 and 100-104).

surrogate_c4_ovf.py (registered for held-out test 2; not modified) keeps theory_v35's full-buffer reach: sensor i is
served only if 2 Pf r_i / v + Ph B / R <= U/K. The simulator shows C4 does not skip sensors that way: on core M100 at
0.5 Mb/s (seed 101, K = 14) the full-buffer reach strands 37 sensors, C4 strands 1. A sensor visited at rate f_i holds
min(B, lam_i / f_i) bits, so the energy test is
    2 Pf r_i / v + Ph min(B, lam_i / f_i) / R <= U / K,
with f_i from the territory's own cycle (cyclic 1/C, C4 classes (n/C) sqrt(w_i) / sum sqrt(w) over the served set).
The served set of each territory and its cycle are solved together: start from the full territory, drop sensors that
fail the test, recompute the cycle, re-test every sensor of the territory (a dropped sensor may come back), until the
set repeats (at most 20 passes; a 2-cycle keeps the smaller set). Everything else as surrogate_c4_ovf.c4_curve_ovf.
Usage: python twc/surrogate_c4_ovf2.py OUT.csv CELL[...] --seeds 1-2 --C1 1e6"""
import argparse, copy, csv, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import theory_v35 as v35
from theory_v3 import field
from run_link import h_pf, r_n
from surrogate_c4_ovf import territory


def cycle_of(q, pos, r, w, lam, o, Es, alloc):
    """(age, collected, C) -- territory() plus the cycle time recovered from the age."""
    a = territory(q, pos, r, w, lam, o, Es, alloc)
    if a is None: return None
    n = len(o); sw = np.sqrt(w[o])
    C = (2 * a[0] / w[o].sum()) if alloc == "cyclic" else (2 * n * a[0] / sw.sum() ** 2)
    return a[0], a[1], C


def served_territory(q, pos, r, w, lam, order, Es, alloc):
    """(age, collected, kept ids) of one territory with the backlog-aware reach."""
    order = np.asarray(order, int)
    if len(order) == 0: return 0.0, 0.0, order
    flight_ok = 2 * q.Pf * r[order] / q.v <= Es
    kept = order[flight_ok]; seen = []
    res = None
    for _ in range(20):
        if len(kept) == 0: return 0.0, 0.0, kept
        res = cycle_of(q, pos, r, w, lam, kept, Es, alloc)
        if res is None:                                   # budget cannot carry this set: drop the farthest sensor
            kept = kept[np.argsort(r[kept])][:-1]; continue
        age, coll, C = res
        sw_kept = np.sqrt(w[kept]).sum()
        f = (np.full(len(order), 1.0 / C) if alloc == "cyclic"
             else len(kept) * np.sqrt(w[order]) / sw_kept / C)
        b = np.minimum(q.B_bits, lam[order] / f)
        ok = 2 * q.Pf * r[order] / q.v + q.Ph * b / q.R <= Es
        new = order[ok]
        key = tuple(sorted(new.tolist()))
        if key == tuple(sorted(kept.tolist())): break
        if key in seen:                                   # 2-cycle: keep the smaller set
            if len(new) < len(kept): kept = new
            res = cycle_of(q, pos, r, w, lam, kept, Es, alloc) if len(kept) else None
            break
        seen.append(tuple(sorted(kept.tolist()))); kept = new
    if res is None: return None
    return res[0], res[1], kept


def c4_curve_ovf2(p, F, link, C1, snr0, planner="cyc", Kmax=v35.KMAX_TERR, key=None, iters=40):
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
                served = 0.0; coll = 0.0; keep = np.zeros(len(r), bool)
                for order in parts:
                    a = served_territory(q, pos, r, w, lam, order, Es, alloc)
                    if a is None: return None
                    served += a[0]; coll += a[1]; keep[a[2]] = True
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
                    if abs(res[1] - Leff) < 1e-3 * Lam: break
                    Leff = 0.5 * (Leff + res[1])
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
                    cu = c4_curve_ovf2(p, F, link, a.C1, snr0, key=(lay, M, E, a.L, s))
                    K = min(cu, key=lambda q: (cu[q][0], q)) if cu else None
                    wr.writerow([lay, M, E, a.C1, s, link, K, cu[K][1] if cu else None,
                                 round(cu[K][2], 4) if cu else None,
                                 json.dumps({k: round(v[0], 1) for k, v in cu.items()})])
                    print(f"{lay} M{M} s{s} C1 {a.C1:.2g} {link:8s}: K_hat {K} (stranded {cu[K][1] if cu else '-'})", flush=True)
