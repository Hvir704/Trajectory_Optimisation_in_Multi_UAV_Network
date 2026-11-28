"""Probe 6c (surrogate, seen seeds): where does co-channel interference bind? Full reuse (S = 1) and S = 2 vs the
uncontended fixed link, over hover altitude h and SNR0 (C1 held fixed, so W = C1 / log2(1 + SNR0)).
Usage: python twc/probe_reuse_h.py OUT.csv CELL:C1[...] --seeds 1-2 --h 100,200,300 --snr 20,30,40 [--procs 2]"""
import argparse, csv, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
from reuse import c4_curve_reuse
from surrogate_c4_ovf import c4_curve_ovf, seeds


def job(a):
    lay, M, E, C1, s, h, snr_db = a
    snr0 = 10 ** (snr_db / 10); p, F = field(lay, M, E, 12600.0, s); key = (lay, M, E, 12600.0, s)
    fx = c4_curve_ovf(p, F, "fixed", C1, snr0, key=key); Kf = min(fx, key=lambda k: (fx[k][0], k))
    out = []
    for S, cu in c4_curve_reuse(p, F, [1, 2], C1, snr0, key=key, h=h).items():
        if not cu: out.append([lay, M, E, C1, s, h, snr_db, S, None, None, Kf, fx[Kf][0], None]); continue
        K = min(cu, key=lambda k: (cu[k][0], k))
        out.append([lay, M, E, C1, s, h, snr_db, S, K, round(cu[K][0], 1), Kf, round(fx[Kf][0], 1), round(cu[K][3] / C1, 4)])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("cells", nargs="+")
    ap.add_argument("--seeds", required=True); ap.add_argument("--h", default="100,200,300")
    ap.add_argument("--snr", default="20,30,40"); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    jobs = [(c.split(":")[0], int(c.split(":")[1]), float(c.split(":")[2]), float(c.split(":")[3]), s, float(h), float(snr))
            for c in a.cells for s in seeds(a.seeds) for h in a.h.split(",") for snr in a.snr.split(",")]
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh, Pool(a.procs) as pool:
        w = csv.writer(fh)
        if new: w.writerow(["layout", "M", "Emax", "C1", "seed", "h", "snr0_db", "S", "K_hat", "J_hat", "K_fixed", "J_fixed", "Rmean_over_C1"])
        for rows in pool.imap_unordered(job, jobs):
            for r in rows: w.writerow(r)
            fh.flush(); print(rows[0][:7], [(r[7], r[8], None if r[9] is None else round(r[9] / r[11], 3)) for r in rows], flush=True)
