"""Probe 6a: frequency-reuse factor S jointly with K (surrogate, seen seeds). Exploratory.
For each instance and SNR0: the overflow-aware C4 surrogate under reuse S = 1..4 (reuse.py), and under the fixed link,
the orthogonal shared band (processor sharing) and reserved bandwidth (surrogate_c4_ovf).
Usage: python twc/probe_reuse.py OUT.csv CELL:C1[...] --seeds 1-2 --snr 20,30,40 [--procs 2]"""
import argparse, csv, json, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
from reuse import c4_curve_reuse
from surrogate_c4_ovf import c4_curve_ovf, seeds

S_LIST = [1, 2, 3, 4]


def job(a):
    lay, M, E, C1, s, snr_db = a
    snr0 = 10 ** (snr_db / 10); p, F = field(lay, M, E, 12600.0, s); key = (lay, M, E, 12600.0, s)
    rows = []
    for S, cu in c4_curve_reuse(p, F, S_LIST, C1, snr0, key=key).items():
        if not cu: rows.append([lay, M, E, C1, s, snr_db, f"reuse{S}", None, None, None, None, "{}"]); continue
        K = min(cu, key=lambda k: (cu[k][0], k))
        rows.append([lay, M, E, C1, s, snr_db, f"reuse{S}", K, round(cu[K][0], 1), cu[K][1], round(cu[K][3] / C1, 4),
                     json.dumps({k: round(v[0], 1) for k, v in cu.items()})])
    for link in ("fixed", "shared", "reserved"):
        cu = c4_curve_ovf(p, F, link, C1, snr0, key=key)
        K = min(cu, key=lambda k: (cu[k][0], k)) if cu else None
        rows.append([lay, M, E, C1, s, snr_db, link, K, round(cu[K][0], 1) if cu else None, cu[K][1] if cu else None,
                     None, json.dumps({k: round(v[0], 1) for k, v in cu.items()})])
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("cells", nargs="+")
    ap.add_argument("--seeds", required=True); ap.add_argument("--snr", default="20,30,40"); ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--S", default="1,2,3,4")
    a = ap.parse_args(); S_LIST[:] = [int(x) for x in a.S.split(",")]
    jobs = []
    for c in a.cells:
        lay, M, E, C1 = c.split(":")
        for s in seeds(a.seeds):
            for snr in a.snr.split(","):
                jobs.append((lay, int(M), float(E), float(C1), s, float(snr)))
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh, Pool(a.procs) as pool:
        w = csv.writer(fh)
        if new: w.writerow(["layout", "M", "Emax", "C1", "seed", "snr0_db", "link", "K_hat", "J_hat", "stranded", "Rmean_over_C1", "curve"])
        for rows in pool.imap_unordered(job, jobs):
            for r in rows: w.writerow(r)
            fh.flush()
            print(" ".join(f"{r[6]}:{r[7]}" for r in rows), rows[0][:6], flush=True)
