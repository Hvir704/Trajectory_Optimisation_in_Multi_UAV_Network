"""Probe 8: log-normal shadowing on the backhaul (exploratory, post hoc on probe-7 traces, C4, C1 = 2 Mb/s).
Gudmundson AR(1) along each UAV's path, zero mean in dB, sigma in {0, 4, 8} dB, decorrelation distance 50 m,
independent across UAVs; equal-share FDMA. Seed per trace. Output probe8_shadow.csv.
  python twc/probe8_shadow.py TRACE_DIR --procs N"""
import csv, glob, gzip, os, pickle, sys, zlib
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import delivery as dv
import delivery_sched as ds
CFG = [(1e5, 10.0, "fs"), (1e5, 20.0, "fs"), (1e6, 0.0, "fs"), (1e6, 0.0, "urban")]
SIGMAS = [0.0, 4.0, 8.0]; DC = 50.0
OUT = os.path.join(HERE, "probe8_shadow.csv")


def work(f):
    lay, M, E, K, s, _ = os.path.basename(f).split("_")
    d = pickle.load(gzip.open(f)); M_ = len(d["w"]); seed = zlib.crc32(os.path.basename(f).encode()); rows = []
    for wb, s1, env in CFG:
        for sig in SIGMAS:
            dl = ds.relay_sched(d["trace"], d["records"], wb, s1, env, home=tuple(d["home"]), w=d["w"],
                                shadow=None if sig == 0 else (sig, DC, seed))
            rows.append([lay, M, E, K, s, wb, s1, env, sig, dv.age_J(dl, M_, d["w"], d["Tb"], d["T"])])
    coll = dv.age_J(dv.collect(d["trace"]), M_, d["w"], d["Tb"], d["T"])
    rows.append([lay, M, E, K, s, "", "", "", "collect", coll])
    return rows


if __name__ == "__main__":
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    files = sorted(glob.glob(os.path.join(sys.argv[1], "*_2000000.pkl.gz")))
    with open(OUT, "w", newline="") as fh, Pool(procs) as pool:
        w = csv.writer(fh); w.writerow(["layout", "M", "Emax", "K", "seed", "Wb", "snr1km_db", "env", "sigma_db", "J_del"])
        for i, rows in enumerate(pool.imap_unordered(work, files)):
            w.writerows(rows); fh.flush()
            if i % 20 == 0: print(i, "/", len(files), flush=True)
    print("done")
