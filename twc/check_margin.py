"""Does a reach margin repair the transfer to ns-3? (26 Dec 2026, POST HOC on the 22 settings of parts a and c of test 29.) method31 with q = 1.15, 1.25, 1.4 at 40 runs and q = 1.25 at 160, against method29 (stored). 100 ln against the full reference of the same simulator.   python twc/check_margin.py"""
import json, os, sys; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np; from multiprocessing import Pool; import heldout29_final as h
def job(k):
    import network_f as nf, method31 as m, stations_ns3 as sn, event_stations_f as ef; from check_log_links import full
    n = nf.NetF(*k[1:]); s = sn.NetNS(*k[1:], chan=1); R = {}
    for q, bs in ((1.15, (40,)), (1.25, (10, 40, 160)), (1.4, (40,))):
        for b, (d, _, t) in m.run(nf.NetF(*k[1:]), bs, q=q).items():
            J, ok = full(n, d); o = [s.run(d, r)[0] for r in h.NR]; e = ef.simulate(n, d, "cyc"); R[f"q {q} {b}"] = [100 * np.log(J), int(ok), 100 * np.log(np.mean([x[:, 0].sum() for x in o])), int(not any(x[:, 12].any() for x in o)), 100 * np.log(e[0].sum()), int(e[3] == 0), round(t, 1)]
    return k, R
if __name__ == "__main__":
    print(__doc__); K = [k for k in h.REG if k[0] in "ac"]; Z = []
    with Pool(2) as p:
        for z in p.imap_unordered(job, K, chunksize=1): Z.append(z); json.dump(Z, open(os.path.join(HERE, "check_margin_data.json"), "w"))
    S = h.load(os.path.join(HERE, "heldout29_runs.csv")); key = lambda k: tuple(str(x) for x in k); W = np.array([k[6] for k, _ in Z])
    for m in ["ours 10", "ours 40", "ours 160"] + list(Z[0][1]):
        out = []
        for i, s in enumerate(("network", "ns3_1", "cyc")):
            ref = np.array([min(S[key(k)][s, x][0] for x in h.NEW) for k, _ in Z]); a = np.array([(S[key(k)][s, m][:2] if (s, m) in S[key(k)] else (np.nan, 0)) if m.startswith("ours") else r[m][2 * i:2 * i + 2] for k, r in Z]); x = a[:, 0] - ref; out.append(f"{s} {np.mean(x):+5.1f} / {np.median(x):+5.1f} (200 kHz {x[W == 2e5].mean():+.1f}, 1 MHz {x[W == 1e6].mean():+.1f}), served {int(a[:, 1].sum())}")
        print(f"{m:11s} | " + " | ".join(out))
