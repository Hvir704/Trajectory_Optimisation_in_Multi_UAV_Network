"""Stronger conventional reference (25 Dec 2026, exploratory, seen seeds). C2: every station uses the whole band with one common split, energy NOT by load but by the start rule (every station reaches its farthest sensor, the rest where
the collection model gains most), split and fleets tuned as for C. Compared with C (energy by load), light 10 and mid 40 on the 12 settings of check_log_search.py and the 48 of check_log_links.py.   python twc/check_log_reference.py"""
import json, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from check_log_design import start, model_age, enc, J1
from check_log_links import full
def tune(n, use, u):
    K = np.array([min((model_age(n, g, u[g], k, max((use[g] == 1).sum(), 1)), k) for k in range(1, nw.KX))[1] for g in range(n.G)]); J = J1(n, (use, u, K))
    for _ in range(2):
        for g in range(n.G):
            for k in range(1, min(6, n.m[g]) + 1):
                Q = K.copy(); Q[g] = k; q = J1(n, (use, u, Q))
                if q < J: J, K = q, Q
    return J, (use, u, K)
def ref2(n): d0, _ = start(n); return min((tune(n, np.tile([1] * k + [2] * (n.S - k), (n.G, 1)), d0[1]) for k in range(1, n.S)), key=lambda z: z[0])[1]
dec = lambda e: (np.array(e[0], np.int32), np.array(e[1], float), np.array(e[2], np.int32))
def job(z): a, r = z; n = nw.Net(*a); r["C2"] = full(n, ref2(n)); return a, {k: full(n, dec(v)) if k != "C2" else v for k, v in r.items()}
if __name__ == "__main__":
    print(__doc__); Z = []
    for a, r in json.load(open(os.path.join(HERE, "check_log_search_data.json"))): Z.append(((tuple(a[0]), a[1], a[2], 1e8, a[3]), {"light 10": r["light 10"][3], "mid 40": r["mid 40"][3]}))
    f = {json.dumps([x[0], x[1], x[2]]): y["dC"] for x, y in map(json.loads, open(os.path.join(HERE, "check_log_design_data.jsonl")))}
    for a, r in Z: r["C"] = f[json.dumps([list(a[0]), a[1], a[2]])]
    for a, r in json.load(open(os.path.join(HERE, "check_log_links_data.json"))): Z.append(((tuple(a[0]), *a[1:]), {"light 10": r["light 10"][2], "mid 40": r["mid 40"][2], "C": r["C"][2]}))
    fix = lambda a: (*a[0], a[1], a[2], a[3], a[4])
    with Pool(2) as P: R = P.map(job, [(fix(a), r) for a, r in Z], chunksize=1)
    for lo, hi, nm in ((0, 12, "12 settings of the development"), (12, 60, "48 settings at other link budgets")):
        q = R[lo:hi]; l = lambda k, m: np.array([100 * np.log(r[k][0] / r[m][0]) for _, r in q]); b = np.minimum(l("C", "C2"), 0)
        print(f"{nm}: C2 against C mean {l('C2', 'C').mean():+.1f}, better in {int((l('C2', 'C') < 0).sum())}; serves all: C {sum(r['C'][1] for _, r in q)}, C2 {sum(r['C2'][1] for _, r in q)}")
        for k in ("light 10", "mid 40"): d = l(k, "C2") - b; print(f"  {k}: against C2 {l(k, 'C2').mean():+.1f}; against the better of C and C2 mean {d.mean():+.1f}, median {np.median(d):+.1f}, best {d.min():+.1f}, worst {d.max():+.1f}, worse by more than 1 in {int((d > 1).sum())} of {len(q)}")
    for a, r in R: print(f"{a[0]:17s} G {a[4]} W {a[5]/1e3:4.0f} ga {a[6]:.0e} gb {a[7]:.0e}: C2 {100*np.log(r['C2'][0]/r['C'][0]):+6.1f}, light 10 {100*np.log(r['light 10'][0]/r['C'][0]):+6.1f}, mid 40 {100*np.log(r['mid 40'][0]/r['C'][0]):+6.1f} against C{'' if r['C'][1] else ' (C leaves sensors unserved)'}{'' if r['C2'][1] else ' (C2 leaves sensors unserved)'}")
