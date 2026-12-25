"""A certificate for the designs of tests 26 and 27 (25 Dec 2026, no fading, tour start 0, the start every method chooses on): how far can they be from the best design?
LOWER BOUND. Station g with a access and b backhaul slices, energy share u and K UAVs is simulated without any disturbance from other stations (dyn/network_i.c): L_g(a, b, u, K). Interference only lowers rates, so the age of g in any joint design is at least
L_g(a_g, b_g, u_g, K_g) if a higher rate never raises the age. Slices are free of charge there, so b = S - a. The energy couples the stations: bound = min over shares summing to 1 of sum_g min_{a,K} L_g(a, S - a, u_g, K), by dynamic programming over 0.02 steps.
"If": exact for the backhaul rate (queues empty earlier, flights unchanged); not exact for the upload rate, because shorter hovers change the sorties. So every stored design is also simulated without interference and the cases with J < L are counted.
CAUTIOUS BOUND. The same with the upload rate free as well: every (a, K) within 10% of the best of its station and share is simulated again with the upload rate multiplied by 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, and the smallest age counts. It no longer needs a monotone effect of a
constant upload rate; what remains assumed is that a rate that changes over time does no better than the best of these constant ones.
python twc/check_gap_bound.py [settings per bandwidth, drawn at random with seed 0]"""
import csv, ctypes, json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
LI = ctypes.CDLL(os.path.join(HERE, "dyn", "libnetwork_i.so")); LI.network_i.argtypes = nw.L.network.argtypes
class Lib: network = LI.network_i
class NetI(nw.Net):
    def run(s, d, rep=0, **kw):
        old = nw.L; nw.L = Lib
        try: return super().run(d, rep, **kw)
        finally: nw.L = old
MA = (.95, .9, .8, .7, .6, .5)
def bound(n, S=12, H=50, KM=8):
    T = np.full((n.G, H + 1), np.inf); Z = {}; des = lambda a, h, k: (np.tile([1] * a + [2] * (S - a), (n.G, 1)), np.full(n.G, h / H), k)
    for h in range(1, H):
        for K in range(1, KM + 1):
            for a in range(1, S): Z[h, K, a] = J = n.run(des(a, h, np.minimum(K, np.minimum(n.m, 8))))[0][:, 0]; T[:, h] = np.minimum(T[:, h], J)
    def dp(T):
        B = T[0].copy()
        for g in range(1, n.G): B = np.array([min((B[i] + T[g, h - i] for i in range(h + 1)), default=np.inf) for h in range(H + 1)])
        return B[H]
    C = T.copy()
    for (h, K, a), J in Z.items():
        if (J <= 1.10 * T[:, h]).any():
            for x in MA: C[:, h] = np.minimum(C[:, h], n.run(des(a, h, np.minimum(K, np.minimum(n.m, 8))), ma=x)[0][:, 0])
    return dp(T), dp(C)
def job(z):
    k, D = z; n, ni = nw.Net(*k), NetI(*k); t = time.time(); J = {m: (n.run(d)[0][:, 0], ni.run(d)[0][:, 0]) for m, d in D.items()}; b = bound(ni); return k, b, {m: (float(x.sum()), int((x < y - 1e-9).sum()), float((x / y).min()), float(y.sum())) for m, (x, y) in J.items()}, time.time() - t
if __name__ == "__main__":
    print(__doc__); Q = {}
    for t in (26, 27):
        for r in csv.DictReader(open(os.path.join(HERE, f"heldout{t}_runs.csv"))):
            m = r["method"] + " " + r["runs"]
            if r.get("sim", "network") != "network" or m not in ("mid 40", "light 10", "C 0", "C2 0", "grey 160"): continue
            k = (r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"])); a, u, K = json.loads(r["design"]); Q.setdefault(k, {})[m] = (np.array(a, np.int32), np.array(u), np.array(K, np.int32))
    Q = list(Q.items()); N = int(sys.argv[1]) if len(sys.argv) > 1 else 12; r = np.random.default_rng(0); Q = [Q[i] for w in (2e5, 1e6) for i in sorted(r.permutation([i for i, q in enumerate(Q) if q[0][5] == w])[:N])]; R = []
    with Pool(int(os.environ.get("NP", 2))) as p:
        for k, b, J, s in p.imap(job, Q, chunksize=1):
            R.append((k, b, J)); print(f"{k[0]:17s} seed {k[3]} G {k[4]} W {k[5]/1e3:5.0f} ga {k[6]:.0e}: bound {b[0]:8.0f}, cautious {b[1]:8.0f}; gap in 100 ln (cautious): " + ", ".join(f"{m} {100*np.log(x[0]/b[0]):.1f} ({100*np.log(x[0]/b[1]):.1f})" for m, x in J.items()) + f"; stations with J < L: {sum(x[1] for x in J.values())} of {len(J)*k[4]}, smallest J/L {min(x[2] for x in J.values()):.3f}; {s:.0f} s", flush=True)
    for w in (2e5, 1e6):
        q = [z for z in R if z[0][5] == w]
        for m in ("mid 40", "light 10", "grey 160", "C 0", "C2 0"):
            x = np.array([[100 * np.log(J[m][0] / y) for y in b] for k, b, J in q if m in J])
            if len(x): print(f"W {w/1e3:.0f} kHz, {m:8s}: above the bound mean {x[:, 0].mean():.1f}, median {np.median(x[:, 0]):.1f}, largest {x[:, 0].max():.1f}; above the cautious bound {x[:, 1].mean():.1f}, {np.median(x[:, 1]):.1f}, {x[:, 1].max():.1f}; {len(x)} settings")
    json.dump(R, open(os.path.join(HERE, "check_gap_bound_data.json"), "w"))
