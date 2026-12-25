"""From the bound to a design (26 Dec 2026). The bound of check_gap_bound gives every station the split, energy and fleet it would choose if no other station disturbed it: b_g backhaul slices, u_g, K_g. If sum_g b_g <= S, lay the backhaul slices of the stations SIDE BY SIDE and let
everybody upload on all other slices (staggered map, form T; form X leaves the slices of the others empty). The backhaul is then disturbed by uploads only, and the loss against the bound can only come from the upload rate. No search.
Same 20 settings of tests 26 and 27 as check_gap_bound (no fading, tour start 0). If sum b_g > S, slices are taken away one by one from the station with most of them.   python twc/check_bound_design.py"""
import json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from check_gap_bound import NetI
def solve(n, S=12, H=50, KM=8):
    """bound and its minimiser"""
    G = n.G; T = np.full((G, H + 1), np.inf); A = np.zeros((G, H + 1, 2), int)
    for h in range(1, H):
        for K in range(1, KM + 1):
            k = np.minimum(K, np.minimum(n.m, 8))
            for a in range(1, S):
                J = n.run((np.tile([1] * a + [2] * (S - a), (G, 1)), np.full(G, h / H), k))[0][:, 0]
                for g in np.where(J < T[:, h])[0]: T[g, h] = J[g]; A[g, h] = S - a, k[g]
    B = T[0].copy(); P = []
    for g in range(1, G):
        C = np.array([[B[i] + T[g, h - i] if h >= i else np.inf for i in range(H + 1)] for h in range(H + 1)]); P.append(C.argmin(1)); B = C.min(1)
    h = H; x = [0] * G
    for g in range(G - 1, 0, -1): i = int(P[g - 1][h]); x[g] = h - i; h = i
    x[0] = h; return B[H], [int(A[g, x[g], 0]) for g in range(G)], np.array(x) / H, np.array([A[g, x[g], 1] for g in range(G)])
def lay(b, S, form="T"):
    b = list(b); G = len(b)
    while sum(b) > S - (form == "X"): b[int(np.argmax(b))] -= 1
    U = np.ones((G, S), np.int32); s = 0
    for g in range(G):
        U[g, s:s + b[g]] = 2
        if form == "X": U[[j for j in range(G) if j != g], s:s + b[g]] = 0
        s += b[g]
    return U
def job(z):
    k, lb, J = z; n, ni = nw.Net(*k), NetI(*k); t = time.time(); B, b, u, K = solve(ni); t = time.time() - t; r = {}
    for f in "TX":
        d = (lay(b, 12, f), u, K); o = n.run(d)[0]; r[f] = float(o[:, 0].sum()); r[f + " upload rate"] = float(np.mean(o[:, 8] / ni.run((lay(b, 12)[:0] if 0 else np.stack([np.r_[np.ones(12 - x, int), np.full(x, 2)] for x in b]), u, K))[0][:, 8]))
    return k, B, b, u.tolist(), K.tolist(), r, {m: v[0] for m, v in J.items()}, t
if __name__ == "__main__":
    print(__doc__); D = json.load(open(os.path.join(HERE, "check_gap_bound_data.json"))); R = []
    with Pool(2) as p:
        for z in p.imap(job, D, chunksize=1):
            k, B, b, u, K, r, J, t = z; g = lambda x: 100 * np.log(x / B); R.append(z); print(f"{k[0]:17s} seed {k[3]} G {k[4]} W {k[5]/1e3:5.0f}: backhaul slices {b} (sum {sum(b)}), shares {u}, fleets {K}; above the bound: T {g(r['T']):.1f}, X {g(r['X']):.1f} (upload rate {r['T upload rate']:.2f}, {r['X upload rate']:.2f} of undisturbed); mid 40 {g(J['mid 40']):.1f}, C {g(J['C 0']):.1f}, C2 {g(J['C2 0']):.1f}; {t:.0f} s", flush=True)
    for w in (2e5, 1e6):
        q = [z for z in R if z[0][5] == w]; f = lambda v: f"{np.mean(v):.1f} / {np.median(v):.1f} / {np.max(v):.1f}"; print(f"W {w/1e3:.0f} kHz, {len(q)} settings, above the bound, mean / median / largest: T {f([100*np.log(z[5]['T']/z[1]) for z in q])}; X {f([100*np.log(z[5]['X']/z[1]) for z in q])}; mid 40 {f([100*np.log(z[6]['mid 40']/z[1]) for z in q])}; sum of slices above 12 in {sum(sum(z[2]) > 12 for z in q)}")
    json.dump(R, open(os.path.join(HERE, "check_bound_design_data.json"), "w"))
