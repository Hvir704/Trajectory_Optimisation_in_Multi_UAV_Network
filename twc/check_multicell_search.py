"""Model-guided search for the shares of band and energy between ground stations (25 Dec 2026, exploratory; tables of check_multicell_headroom, model values of check_multicell_model).
Guided: solve the whole problem (shares, splits, fleets) by dynamic programming on the values known so far = simulated where simulated, else model x correction (geometric mean of simulated / model in that cell and
fleet, else that cell, else 1); simulate the G proposed cell designs; repeat until the proposal holds only simulated designs. Local search: from load-proportional shares, split 0.65, fleet 2, first improvement over moves
of 1/12 of band or energy between two cells, one step of a split, one UAV; no model. A run = one cell design simulated on replicates 1-2; scores on replicates 3-4, 100 ln against the load-proportional shares.
  python twc/check_multicell_search.py > twc/check_multicell_search.txt"""
import itertools, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np
from check_multicell_headroom import score, N, SH, OUT
n = len(SH)


def dp(Q):
    """min sum_g Q_g[u, w] with sum u = sum w = N; returns [(iu, iw)]"""
    F = np.full((N + 1, N + 1), np.inf); F[0, 0] = 0; back = []
    for q in Q:
        G = np.full_like(F, np.inf); P = np.zeros((N + 1, N + 1, 2), int)
        for iu, u in enumerate(SH):
            for iw, w in enumerate(SH):
                if u > N or w > N or not np.isfinite(q[iu, iw]): continue
                c = F[:N + 1 - u, :N + 1 - w] + q[iu, iw]; S = G[u:, w:]; b = c < S; S[b] = c[b]; P[u:, w:][b] = (iu, iw)
        F = G; back.append(P)
    if not np.isfinite(F[N, N]): return None
    u = w = N; o = []
    for P in back[::-1]: iu, iw = P[u, w]; o.append((iu, iw)); u -= SH[iu]; w -= SH[iw]
    return o[::-1]


def guided(A, H, cap=200):
    G = len(A); sim = [{} for _ in A]; hist = []
    while sum(map(len, sim)) < cap:
        Z = []
        for g in range(G):
            z = H[g].copy(); R = {}
            for q, v in sim[g].items():
                if np.isfinite(H[g][q]): R.setdefault(q[3], []).append(math.log(v / H[g][q]))
            allr = [x for v in R.values() for x in v]
            for K in range(z.shape[3]): z[:, :, :, K] *= math.exp(np.mean(R[K]) if K in R else np.mean(allr) if allr else 0)
            for q, v in sim[g].items(): z[q] = v
            Z.append(z)
        s = dp([z.reshape(n, n, -1).min(2) for z in Z]); D = [(iu, iw, *np.unravel_index(Z[g][iu, iw].argmin(), Z[g].shape[2:])) for g, (iu, iw) in enumerate(s)]; new = [(g, tuple(map(int, q))) for g, q in enumerate(D) if tuple(map(int, q)) not in sim[g]]
        if not new: break
        for g, q in new: sim[g][q] = A[g][q]
    return [tuple(map(int, q)) for q in D], sum(map(len, sim))


def local(A, ld, rng, budget=None):
    G = len(A); sh = A[0].shape; D = [[c - 1, c - 1, 3, 1] for c in ld]; seen = set(); val = lambda D: sum(A[g][tuple(q)] for g, q in enumerate(D)); [seen.add((g, tuple(q))) for g, q in enumerate(D)]; cur = val(D)
    mv = [("s", i, a, b) for i in (0, 1) for a in range(G) for b in range(G) if a != b] + [("d", i, g, s) for i in (2, 3) for g in range(G) for s in (-1, 1)]; imp = True
    while imp:
        imp = False
        for t, i, a, b in [mv[j] for j in rng.permutation(len(mv))]:
            E = [q[:] for q in D]
            if t == "s": E[a][i] += 1; E[b][i] -= 1
            else: E[a][i] += b
            if any(not 0 <= q[j] < sh[j] for q in E for j in range(4)): continue
            [seen.add((g, tuple(q))) for g, q in enumerate(E)]; v = val(E)
            if v < cur * (1 - 1e-9): D, cur, imp = E, v, True
            if budget and len(seen) >= budget: return [tuple(q) for q in D], len(seen)
    return [tuple(q) for q in D], len(seen)


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); T = {}; HM = np.load("/home/claude/out/multicell_model.npy", allow_pickle=True).item(); out = []
    for l in open(OUT): j, *r = json.loads(l); T[(tuple(j[0]), j[1])] = r
    for x in dict.fromkeys(k[0] for k in T):
        G = x[4]; Ts = [np.array(T[(x, g)][3]) for g in range(G)]; A = [t[:, :, :2].mean(2) for t in Ts]; B = [t[:, :, 2:].mean(2) for t in Ts]; H = [HM[(x, g)] for g in range(G)]; a1, b1 = score(Ts); C = [c for c in itertools.product(SH, repeat=G) if sum(c) == N]; m = np.array([T[(x, g)][0] for g in range(G)], float)
        ld = min(C, key=lambda c: sum((ci / N - vi) ** 2 for ci, vi in zip(c, m / m.sum()))); ref = sum(b1[g][ld[g] - 1, ld[g] - 1] for g in range(G)); sc = lambda D: 100 * math.log(sum(B[g][q] for g, q in enumerate(D)) / ref); ins = lambda D: sum(A[g][q] for g, q in enumerate(D))
        fs = dp(a1); full = 100 * math.log(sum(b1[g][q] for g, q in enumerate(fs)) / ref); fin = sum(a1[g][q] for g, q in enumerate(fs)); D, k = guided(A, H); LS = [local(A, ld, np.random.default_rng(i)) for i in range(20)]; LB = [local(A, ld, np.random.default_rng(i), k) for i in range(20)]
        r = [full, sc(D), k, np.mean([sc(d) for d, _ in LS]), np.mean([c for _, c in LS]), np.mean([sc(d) for d, _ in LB]), 100 * math.log(ins(D) / fin), np.mean([100 * math.log(ins(d) / fin) for d, _ in LS]), np.mean([100 * math.log(ins(d) / fin) for d, _ in LB])]; out.append(r)
        print(f"{x[0]:17s} G {G} W {x[5]/1e3:4.0f} kHz: full table ({G*81*30} runs) {r[0]:+6.1f}; guided {r[1]:+6.1f} with {k} runs; local search {r[3]:+6.1f} with {r[4]:.0f} runs, {r[5]:+6.1f} with {k} | above the table's optimum on the runs used to choose: guided {r[6]:.1f}, local {r[7]:.1f}, local at equal runs {r[8]:.1f}", flush=True)
    M = np.mean(out, 0); print(f"mean: full table {M[0]:+.1f}; guided {M[1]:+.1f} with {M[2]:.0f} runs; local {M[3]:+.1f} with {M[4]:.0f} runs, {M[5]:+.1f} at equal runs | above the optimum: guided {M[6]:.1f}, local {M[7]:.1f}, equal runs {M[8]:.1f}")
