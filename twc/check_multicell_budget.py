"""Guided search that goes on after its proposal is confirmed (25 Dec 2026, exploratory, seen tables): values not yet simulated are lowered by a growing allowance (1%, 2%, ... reset after each new run), the usual
optimism for an uncertain model, until a run budget is used; the design returned is the best one built from simulated cell designs only. Same budgets for: local search with restarts from random shares,
random sampling, and the same guided loop with a flat model (H = 1/(u w): no age formula), which shows what the model itself contributes. Scores as in check_multicell_search.
  python twc/check_multicell_budget.py > twc/check_multicell_budget.txt"""
import itertools, json, math, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np
from check_multicell_headroom import score, N, SH, OUT
from check_multicell_search import dp, local, n
BUD = (12, 24, 48, 96)


def best_sim(sim, G, sh):
    Q = []; arg = []
    for g in range(G):
        q = np.full((n, n), np.inf); a = {}
        for (iu, iw, ib, ik), v in sim[g].items():
            if v < q[iu, iw]: q[iu, iw] = v; a[(iu, iw)] = (iu, iw, ib, ik)
        Q.append(q); arg.append(a)
    s = dp(Q); return None if s is None else [arg[g][x] for g, x in enumerate(s)]


def guided(A, H, cap):
    G = len(A); sim = [{} for _ in A]; eps = 0.0; res = {}; cnt = 0; it = 0
    while cnt < cap and it < 3000:
        it += 1; Z = []
        for g in range(G):
            z = H[g].copy(); R = {}
            for q, v in sim[g].items():
                if np.isfinite(H[g][q]): R.setdefault(q[3], []).append(math.log(v / H[g][q]))
            al = [x for v in R.values() for x in v]
            for K in range(z.shape[3]): z[:, :, :, K] *= math.exp((np.mean(R[K]) if K in R else np.mean(al) if al else 0) - eps)
            for q, v in sim[g].items(): z[q] = v
            Z.append(z)
        s = dp([z.reshape(n, n, -1).min(2) for z in Z]); D = [(iu, iw, *map(int, np.unravel_index(Z[g][iu, iw].argmin(), Z[g].shape[2:]))) for g, (iu, iw) in enumerate(s)]; new = [(g, q) for g, q in enumerate(D) if q not in sim[g]]
        if not new: eps += 0.01; continue
        eps = 0.0 if eps < .011 else eps - .01
        for g, q in new:
            if cnt < cap: sim[g][q] = A[g][q]; cnt += 1
            if cnt in BUD: res[cnt] = best_sim(sim, G, None)
    return res


def randoms(A, C, ld, cap, seed, mode):
    rng = np.random.default_rng(seed); G = len(A); sim = [{} for _ in A]; sh = A[0].shape; first = True
    while sum(map(len, sim)) < cap:
        if mode == "random": cu, cw = (ld, ld) if first else (C[rng.integers(len(C))], C[rng.integers(len(C))]); D = [(cu[g] - 1, cw[g] - 1, int(rng.integers(sh[2])), int(rng.integers(sh[3]))) for g in range(G)]
        first = False
        for g, q in enumerate(D):
            if sum(map(len, sim)) < cap: sim[g][q] = A[g][q]
    return best_sim(sim, G, None)


def one(a):
    x, Ts, H, m = a; G = x[4]; A = [t[:, :, :2].mean(2) for t in Ts]; B = [t[:, :, 2:].mean(2) for t in Ts]; a1, b1 = score(Ts); C = [c for c in itertools.product(SH, repeat=G) if sum(c) == N]; ld = min(C, key=lambda c: sum((ci / N - vi) ** 2 for ci, vi in zip(c, m / m.sum())))
    ref = sum(b1[g][ld[g] - 1, ld[g] - 1] for g in range(G)); fin = dp(a1); f0 = sum(a1[g][q] for g, q in enumerate(fin)); sc = lambda D: (100 * math.log(sum(B[g][q] for g, q in enumerate(D)) / ref), 100 * math.log(sum(A[g][q] for g, q in enumerate(D)) / f0)) if D else (np.nan, np.nan)
    flat = [np.fromfunction(lambda iu, iw, ib, ik: M_ / ((iu + 1.) * (iw + 1.)), A[0].shape) * 1e6 for M_ in m]
    r = {}
    gm, gf = guided(A, H, max(BUD)), guided(A, flat, max(BUD))
    for b in BUD: r["guided", b] = sc(gm.get(b)); r["flat", b] = sc(gf.get(b)); r["local", b] = tuple(np.mean([sc(local(A, ld, np.random.default_rng(i), b)[0]) for i in range(20)], 0)); r["random", b] = tuple(np.nanmean([sc(randoms(A, C, ld, b, i, "random")) for i in range(20)], 0))
    return x, 100 * math.log(sum(b1[g][q] for g, q in enumerate(fin)) / ref), r


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); T = {}; HM = np.load("/home/claude/out/multicell_model.npy", allow_pickle=True).item()
    for l in open(OUT): j, *r = json.loads(l); T[(tuple(j[0]), j[1])] = r
    J = [(x, [np.array(T[(x, g)][3]) for g in range(x[4])], [HM[(x, g)] for g in range(x[4])], np.array([T[(x, g)][0] for g in range(x[4])], float)) for x in dict.fromkeys(k[0] for k in T)]
    with Pool(2) as p: R = p.map(one, J, chunksize=1)
    for x, full, r in R: print(f"{x[0]:17s} G {x[4]} W {x[5]/1e3:4.0f} kHz: full table {full:+6.1f}; " + "; ".join(f"{k} " + "/".join(f"{r[k, b][0]:+.1f}" for b in BUD) for k in ("guided", "flat", "local", "random")))
    print(f"runs {BUD}; mean score against load-proportional (full table {np.mean([f for _, f, _ in R]):+.1f}), then above the table's optimum on the runs used to choose:")
    for k in ("guided", "flat", "local", "random"): print(f"  {k:7s} " + "  ".join(f"{np.nanmean([r[k, b][0] for _, _, r in R]):+6.1f}" for b in BUD) + "   |  " + "  ".join(f"{np.nanmean([r[k, b][1] for _, _, r in R]):6.1f}" for b in BUD) + f"   (worst {np.nanmax([r[k, BUD[-1]][1] for _, _, r in R]):.1f})")
