"""How well does the log of one run predict the ages of OTHER designs, with interference between the stations? (25 Dec 2026, exploratory, seen seeds.)
From a base design, random designs 1, 4, 10 and 20 elementary moves away (slice uses, energy steps of 0.02, one UAV); predicted against simulated change of ln J (sum over the stations), same tour start."""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
LAY = (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262)); MV = (1, 4, 10, 20)
def base(n):
    use = np.tile([1] * 8 + [2] * 4, (n.G, 1)); u = n.m / n.m.sum(); u = np.round(u / nw.DU) * nw.DU; u[-1] = 1 - u[:-1].sum(); return use, u, np.full(n.G, 2)
def mutate(rng, d, k):
    use, u, K = d[0].copy(), d[1].copy(), d[2].copy(); G, S = use.shape
    for _ in range(k):
        r = rng.random()
        if r < .8: use[rng.integers(G), rng.integers(S)] = rng.integers(3)
        elif r < .93:
            a, b = rng.choice(G, 2, replace=False)
            if u[a] > 2.5 * nw.DU: u[a] -= nw.DU; u[b] += nw.DU
        else: g = rng.integers(G); K[g] = max(1, K[g] + rng.choice([-1, 1]))
    return use, u, K
def job(a):
    lay, G, W = a; n = nw.Net(*lay, G, W, 1e8, 1e8); d0 = base(n); r0 = n.run(d0, 0, ns=64); lg = nw.log_of(n, r0); J0 = r0[0][:, 0].sum(); rng = np.random.default_rng(1); R = []
    for k in MV:
        for _ in range(40):
            d = mutate(rng, d0, k)
            if (d[0] == 1).sum(1).min() == 0: continue
            q = nw.predict(n, lg, d0, d).sum(); J = n.run(d, 0)[0][:, 0].sum(); R.append((k, np.log(q / J0) if q < 1e17 else np.nan, np.log(J / J0)))
    return a, J0, nw.predict(n, lg, d0, d0).sum(), R
if __name__ == "__main__":
    print(__doc__)
    with Pool(2) as P: Z = P.map(job, [(l, G, W) for l in LAY for G in (3, 4) for W in (2e5, 1e6)], chunksize=1)
    A = np.concatenate([np.array(z[3], float) for z in Z])
    for a, J0, q0, R in Z: R = np.array(R, float); ok = np.isfinite(R[:, 1]); print(f"{a[0][0]:17s} G {a[1]} W {a[2]/1e3:4.0f}: self-prediction {q0/J0:.4f}; corr {np.corrcoef(R[ok,1],R[ok,2])[0,1]:.2f}; called infeasible {(~ok).mean():.2f}")
    for k in MV: q = A[A[:, 0] == k]; ok = np.isfinite(q[:, 1]); print(f"{k:2d} moves: n {ok.sum()}, sd of the simulated change {100*q[ok,2].std():5.1f}, error of the prediction sd {100*(q[ok,1]-q[ok,2]).std():5.1f} bias {100*(q[ok,1]-q[ok,2]).mean():+5.1f}, corr {np.corrcoef(q[ok,1],q[ok,2])[0,1]:.2f}, sign right {np.mean(np.sign(q[ok,1])==np.sign(q[ok,2])):.2f}; infeasible {(~ok).sum()} (their simulated change, median {100*np.median(q[~ok,2]) if (~ok).any() else 0:+.0f})")
