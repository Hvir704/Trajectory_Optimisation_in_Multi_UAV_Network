"""Log-priced design of several ground stations that reuse one band (25 Dec 2026, exploratory, seen seeds). One run -> its log prices every change -> the planner proposes a set of changes -> one confirming run -> repeat.
Methods with the same start and the same count of simulator runs (tour start 0): ours; (1+1) evolutionary search (random 1-6 changes, kept if better; mean of 5 seeds); random-direction local search with single changes.
Reference: evolutionary search with REF runs from the start, and again from our result. Conventional designs, each with its own exhaustive tuning (runs not limited): D orthogonal bands and energy in proportion to load,
best common split and fleets; C every station uses the whole band with one common split (aligned), energy in proportion to load, best split and fleets. Scores: tour starts 1-7, not used for any choice; 100 ln against D."""
import json, os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from check_log_predict import mutate
LAY = (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262)); BUD = (5, 10, 20, 40, 80); REF = 3000; NS = 64
OUT = os.path.join(HERE, "check_log_design_data.jsonl")


def grid(u):
    """energy shares on the grid of DU, sum 1"""
    k = np.floor(np.asarray(u) / nw.DU + 1e-9).astype(int); r = int(round(1 / nw.DU)) - k.sum(); o = np.argsort(-(np.asarray(u) / nw.DU - k)); k[o[:r]] += 1; return k * nw.DU


def model_age(n, g, u, K, na, floor=1.05):
    """collection age kappa/f of station g without a simulation; inf when a sensor is out of reach"""
    p = n.p; W = na / n.S * n.W; C = W * np.log2(1 + n.ga / W); Eb = n.U * u / K; rm = np.hypot(*(n.X[n.a == g] - n.c[g]).T).max()
    if K > n.m[g] or Eb < floor * (2 * rm * p.Pf / p.v + p.Ph * p.B_bits / C): return np.inf
    h = n.m[g] * p.lam_bits / (K * C); om = (p.Ph - p.Pf) / p.Pf; T = Eb / (p.Pf * (1 + om * h)); tc = 2 * np.hypot(*(n.X[n.a == g] - n.c[g]).T).mean() / p.v; f = 1 - h - tc / T
    return n.kappa(g, K) / f if f > .03 else np.inf


def start(n, na=8, nb=4):
    """whole band at every station (na access, nb backhaul slices), energy given in steps to the station where the model gains most, after every station can reach its farthest sensor"""
    best = lambda g, u: min((model_age(n, g, u, K, na), K) for K in range(1, nw.KX)); k = np.ones(n.G, int); N = int(round(1 / nw.DU))
    for g in range(n.G):
        while not np.isfinite(best(g, k[g] * nw.DU)[0]) and k.sum() < N: k[g] += 1
    while k.sum() < N: d = [best(g, k[g] * nw.DU)[0] - best(g, (k[g] + 1) * nw.DU)[0] for g in range(n.G)]; k[int(np.argmax(d))] += 1
    u = k * nw.DU; K = np.array([best(g, u[g])[1] for g in range(n.G)]); ok = all(np.isfinite(best(g, u[g])[0]) for g in range(n.G)); return (np.tile([1] * na + [2] * nb, (n.G, 1)), u, K), ok


J1 = lambda n, d, r=0: n.run(d, r)[0][:, 0].sum()
valid = lambda n, d: (d[0] == 1).sum(1).min() > 0 and (np.asarray(d[2]) <= np.minimum(n.m, nw.KX - 1)).all() and np.min(d[1]) > 1e-9
score = lambda n, d: np.mean([J1(n, d, r) for r in range(1, 8)])


def ours(n, d, cap, step=16, trace=None):
    r = n.run(d, 0, ns=NS); J = r[0][:, 0].sum(); lg = nw.log_of(n, r); seen = {nw.hashd(n, d)}; res = {}; cnt = 1; m = step; tp = 0.
    while cnt < cap:
        t = time.time(); q, pj, info = nw.plan(n, lg, d, m, seen); tp += time.time() - t; h = nw.hashd(n, q)
        if h in seen or not valid(n, q): break
        seen.add(h); r = n.run(q, 0, ns=NS); cnt += 1; Jq = r[0][:, 0].sum()
        if trace is not None: trace.append((cnt, int(info[0]), pj / J, Jq / J))
        if Jq < J: d, J, lg = q, Jq, nw.log_of(n, r); m = min(2 * m, 32)
        else: m = max(1, m // 4)
        if cnt in BUD: res[cnt] = (d, J)
    for b in BUD:
        if b <= cap and b not in res: res[b] = (d, J)
    return res, tp


def ours2(n, d, cap, kaps=(0., 1., 2.), near=4, trace=None, rst=0, shake=6, ns=NS):
    """second version: every log is kept, the ages are interpolated station by station (dyn/planner.c, plan2); the allowance for the unknown cycles through kaps; plans start from the best design so far"""
    L = nw.Logs(n, near); r = n.run(d, 0, ns=ns); J = r[0][:, 0].sum(); L.add(d, r); seen = {nw.hashd(n, d)}; res = {}; cnt = 1; tp = 0.; i = 0; fail = 0
    while cnt < cap:
        if len(L.h) >= 64: break
        t = time.time(); q, pj, info = L.plan(d, 40, kaps[i % len(kaps)] + .5 * fail, rst=rst, shake=shake, seed=i + 1); tp += time.time() - t; h = nw.hashd(n, q); i += 1
        if h in seen or not valid(n, q):
            fail += 1
            if fail > 12: break
            continue
        fail = 0; seen.add(h); pr = L.predict(q).sum(); r = n.run(q, 0, ns=ns); cnt += 1; L.add(q, r); Jq = r[0][:, 0].sum()
        if trace is not None: trace.append((cnt, int(info[0]), pr / J, Jq / J))
        if Jq < J: d, J = q, Jq
        if cnt in BUD: res[cnt] = (d, J)
    L.close()
    for b in BUD:
        if b <= cap and b not in res: res[b] = (d, J)
    return res, tp


def evo(n, d, cap, seed, kmax=6, J=None):
    rng = np.random.default_rng(seed); res = {}; cnt = 0
    if J is None: J = J1(n, d); cnt = 1
    while cnt < cap:
        q = mutate(rng, d, int(rng.integers(1, kmax + 1)))
        if not valid(n, q): continue
        Jq = J1(n, q); cnt += 1
        if Jq < J: d, J = q, Jq
        if cnt in BUD: res[cnt] = (d, J)
    res[cap] = (d, J); return res


def conventional(n):
    """D and C, tuned exhaustively (split) and by coordinate descent over the fleets"""
    def tune(use, u):
        K = np.array([min((model_age(n, g, u[g], k, max((use[g] == 1).sum(), 1)), k) for k in range(1, nw.KX))[1] for g in range(n.G)]); J = J1(n, (use, u, K))
        for _ in range(2):
            for g in range(n.G):
                for k in range(1, min(6, n.m[g]) + 1):
                    Q = K.copy(); Q[g] = k; q = J1(n, (use, u, Q))
                    if q < J: J, K = q, Q
        return J, (use, u, K)
    u = grid(n.m / n.m.sum()); w = np.maximum(np.round(n.m / n.m.sum() * n.S), 2).astype(int)
    while w.sum() > n.S: w[np.argmax(w)] -= 1
    while w.sum() < n.S: w[np.argmin(w)] += 1
    e = np.r_[0, np.cumsum(w)]; D = []; C = []
    for b in np.arange(.2, .95, .1):
        us = np.zeros((n.G, n.S), int)
        for g in range(n.G): k = int(np.clip(round(b * w[g]), 1, w[g] - 1)); us[g, e[g]:e[g] + k] = 1; us[g, e[g] + k:e[g + 1]] = 2
        D.append(tune(us, u))
    for k in range(1, n.S): C.append(tune(np.tile([1] * k + [2] * (n.S - k), (n.G, 1)), u))
    f = lambda x: min(x, key=lambda z: z[0])[1]; return f(D), f(C)


enc = lambda d: [np.asarray(d[0]).tolist(), np.round(d[1], 4).tolist(), np.asarray(d[2]).tolist()]
def job(a):
    lay, G, W, gb, ref = a; n = nw.Net(*lay, G, W, 1e8, gb); d0, ok = start(n); n.runs = 0; t0 = time.time(); tr = []; o, tp = ours(n, d0, max(BUD), trace=tr); t1 = time.time() - t0
    r = {"ours": {b: (score(n, d), J) for b, (d, J) in o.items()}}; t0 = time.time(); E = [evo(n, d0, max(BUD), s) for s in range(5)]; t2 = (time.time() - t0) / 5; r["evo"] = {b: tuple(np.mean([(score(n, e[b][0]), e[b][1]) for e in E], 0)) for b in BUD}
    r["single"] = {b: tuple(np.mean([(score(n, e[b][0]), e[b][1]) for e in S], 0)) for S in [[evo(n, d0, max(BUD), s, 1) for s in range(5)]] for b in BUD}
    D, C = conventional(n); r["start"] = (score(n, d0), J1(n, d0)); r["D"] = (score(n, D), J1(n, D)); r["C"] = (score(n, C), J1(n, C)); best = o[max(BUD)]
    if ref: x = evo(n, d0, ref, 11)[ref]; y = evo(n, best[0], ref, 12, J=best[1])[ref]; r["ref_start"] = (score(n, x[0]), x[1]); r["ref_ours"] = (score(n, y[0]), y[1]); r["dref"] = enc(min((x, y), key=lambda z: z[1])[0])
    r.update(d0=enc(d0), dours=enc(best[0]), dD=enc(D), dC=enc(C), ok=bool(ok), t_ours=t1, t_plan=tp, t_evo=t2, trace=tr); return a, r


def report(Z):
    ln = lambda a, b: 100 * np.log(a / b); A = []
    for a, r in Z:
        D = r["D"]; v = [ln(r["start"][0], D[0]), ln(r["C"][0], D[0])] + [ln(r[m][str(b) if str(b) in r[m] else b][0], D[0]) for m in ("ours", "evo", "single") for b in BUD] + [ln(r[k][0], D[0]) if k in r else np.nan for k in ("ref_start", "ref_ours")]; A.append(v)
        print(f"{a[0][0]:17s} G {a[1]} W {a[2]/1e3:4.0f} gb {a[3]:.0e} {'' if r['ok'] else '(start out of reach) '}start {v[0]:+6.1f} reuse {v[1]:+6.1f} | ours " + "/".join(f"{x:+.1f}" for x in v[2:7]) + " | evo " + "/".join(f"{x:+.1f}" for x in v[7:12]) + " | single " + "/".join(f"{x:+.1f}" for x in v[12:17]) + f" | reference {v[17]:+.1f}, from ours {v[18]:+.1f} | s: ours {r['t_ours']:.1f} (planner {r['t_plan']:.1f}) evo {r['t_evo']:.1f}")
    A = np.array(A); print(f"mean over {len(A)} settings at {BUD} runs: start {A[:,0].mean():+.1f}, reuse {A[:,1].mean():+.1f}\n  ours   " + "  ".join(f"{x:+6.1f}" for x in A[:, 2:7].mean(0)) + "\n  evo    " + "  ".join(f"{x:+6.1f}" for x in A[:, 7:12].mean(0)) + "\n  single " + "  ".join(f"{x:+6.1f}" for x in A[:, 12:17].mean(0)) + f"\n  reference {np.nanmean(A[:,17]):+.1f}, reference from ours {np.nanmean(A[:,18]):+.1f}")
    return A


if __name__ == "__main__":
    ref = int(sys.argv[1]) if len(sys.argv) > 1 else REF; print(__doc__); J = [(l, G, W, gb, ref) for gb in (1e8,) for l in LAY for G in (3, 4) for W in (2e5, 1e6)]
    with Pool(2) as P, open(OUT, "w") as fh:
        Z = []
        for a, r in P.imap(job, J, chunksize=1): Z.append((a, r)); fh.write(json.dumps([a, r], default=float) + "\n"); fh.flush()
    report(Z)
